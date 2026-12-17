"""Single-env PushT replay. All times are primitive steps unless marked blocks."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch

from leom.lowlevel import Window
from leom.tasks import PUSHT_CALLABLES


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def seed(*parts):
    return int(digest(*parts)[:16], 16)


def rgb_hash(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()


def make_env():
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401

    return gym.make('swm/PushT-v1', render_mode='rgb_array', max_episode_steps=-1)


@dataclass
class Anchor:
    key: str
    reset_seed: int
    state: np.ndarray
    goal: np.ndarray
    initial_rgb: np.ndarray
    goal_rgb: np.ndarray
    prefix: np.ndarray
    reference: np.ndarray
    remaining: int
    captured_z: np.ndarray | None = None
    captured_a: np.ndarray | None = None
    captured_state: np.ndarray | None = None
    captured_rgb: np.ndarray | None = None


def bodies(env):
    u = env.unwrapped
    return np.array(
        [[*b.position, *b.velocity, b.angle, b.angular_velocity] for b in (u.agent, u.block)],
        dtype=np.float64,
    )


def separation(env):
    u = env.unwrapped
    return min(
        poly.point_query(circle.body.local_to_world(circle.offset)).distance - circle.radius
        for circle in u.agent.shapes
        for poly in u.block.shapes
    )


def reset(env, anchor):
    from stable_worldmodel.world.world import _apply_callables

    env.reset(seed=anchor.reset_seed)
    u = env.unwrapped
    _apply_callables(u, PUSHT_CALLABLES, dict(state=anchor.state.copy(), goal_state=anchor.goal.copy()))
    u.branch_contacts = 0

    def count(arbiter, space, data):
        u._handle_collision(arbiter, space, data)
        if {s.body for s in arbiter.shapes} == {u.agent, u.block}:
            u.branch_contacts += 1

    # Preserve the installed PushT post_solve handler, which also counts walls.
    u.space.on_collision(0, 0, post_solve=count)


@contextmanager
def precise():
    mat, conv = torch.backends.cuda.matmul, torch.backends.cudnn
    old = mat.allow_tf32, conv.allow_tf32
    try:
        mat.allow_tf32 = conv.allow_tf32 = False
        yield
    finally:
        mat.allow_tf32, conv.allow_tf32 = old


def restore_by_replay(env, anchor, render_all=False):
    reset(env, anchor)
    fs = 5
    if len(anchor.prefix) % fs:
        raise ValueError('anchor must lie on a block boundary')
    frames = [anchor.initial_rgb]
    contacts = []
    before = None
    for t, action in enumerate(anchor.prefix):
        if t == len(anchor.prefix) - fs:
            before = bodies(env)[1, :2]
        env.unwrapped.branch_contacts = 0
        _, _, hit, trunc, _ = env.step(action)
        if hit or trunc:
            raise ValueError('terminal prefix')
        contacts.append(env.unwrapped.branch_contacts)
        need = (t + 1) % fs == 0 and t + 1 >= len(anchor.prefix) - 2 * fs
        if render_all or need:
            frame = env.render().copy()
            if need:
                frames.append(frame)
    xy = bodies(env)[1, :2]
    return np.stack(frames[-3:]), dict(
        separation=separation(env),
        contacts=contacts[-fs:],
        moved=None if before is None else bool(np.linalg.norm(xy - before) > 1e-3),
    )


def window_from(ll, frames, prefix, mean, std):
    z = torch.cat([ll.encode(frame[None]) for frame in frames])
    a = torch.as_tensor(prefix, device=z.device, dtype=z.dtype)
    a = ((a - mean) / std).reshape(1, -1, 10)
    return Window(z[None], a[:, a.size(1) - len(frames) + 1 :])


def reference_trace(env, actions):
    trace = []
    for action in actions:
        _, _, hit, trunc, _ = env.step(action)
        trace.append((bodies(env), env.render().copy(), bool(hit), bool(trunc)))
        if hit or trunc:
            break
    return trace


@torch.inference_mode()
def inspect_reset(env, anchor, ll):
    """Measure the dataset-to-reset discrepancy before any prefix action."""
    reset(env, anchor)
    rgb = env.render().copy()
    initial = bodies(env)
    with precise():
        gap = float((ll.encode(anchor.initial_rgb[None]) - ll.encode(rgb[None])).norm())
    return dict(
        dataset_sim_latent_l2=gap,
        dataset_rgb_sha256=rgb_hash(anchor.initial_rgb),
        sim_rgb_sha256=rgb_hash(rgb),
        initial_bodies=initial.tolist(),
        dataset_agent_velocity=anchor.state[5:7].tolist(),
        block_speed=float(np.linalg.norm(initial[1, 2:4])),
        block_angular_velocity=float(initial[1, 5]),
        position_delta=(initial[:, :2].reshape(-1) - anchor.state[:4]).tolist(),
    )


@torch.inference_mode()
def verify_replay(anchor, ll, mean, std):
    """Compare uninterrupted rendered prefix, fresh headless and reused physics."""
    env = make_env()
    try:
        initial = inspect_reset(env, anchor, ll)
        frames, contact = restore_by_replay(env, anchor, True)
        state = bodies(env)
        rendered = env.render().copy()
        reference = reference_trace(env, anchor.reference)
        with precise():
            w = window_from(ll, frames, anchor.prefix, mean, std)
        if anchor.captured_z is not None:
            np.testing.assert_array_equal(anchor.captured_rgb, rendered)
            np.testing.assert_allclose(anchor.captured_state, state, atol=1e-6, rtol=0)
            np.testing.assert_allclose(anchor.captured_z, w.z.cpu().numpy(), atol=1e-5, rtol=0)
            np.testing.assert_allclose(anchor.captured_a, w.a.cpu().numpy(), atol=1e-5, rtol=0)
            # Use the original normalized actions, without a raw-action round trip.
            w = Window(
                torch.as_tensor(anchor.captured_z, device=w.z.device),
                torch.as_tensor(anchor.captured_a, device=w.a.device),
            )
        batch = ll.encode(np.repeat(frames[-1:], 8, axis=0))[0]
        batch_err = float((batch - ll.encode(frames[-1:])[0]).abs().max())
        errors = {}
        for name in ('reuse', 'fresh'):
            if name == 'fresh':
                env.close()
                env = make_env()
            f, info = restore_by_replay(env, anchor)
            if (
                info != contact
                or not np.array_equal(f, frames)
                or rgb_hash(env.render()) != rgb_hash(rendered)
            ):
                raise ValueError(f'{name} RGB/contact mismatch')
            with precise():
                replay = window_from(ll, f, anchor.prefix, mean, std)
            torch.testing.assert_close(replay.z, w.z, atol=1e-5, rtol=0)
            torch.testing.assert_close(replay.a, w.a, atol=1e-5, rtol=0)
            err = abs(bodies(env) - state).max()
            check = reference_trace(env, anchor.reference)
            for (b, rgb, h, t), (b2, rgb2, h2, t2) in zip(reference, check, strict=True):
                err = max(err, abs(b - b2).max())
                if (h, t) != (h2, t2) or not np.array_equal(rgb, rgb2):
                    raise ValueError('reference RGB/flags mismatch')
            if not err < 1e-6:
                raise ValueError(f'{name} physics mismatch {err}')
            errors[name] = float(err)
        return (
            w,
            dict(
                initial=initial,
                contact=contact,
                physics_error=errors,
                rgb_sha256=rgb_hash(rendered),
                max_batched_vs_single_latent_err=batch_err,
            ),
            state,
            frames,
            reference,
        )
    finally:
        env.close()


@torch.inference_mode()
def execute_hop(env, ll, controller, window, command, mean, std, *, eps, blocks, remaining, rng):
    """Consume a forced command. A partial final block has no landing label."""
    raw, actions, latents = [], [], []
    fired = eligible = 0
    hit = trunc = arrived = False
    for k in range(blocks):
        distance = float((window.last - command).norm())
        eligible += int(distance < 12.0)
        fired += int(
            controller.n_samples > 1
            and controller.ll is not None
            and (controller.select_radius <= 0 or distance < controller.select_radius)
        )
        gen = torch.Generator().manual_seed(seed(rng, k))
        action = controller(window, command, gen=gen)
        block = (action.reshape(5, 2) * std + mean).cpu().numpy().astype(np.float32)
        for a in block:
            _, _, hit, trunc, _ = env.step(a)
            raw.append(a)
            if hit or trunc or len(raw) >= remaining:
                break
        if len(raw) % 5:
            break
        z = ll.encode(env.render()[None])
        window = window.push(action, z, 3)
        latents.append(z[0].cpu().numpy())
        actions.append(action[0].cpu().numpy())
        arrived = float((z - command).norm()) < eps
        if hit or trunc or arrived or len(raw) >= remaining:
            break
    valid = len(raw) % 5 == 0
    timeout = len(actions) == blocks and not arrived and not hit and not trunc
    reason = (
        'hit'
        if hit
        else 'truncated' if trunc else 'arrival' if arrived else 'timeout' if timeout else 'deadline'
    )
    row = dict(
        steps=len(raw),
        full_blocks=len(actions),
        endpoint_valid=valid,
        first_hit_step=len(raw) if hit else None,
        truncated=bool(trunc),
        deadline=len(raw) >= remaining,
        timeout=timeout,
        stop_reason=reason,
        arrived=arrived if valid else None,
        m8_blocks=fired,
        eligible_blocks=eligible,
        end_command_norm=float((window.last - command).norm()) if valid else None,
    )
    return window, row, raw, actions, latents
