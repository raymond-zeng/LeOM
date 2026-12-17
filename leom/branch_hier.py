"""Synchronized hierarchical continuations from replay-verified forced endpoints."""

from collections import defaultdict
import time

import numpy as np
import torch

from leom.branch_replay import bodies, make_env, reset, seed
from leom.controller import HeadController
from leom.lowlevel import Window
from leom.planner import CommandPlanner, HierAgent, PlannerConfig


def make_agent(models, eps, radius, blocks):
    cfg = PlannerConfig(
        T_max=blocks,
        eps=eps,
        search='learned',
        snap=0,
        p_direct=0.0,
        min_hop_dist=5.0,
        goal_snap=True,
        n_hops=5,
        samples=256,
        iters=3,
    )
    pi = HeadController(models.flow, models.ll, 8, radius)
    om = models.options['stale']
    planner = CommandPlanner(om, models.costs['hilbert'], None, cfg, proposer=models.proposer)
    return HierAgent(models.ll, pi, om, planner)


def restore_endpoint(env, anchor, raw, expected):
    reset(env, anchor)
    for actions in (anchor.prefix, raw):
        for action in actions:
            _, _, hit, trunc, _ = env.step(action)
            if hit or trunc:
                raise ValueError('unexpected terminal during continuation replay')
    if not np.max(abs(bodies(env) - expected)) < 1e-6:
        raise ValueError('forced endpoint physics mismatch')


@torch.inference_mode()
def continue_batch(anchor, models, w, goal, rows, arrays, agent, batch_size=96, root_seed=0):
    """Group startup histories by length. Keep row identities fixed until all lanes finish."""
    start = time.perf_counter()
    ll = models.ll
    groups = defaultdict(list)
    outputs = []
    initial_calls = ll.calls
    for i, r in enumerate(rows):
        hit = r['first_hit_step']
        outputs.append(
            dict(
                branch_id=r['branch_id'],
                policy_id='hier',
                extra_steps=0,
                first_hit_step=hit,
                censored=bool(r['truncated'] and hit is None),
                success=True if hit else None if r['truncated'] else False,
            )
        )
        if not (hit or r['truncated'] or r['deadline']):
            if not r['endpoint_valid']:
                raise ValueError('missing continuation window')
            groups[min(3, w.z.shape[1] + r['full_blocks'])].append(i)
    envs = []
    try:
        for length, indices in sorted(groups.items()):
            for start_idx in range(0, len(indices), batch_size):
                ids = indices[start_idx : start_idx + batch_size]
                b = len(ids)
                while len(envs) < b:
                    envs.append(make_env())
                histories = []
                batch_seed = seed(root_seed, anchor.key, 'hier', length, start_idx)
                torch.manual_seed(batch_seed)
                for env, i in zip(envs, ids):
                    r = rows[i]
                    outputs[i]['batch_seed'] = batch_seed
                    restore_endpoint(
                        env, anchor, arrays['raw_actions'][i, : r['steps']], arrays['bodies'][i]
                    )
                    history = w
                    for j in range(r['full_blocks']):
                        a = torch.as_tensor(
                            arrays['normalized_blocks'][i : i + 1, j], device=goal.device
                        )
                        z = torch.as_tensor(arrays['z_blocks'][i : i + 1, j], device=goal.device)
                        history = history.push(a, z, 3)
                    histories.append(history)
                win = Window(torch.cat([h.z for h in histories]), torch.cat([h.a for h in histories]))
                agent.reset(b, goal.device)
                done = np.zeros(b, bool)
                while not done.all():
                    action = agent.act(win, goal.expand(b, -1), done=done)
                    raw = (action.view(b, 5, 2) * models.std + models.mean).cpu().numpy()
                    frames = []
                    for lane in np.flatnonzero(~done):
                        i = ids[lane]
                        record = outputs[i]
                        for act in raw[lane]:
                            _, _, hit, trunc, _ = envs[lane].step(act)
                            record['extra_steps'] += 1
                            elapsed = rows[i]['steps'] + record['extra_steps']
                            if hit or trunc or elapsed >= anchor.remaining:
                                done[lane] = True
                                if hit:
                                    record.update(first_hit_step=elapsed, success=True)
                                elif trunc and elapsed < anchor.remaining:
                                    record.update(censored=True, success=None)
                                break
                        if not done[lane]:
                            frames.append(envs[lane].render().copy())
                    if frames:
                        new = win.last.clone()
                        new[torch.as_tensor(~done, device=goal.device)] = ll.encode(np.stack(frames))
                        win = win.push(action, new, 3)
    finally:
        for env in envs:
            env.close()
    return outputs, dict(
        elapsed_s=time.perf_counter() - start,
        predictor_rows=ll.calls - initial_calls,
        batch_size=batch_size,
        groups={str(k): len(v) for k, v in groups.items()},
    )
