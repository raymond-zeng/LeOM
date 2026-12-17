"""Episode-first sampling and exact conditional probabilities for a finite allocation lottery."""

from dataclasses import replace
from collections import Counter

import json

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from leom.branch_replay import Anchor, bodies, digest, make_env, precise, reset, seed, separation
from leom.controller import HeadController
from leom.lowlevel import Window

CELLS = ('free_far', 'free_near', 'active_far', 'active_near')


def draw_windows(windows, n, rng):
    """Marginal probability per distinct start under one pass then one extra pass."""
    ids = sorted(i for i, k in windows.items() if k > 0)
    extra = [i for i in ids if windows[i] > 1]
    second = max(0, n - len(ids))
    if second > len(extra):
        raise ValueError('insufficient distinct windows under two-per-episode cap')
    doubles = set(rng.choice(extra, second, replace=False)) if second else set()
    chosen = rng.choice(ids, min(n, len(ids)), replace=False)
    out = []
    for ep in chosen.tolist():
        count = windows[ep]
        marginal = min(n / len(ids), 1.0) + (second / len(extra) if count > 1 and second else 0.0)
        for step in rng.choice(count, 1 + int(ep in doubles), replace=False).tolist():
            out.append((ep, step, marginal / count))
    return out


def balanced_lottery(counts, design_seed, draw_seed, size=256):
    """Draw a quota-constrained allocation from a recorded menu.

    Each menu entry assigns one cell to every window. The whole menu is
    fixed before the draw. Add a forced alternative for every feasible edge
    otherwise absent to prevent silent zero inclusion probabilities.
    """
    present = np.asarray(counts) > 0
    n = len(present)
    if not present.any(1).all() or n % 4:
        raise ValueError('need nonempty windows and four equal quotas')
    rng = np.random.default_rng(design_seed)
    slots = np.repeat(np.arange(4), n // 4)

    def assignment(force=None):
        loss = np.where(present, rng.random((n, 4)), np.inf)
        if force is not None:
            i, c = force
            loss[i] = np.inf
            loss[i, c] = 0
        try:
            _, j = linear_sum_assignment(loss[:, slots])
        except ValueError:
            # Preserve episode coverage and positivity when exact quotas are infeasible.
            # Incremental slot penalties sum to squared cell counts up to a constant.
            expanded = np.repeat(np.arange(4), n)
            _, j = linear_sum_assignment(loss[:, expanded] + (n + 1) * np.tile(np.arange(n), 4))
            return expanded[j]
        return slots[j]

    menu = [assignment() for _ in range(size)]
    for i, c in zip(*np.where(present)):
        if not any(v[i] == c for v in menu):
            menu.append(assignment((i, c)))
    menu = np.array(menu)
    idx = int(np.random.default_rng(draw_seed).integers(len(menu)))
    return menu[idx], (menu == menu[idx]).mean(0), menu, idx


def hierarchical_subset(entries, rng):
    """One independent episode per row, with prespecified 12/13 quotas."""
    episodes = sorted(set(e['episode'] for e in entries))
    slots = np.repeat(CELLS, [12, 13, 12, 13])
    if len(episodes) < len(slots):
        raise ValueError('too few clusters')
    edges = {(e['episode'], e['cell']) for e in entries}
    cost = np.array([[rng.random() if (ep, c) in edges else np.inf for ep in episodes] for c in slots])
    row, col = linear_sum_assignment(cost)
    picked = set()
    for i, j in zip(row, col):
        choices = [
            e['anchor_id'] for e in entries if e['episode'] == episodes[j] and e['cell'] == slots[i]
        ]
        picked.add(str(rng.choice(choices)))
    return picked


@torch.inference_mode()
@precise()
def capture_production(ds, m, cfg, models, root):
    from stable_worldmodel.world.world import _extract_init_goal
    from leom.data import episode_columns, verify_population
    from leom.collect_branches import sha, json_file

    ep, step = episode_columns(ds)
    verify_population(m, ep, step)
    ids, counts = np.unique(ep[np.isin(ep, m['val_ids'])], return_counts=True)
    windows = {
        int(i): int(k) - cfg['goal_offset'] for i, k in zip(ids, counts) if k > cfg['goal_offset']
    }
    n = cfg['n_anchors']
    sample = draw_windows(windows, n, np.random.default_rng(cfg['pair_seed']))
    pool = root / 'inputs'
    pool.mkdir(exist_ok=True, parents=True)
    ll = models.ll
    pi = HeadController(models.flow)
    candidates = []
    env = make_env()
    try:
        for pos, (episode, start, prob) in enumerate(sample):
            init, goal, _ = _extract_init_goal(ds, [episode], [start], cfg['goal_offset'])
            s = int(np.asarray(init.get('seed', [0])).flatten()[0])
            base = Anchor(
                '',
                s,
                init['state'][0],
                goal['goal_state'][0],
                init['pixels'][0],
                goal['goal'][0],
                None,
                np.tile(np.float32([0.12, 0]), (10, 1)),
                0,
            )
            reset(env, base)
            w = Window.single(ll.encode(base.initial_rgb[None]), 10)
            g = ll.encode(base.goal_rgb[None])
            prefix = []
            recent = False
            options = [[] for _ in CELLS]
            for t in range(0, cfg['budget_steps'] - 79, 5):
                distance = float((w.last - g).norm())
                gap = separation(env)
                cell = 2 * int(recent or gap <= 0) + int(distance < cfg['near_threshold'])
                options[cell].append(
                    (t, distance, gap, recent, w.z.cpu().numpy(), w.a.cpu().numpy(), bodies(env))
                )
                if t + 5 > cfg['budget_steps'] - 80:
                    break
                gen = torch.Generator().manual_seed(seed(cfg['anchor_seed'], episode, start, t))
                block = pi(w, g, gen=gen)
                raw = (block.reshape(5, 2) * models.std + models.mean).cpu().numpy()
                env.unwrapped.branch_contacts = 0
                for action in raw:
                    _, _, hit, trunc, _ = env.step(action)
                    if hit or trunc:
                        break
                    prefix.append(action.copy())
                if hit or trunc:
                    break
                recent = env.unwrapped.branch_contacts > 0
                w = w.push(block, ll.encode(env.render()[None]), 3)
            candidates.append((base, np.asarray(prefix, np.float32).reshape(-1, 2), options))
            if pos % 20 == 19:
                print('screened', pos + 1, flush=True)
    finally:
        env.close()
    sizes = np.array([[len(opt) for opt in c[2]] for c in candidates])
    print(
        'eligible episodes', len(windows), 'windows covering each cell', (sizes > 0).sum(0), flush=True
    )
    np.savez(root / 'screen.npz', sizes=sizes, windows=np.array(sample))
    assigned, cell_p, menu, index = balanced_lottery(sizes, cfg['design_seed'], cfg['allocation_seed'])
    np.savez(root / 'allocation.npz', menu=menu, draw=index)
    entries = []
    env = make_env()
    try:
        for i, (episode, start, window_p) in enumerate(sample):
            base, prefix, options = candidates[i]
            cell = assigned[i]
            rng = np.random.default_rng(seed(cfg['time_seed'], episode, start))
            t, d, gap, recent, z, act, state = options[cell][int(rng.integers(len(options[cell])))]
            reset(env, base)
            for action in prefix[:t]:
                env.step(action)
            np.testing.assert_allclose(bodies(env), state, rtol=0, atol=1e-6)
            key = digest(m['dataset_revision'], episode, start, t, prefix[:t].tobytes().hex())
            a = replace(
                base,
                key=key,
                prefix=prefix[:t],
                remaining=cfg['budget_steps'] - t,
                captured_z=z,
                captured_a=act,
                captured_state=state,
                captured_rgb=env.render().copy(),
            )
            path = pool / f'{key}.npz'
            np.savez(path, **vars(a))
            entries.append(
                dict(
                    anchor_id=key,
                    episode=episode,
                    start=start,
                    t=t,
                    remaining=a.remaining,
                    sha256=sha(path),
                    cell=CELLS[cell],
                    goal_distance=d,
                    separation=gap,
                    recent_contact=recent,
                    window_probability=window_p,
                    conditional_cell_probability=float(cell_p[i]),
                    times_in_cell=int(sizes[i, cell]),
                    eligible_times=int(sizes[i].sum()),
                    inclusion_probability=float(window_p * cell_p[i] / sizes[i, cell]),
                )
            )
    finally:
        env.close()
    subset = hierarchical_subset(entries, np.random.default_rng(cfg['hier_seed']))
    for e in entries:
        e['hier_subset'] = e['anchor_id'] in subset
    # Round robin, spreading expensive continuations across shards.
    entries.sort(key=lambda e: (not e['hier_subset'], e['cell'], e['anchor_id']))
    json_file(
        root / 'design.json',
        dict(
            eligible_episodes=len(windows),
            unique_episodes=len(set(e['episode'] for e in entries)),
            cell_counts=Counter(e['cell'] for e in entries),
            hier_counts=Counter(e['cell'] for e in entries if e['hier_subset']),
            allocation_index=index,
            allocation_count=len(menu),
            menu_sha256=sha(root / 'allocation.npz'),
        ),
    )
    temp = root / 'anchors.jsonl.tmp'
    temp.write_text(''.join(json.dumps(e) + '\n' for e in entries))
    temp.replace(root / 'anchors.jsonl')
