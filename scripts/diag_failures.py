"""Why episodes fail, from `evaluate --trace` files (PushT).

Reads the per-block traces of several runs on the same episodes (the hierarchy
under different --plan-seed, optionally the oracle-subgoal agent) and reports:

  1. how often the same episode is solved across runs (is failure a property of
     the episode or of the draw?),
  2. how each failed episode failed, by its closest approach to PushT's success
     test (position error < 20 and block angle error < pi/9),
  3. what the hierarchy was doing in failed vs solved episodes (hops, timeouts,
     whether commands kept advancing toward the goal),
  4. whether pi tracking true future latents solves the episodes the hierarchy
     never does.

    python scripts/diag_failures.py \
        --hier results/fail_diag/pusht/episodes/hier_*_off150_p*.trace.npz \
        --oracle results/fail_diag/pusht/episodes/oracle_*_off150_*.trace.npz \
        --extra results/om_ablation/pusht/episodes/hier_*landing_nofb_off150*.json \
        --out results/fail_diag/pusht/failures_off150.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

POS_TOL, ANG_TOL = 20.0, np.pi / 9  # PushT eval_state
NEAR = 1.5  # closest approach within NEAR x the success thresholds counts as a near miss
CLASSES = ('near_miss', 'no_progress', 'drifted', 'stalled', 'improving')


def load(path):
    d = dict(np.load(path))
    d['name'] = Path(path).name.replace('.trace.npz', '')
    d['valid'] = ~d['done'].astype(bool)  # blocks before the env reported success
    return d


def success_ratio(d):
    """(blocks, envs): the success test as one number, < 1 means solved. inf after success."""
    r = np.maximum(d['err_pos'] / POS_TOL, d['err_angle'] / ANG_TOL)
    return np.where(d['valid'], r, np.inf)


def classify(d):
    """Per episode: class of failure (None if solved) and the features behind it."""
    r = success_ratio(d)
    T, N = r.shape
    tmin = r.argmin(0)
    ar = np.arange(N)
    r0, rmin, rend = r[0], r[tmin, ar], r[-1]
    late = r[(3 * T) // 4]
    cls = np.full(N, 'improving', dtype=object)
    cls[late - rend <= 0.1 * rmin] = 'stalled'  # close to its best for the last quarter, not gaining
    cls[rend > 1.5 * rmin] = 'drifted'  # got closer than it ended
    cls[rmin >= 0.8 * r0] = 'no_progress'
    cls[rmin < NEAR] = 'near_miss'
    cls[d['success']] = None
    binding = np.where(d['err_pos'][tmin, ar] / POS_TOL >= d['err_angle'][tmin, ar] / ANG_TOL, 'position', 'angle')
    feats = {
        'r0': r0, 'rmin': rmin, 'rend': rend, 'tmin_frac': tmin / max(T - 1, 1), 'binding': binding,
        'agent_at_min': d['err_agent'][tmin, ar], 'block_at_min': d['err_block'][tmin, ar],
        'angle_at_min_deg': np.degrees(d['err_angle'][tmin, ar]),
        'latent_min_over_eps': np.where(d['valid'], d['d_goal'], np.inf).min(0) / float(d['eps']),
    }
    return cls, feats


def hop_stats(d):
    """Per-episode hop behaviour of a HierAgent trace, over blocks before success."""
    v = d['valid']
    new, closed, arrived = (d[k].astype(bool) & v for k in ('new_hop', 'closed', 'arrived'))
    n_closed = closed.sum(0)
    # a new command further from the goal than the previous command was
    dcg = np.where(new, d['d_cmd_goal'], np.nan)
    retreat = np.zeros(v.shape[1])
    hops = np.zeros(v.shape[1])
    for i in range(v.shape[1]):
        x = dcg[:, i][~np.isnan(dcg[:, i])]
        hops[i] = len(x)
        retreat[i] = (np.diff(x) > 0).mean() if len(x) > 1 else np.nan
    blocks = v.sum(0)
    return {
        'blocks': blocks, 'hops': hops, 'blocks_per_hop': blocks / np.maximum(hops, 1),
        'timeout_rate': np.where(n_closed > 0, (closed & ~arrived).sum(0) / np.maximum(n_closed, 1), np.nan),
        'retreating_cmds': retreat,
        # the command is no closer to the goal than the agent already is
        'cmd_not_ahead': ((d['d_cmd_goal'] >= d['d_goal']) & v).sum(0) / np.maximum(blocks, 1),
        'pred_p': np.where(v, d['pred_p'], np.nan),
    }


def mean(x, m):
    x = np.asarray(x, dtype=float)[m]
    return float(np.nanmean(x)) if x.size and not np.isnan(x).all() else float('nan')


def same_episodes(a, b):
    return np.array_equal(a['episodes'], b['episodes']) and np.array_equal(a['starts'], b['starts'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hier', nargs='+', required=True, help='HierAgent *.trace.npz, same episodes')
    ap.add_argument('--oracle', nargs='*', default=[], help='OracleAgent *.trace.npz, same episodes')
    ap.add_argument('--extra', nargs='*', default=[],
                    help='untraced runs (episodes/*.json) to add to the solve counts')
    ap.add_argument('--out')
    args = ap.parse_args()

    runs = [load(p) for p in sorted(args.hier)]
    oracles = [load(p) for p in sorted(args.oracle)]
    ref = runs[0]
    for d in runs[1:] + oracles:
        if not same_episodes(ref, d):
            raise SystemExit(f'{d["name"]}: episodes differ from {ref["name"]}')
    N = len(ref['success'])
    rep = {'n_episodes': N, 'runs': {}, 'oracle': {}}

    # 1. the same episode across runs
    succ = {d['name']: d['success'].astype(bool) for d in runs}
    for p in sorted(args.extra):
        j = json.loads(Path(p).read_text())
        if j['episodes'] == ref['episodes'].tolist() and j['starts'] == ref['starts'].tolist():
            succ[Path(p).stem] = np.asarray(j['episode_successes'], dtype=bool)
        else:
            print(f'skipping {p}: episodes differ')
    S = np.stack(list(succ.values()))
    count = S.sum(0)
    print(f'== {N} episodes, {len(S)} runs of the hierarchy')
    for k, v in succ.items():
        print(f'  {100 * v.mean():5.1f}%  {k}')
    flips = [float((S[i] != S[j]).mean()) for i in range(len(S)) for j in range(i + 1, len(S))]
    hist = {int(k): int(v) for k, v in sorted(Counter(count.tolist()).items())}
    if flips:  # needs two runs
        print(f'  pairs of runs disagree on {100 * np.mean(flips):.1f}% of episodes '
              f'(range {100 * min(flips):.1f}-{100 * max(flips):.1f})')
    print(f'  runs solving each episode: {hist}')
    print(f'  never solved {100 * (count == 0).mean():.1f}%, always {100 * (count == len(S)).mean():.1f}%, '
          f'by at least one {100 * (count > 0).mean():.1f}%, mean single run {100 * S.mean():.1f}%')
    rep['across_runs'] = {'success': {k: float(v.mean()) for k, v in succ.items()}, 'pair_disagreement': flips,
                          'solve_count_hist': hist, 'never': float((count == 0).mean()),
                          'always': float((count == len(S)).mean()), 'any': float((count > 0).mean())}
    never, sometimes = count == 0, (count > 0) & (count < len(S))

    # 2. how failures fail, 3. what the hierarchy was doing
    for d in runs:
        cls, f = classify(d)
        fail = ~d['success'].astype(bool)
        r = {'success': float(d['success'].mean()), 'classes': {}, 'classes_never': {}, 'classes_sometimes': {}}
        print(f'\n== {d["name"]}: {100 * r["success"]:.1f}% solved, {int(fail.sum())} failures')
        print(f'  {"class":12s} {"of failures":>11s} {"never-solved":>13s} {"sometimes":>10s}   closest approach (x threshold), where')
        for c in CLASSES:
            m = cls == c
            r['classes'][c] = float(m.sum() / max(fail.sum(), 1))
            r['classes_never'][c] = float((m & never).sum() / max((fail & never).sum(), 1))
            r['classes_sometimes'][c] = float((m & sometimes).sum() / max((fail & sometimes).sum(), 1))
            print(f'  {c:12s} {100 * r["classes"][c]:10.1f}% {100 * r["classes_never"][c]:12.1f}% '
                  f'{100 * r["classes_sometimes"][c]:9.1f}%   rmin {mean(f["rmin"], m):5.2f}  '
                  f'at {100 * mean(f["tmin_frac"], m):3.0f}% of the episode, end {mean(f["rend"], m):5.2f}')
        nm = cls == 'near_miss'
        r['near_miss'] = {
            'binding_position': mean(f['binding'] == 'position', nm),
            'agent_px': mean(f['agent_at_min'], nm), 'block_px': mean(f['block_at_min'], nm),
            'angle_deg': mean(f['angle_at_min_deg'], nm),
        }
        r['failures'] = {
            'start_ratio': mean(f['r0'], fail), 'closest_ratio': mean(f['rmin'], fail), 'end_ratio': mean(f['rend'], fail),
            'closest_q': np.quantile(f['rmin'][fail], [0.1, 0.25, 0.5, 0.75, 0.9]).tolist() if fail.any() else [],
            'latent_arrived': mean(f['latent_min_over_eps'] < 1.0, fail),
            'agent_px_at_closest': mean(f['agent_at_min'], fail), 'block_px_at_closest': mean(f['block_at_min'], fail),
            'angle_deg_at_closest': mean(f['angle_at_min_deg'], fail),
        }
        fl = r['failures']
        print(f'  near misses: position binds in {100 * r["near_miss"]["binding_position"]:.0f}%; at closest approach '
              f'agent {r["near_miss"]["agent_px"]:.1f}px, block {r["near_miss"]["block_px"]:.1f}px, '
              f'angle {r["near_miss"]["angle_deg"]:.1f} deg (thresholds: 20px joint, 20 deg)')
        print(f'  all failures: ratio start {fl["start_ratio"]:.2f} -> closest {fl["closest_ratio"]:.2f} -> end '
              f'{fl["end_ratio"]:.2f}; closest quantiles 10/25/50/75/90% {np.round(fl["closest_q"], 2).tolist()}')
        print(f'  at closest approach: agent {fl["agent_px_at_closest"]:.1f}px, block {fl["block_px_at_closest"]:.1f}px, '
              f'angle {fl["angle_deg_at_closest"]:.1f} deg; latent within eps of the goal at some block in '
              f'{100 * fl["latent_arrived"]:.1f}% of failures')
        if 'new_hop' in d:
            h = hop_stats(d)
            ok = ~fail
            r['hops'] = {}
            print(f'  {"hop behaviour":22s} {"solved":>8s} {"failed":>8s} {"never":>8s}')
            for k in ('blocks', 'hops', 'blocks_per_hop', 'timeout_rate', 'retreating_cmds', 'cmd_not_ahead'):
                r['hops'][k] = {'solved': mean(h[k], ok), 'failed': mean(h[k], fail), 'never': mean(h[k], fail & never)}
                print(f'  {k:22s} {r["hops"][k]["solved"]:8.3f} {r["hops"][k]["failed"]:8.3f} {r["hops"][k]["never"]:8.3f}')
            pp = h['pred_p']
            r['hops']['pred_p'] = {'solved': float(np.nanmean(pp[:, ok])) if ok.any() else float('nan'),
                                   'failed': float(np.nanmean(pp[:, fail])) if fail.any() else float('nan')}
            print(f'  {"pred_p":22s} {r["hops"]["pred_p"]["solved"]:8.3f} {r["hops"]["pred_p"]["failed"]:8.3f}')
        rep['runs'][d['name']] = r

    # 4. can pi follow the demonstration where the hierarchy fails?
    for d in oracles:
        s = d['success'].astype(bool)
        cls, _ = classify(d)
        o = {'success': float(s.mean()), 'on_never': mean(s, never), 'on_sometimes': mean(s, sometimes),
             'on_always': mean(s, count == len(S)),
             'classes': {c: float((cls == c).sum() / max((~s).sum(), 1)) for c in CLASSES}}
        print(f'\n== {d["name"]}: {100 * o["success"]:.1f}% solved; on episodes the hierarchy never / sometimes / always '
              f'solves: {100 * o["on_never"]:.1f}% / {100 * o["on_sometimes"]:.1f}% / {100 * o["on_always"]:.1f}%')
        print('  failure classes: ' + ', '.join(f'{c} {100 * v:.0f}%' for c, v in o['classes'].items()))
        rep['oracle'][d['name']] = o

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
