"""Checkpoint-free mechanical checks for PushT replay smoke shards."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from leom.collect_branches import validate_shard


def rank_signal(path):
    # Fixed one-hop mean Hilbert score, without planner gates or retries.
    scores = []
    for name in ('stale', 'adapted'):
        pred = path / 'predictions' / f'{name}.npz'
        if not pred.exists():
            return None
        with np.load(pred) as p, np.load(path / 'costs' / 'hilbert' / f'{name}.npz') as v:
            scores.append(p['tau_blocks'] - 5 * np.log(p['p_arrive'].clip(1e-4)) + 4 * v['mean_cost'])
    a, b = scores
    i, j = np.triu_indices(8, k=1)
    flipped = ((a[i] - a[j]) * (b[i] - b[j])) < 0
    return dict(
        top_changed=bool(a.argmin() != b.argmin()),
        pair_flips=int(flipped.sum()),
        fm_pair_flips=int(flipped[i > 0].sum()),
    )


def audit(root, limit=None):
    run = json.loads((root / 'run.json').read_text())
    paths = sorted(p for p in (root / 'anchors').iterdir() if p.is_dir() and not p.name.startswith('.'))
    if limit and len(paths) < limit:
        raise ValueError('missing anchors')
    rows, timing = [], {}
    diagnostics = {}
    expected = set(itertools.product(range(8), ('mse', 'm1', 'm8'), range(4)))
    for path in paths[:limit]:
        validate_shard(path, run['run_id'])
        reset = json.loads((path / 'reset.json').read_text())
        timing[path.name] = reset['elapsed_s']
        if max(reset['physics_error'].values()) >= 1e-6:
            raise ValueError('failed physics check')
        diagnostics[path.name] = dict(
            replay=reset,
            ranking=rank_signal(path),
            bytes=sum(f.stat().st_size for f in path.rglob('*') if f.is_file()),
        )
        batch, cont = [
            [json.loads(line) for line in (path / f'{key}.jsonl').read_text().splitlines()]
            for key in ('branches', 'continuations')
        ]
        if (
            len(batch) != 96
            or len(cont) != 96
            or {(b['candidate'], b['controller'], b['draw']) for b in batch} != expected
        ):
            raise ValueError('incomplete intervention grid')
        with np.load(path / 'endpoints.npz') as data, np.load(path / 'candidates.npz') as pool:
            if len(pool['command']) != 8 or len(set(pool['k'][1:])) != 7:
                raise ValueError('invalid candidate pool')
            paired = {(r['candidate'], r['draw']): r for r in batch if r['controller'] == 'm1'}
            for r in batch:
                r['k'] = int(pool['k'][r['candidate']])
                if r['controller'] == 'm8':
                    m1 = paired[r['candidate'], r['draw']]
                    if m1['execution_seed'] != r['execution_seed']:
                        raise ValueError('unpaired flow noise')
                    n = min(r['steps'], m1['steps'])
                    x, y = data['raw_actions'][[r['row'], m1['row']], :n]
                    r['changed'] = bool(np.max(np.abs(x - y)) > 1e-5)
            for i, (r, c) in enumerate(zip(batch, cont)):
                if (
                    r['row'] != i
                    or r['branch_id'] != c['branch_id']
                    or c['policy_id'] != 'm1'
                    or r['steps'] + c['extra_steps'] > reset['remaining']
                    or r['steps'] != data['action_count'][i]
                    or r['full_blocks'] != r['steps'] // 5
                    or r['endpoint_valid'] != data['valid'][i]
                    or r['endpoint_valid'] != (r['steps'] % 5 == 0)
                    or r['started_inside_eps'] != (r['start_command_norm'] < run['eps'])
                    or (r['arrived'] is None) == r['endpoint_valid']
                ):
                    raise ValueError(f'inconsistent branch {i}')
        rows.extend(batch)
    if not rows or len({r['branch_id'] for r in rows}) != len(rows):
        raise ValueError('missing or repeated branch IDs')

    def rate(rs):
        return dict(
            n=len(rs),
            action_changed_count=sum(r['changed'] for r in rs),
            fired_and_changed=sum(r['changed'] and r['m8_blocks'] > 0 for r in rs),
            m8_fire_rate=sum(r['m8_blocks'] > 0 for r in rs) / len(rs) if rs else None,
        )

    m8 = [r for r in rows if r['controller'] == 'm8']
    strata = {
        f'{kind}_{dist}': rate(
            [
                r
                for r in m8
                if (r['candidate'] == 0) == (kind == 'goal')
                and (r['start_command_norm'] < 12) == (dist == 'near')
            ]
        )
        for kind in ('goal', 'fm')
        for dist in ('near', 'far')
    }
    candidates = [r for r in m8 if r['candidate']]
    fm = rate(candidates)
    for inside in (True, False):
        strata['fm_inside' if inside else 'fm_outside'] = rate(
            [r for r in candidates if r['started_inside_eps'] == inside]
        )
    slots = [r for r in candidates if r['draw'] == 0]
    horizons = {}
    for k in sorted({r['k'] for r in slots}):
        group = [r for r in slots if r['k'] == k]
        horizons[k] = dict(slots=len(group), inside=sum(r['started_inside_eps'] for r in group))
    fired = [r for r in candidates if r['m8_blocks']]
    fraction = sum(r['started_inside_eps'] for r in slots) / len(slots)
    return dict(
        branches=len(rows),
        preflight=run.get('preflight'),
        diagnostics=diagnostics,
        fm_slots_by_horizon=horizons,
        fm_inside_share=fraction,
        limited_outside_slots=fraction > 0.4,
        fired_inside_one_block_share=(
            sum(r['started_inside_eps'] and r['full_blocks'] == 1 for r in fired) / len(fired)
            if fired
            else None
        ),
        projected_200_serial_seconds_without_hier=200 * sum(timing.values()) / len(timing),
        projected_200_anchor_bytes=200 * sum(d['bytes'] for d in diagnostics.values()) / len(timing),
        anchor_wall_seconds=timing,
        fm=fm,
        strata=strata,
        below_fire_gate=fm['m8_fire_rate'] < 0.25,
        started_inside_eps=sum(r['started_inside_eps'] for r in rows) / len(rows),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.limit), indent=2))
