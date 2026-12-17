"""CPU only. Export paired measurements and frozen selector scores for local reanalysis."""

import json
import numpy as np
import torch
from scripts.phase1_check import ROOT, exports, rows, check, sha
from scripts.phase1_scores import geometry
from leom.train_heads import load_heads


@torch.inference_mode()
def main():
    models = exports(ROOT)
    check(ROOT, models)
    run = json.loads((ROOT / 'run.json').read_text())
    assert sha(run['mse_heads']) == run['hashes'][run['mse_heads']]
    h = load_heads(run['mse_heads'], 'cpu')[0]['hilbert'].eval()
    entries = rows(ROOT / 'anchors.jsonl')
    n = len(entries)
    data = []
    for e in entries:
        p = ROOT / 'anchors' / e['anchor_id']
        record = {key: e[key] for key in ('anchor_id', 'cell', 'episode', 'hier_subset')}
        b = rows(p / 'branches.jsonl')
        for i, r in enumerate(b):
            assert (r['candidate'], r['controller'], r['draw']) == (
                i // 12,
                ('mse', 'm1', 'm8')[i // 4 % 3],
                i % 4,
            )
        for key in ('m8_blocks', 'arrived', 'err_pos_end', 'err_angle_end', 'first_hit_step', 'steps'):
            record[key] = np.array([r[key] for r in b], float).reshape(8, 3, 4)
        for f in ('continuations', 'hier'):
            v = rows(p / (f + '.jsonl')) if (p / (f + '.jsonl')).exists() else []
            record[f] = np.array([r['success'] for r in v] or [None] * 96, float).reshape(8, 3, 4)
        with (
            np.load(p / 'anchor.npz') as a,
            np.load(p / 'candidates.npz') as c,
            np.load(p / 'costs/hilbert/actual.npz') as t,
            np.load(p / 'endpoints.npz') as ep,
        ):
            z = a['window_z'][-1]
            cmd = c['command']
            landing = ep['landing'].reshape(8, 3, 4, -1)
            record.update(
                z=z,
                g=a['goal_z'],
                cmd=cmd,
                k=c['k'].reshape(8),
                landing=landing,
                command=t['command'],
                actual=t['actual_endpoint'].reshape(8, 3, 4),
            )
        d = np.linalg.norm(cmd - z, axis=1)
        penalty = 1e4 * ((d < 5) & (d[0] >= 5))
        for name in ['stale', 'adapted', *models]:
            q = models[name][0] / p.name if name in models else p
            with (
                np.load(q / 'predictions' / f'{name}.npz') as pred,
                np.load(q / 'costs/hilbert' / f'{name}.npz') as cost,
            ):
                base = penalty + pred['tau_blocks']
                running = base - 5 * np.log(pred['p_arrive'].clip(1e-4))
                record[name + '_run'] = running
                record[name + '_cmd'] = base + 4 * record['command']
                mu = (pred['landing_samples'] * pred['weights'][..., None]).sum(1)
                record[name + '_err'] = np.where(
                    np.isfinite(record['actual']),
                    np.linalg.norm(landing - mu[:, None, None], axis=-1),
                    np.nan,
                )
                for field in ('mean_cost', 'mean_endpoint', 'upper_tail_cost'):
                    record[name + '_' + field] = running + 4 * cost[field]
        data.append(record)
    a = {k: np.stack([r[k] for r in data]) for k in data[0]}
    fold = np.random.default_rng(409).permutation(n) % 5
    for arm, name in [(1, 'adapted'), (2, 'matched')]:
        geo, lam = geometry(
            a['z'], a['cmd'], a['landing'][:, :, arm], a['arrived'][:, :, arm] == 1, run['eps'], fold
        )
        cost = (
            h(torch.tensor(geo.reshape(n * 8, -1)), torch.tensor(a['g']).repeat_interleave(8, 0))
            .numpy()
            .reshape(n, 8)
        )
        a[name + '_geo'] = a[name + '_run'] + 4 * cost
        a[name + '_lambda'] = lam
    for key in ('landing', 'z', 'cmd', 'g'):
        del a[key]
    np.savez_compressed(ROOT.parent / 'paired.npz', **a)


if __name__ == '__main__':
    main()
