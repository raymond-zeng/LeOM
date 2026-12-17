"""Preflight for the original seed-zero PushT archives."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from leom.data import episode_columns, read_manifest, verify_population
from leom.evaluate import eval_starts


def audit_split(ds, manifest, cache, archives):
    m = read_manifest(manifest, task='pusht', split_seed=0, frac=1.0, val_frac=0.05)
    ep, steps = episode_columns(ds)
    verify_population(m, ep, steps)
    verify_population(m, cache['episode'].numpy(), cache['step'].numpy())
    if cache.get('split_sha256') not in (None, m['split_sha256']):
        raise ValueError('cache manifest mismatch')
    if not (
        np.array_equal(ep, cache['episode'].numpy()) and np.array_equal(steps, cache['step'].numpy())
    ):
        raise ValueError('raw/cache row alignment mismatch')
    train, val = set(m['train_ids']), set(m['val_ids'])
    if train & val:
        raise ValueError('episode overlap')
    checked = {}
    for path in archives:
        d = json.loads(path.read_text())
        r = d['row']
        if r['seed'] != 0 or r['eval_split'] != 'val' or r.get('cross_episode'):
            raise ValueError(f'unexpected archive protocol {path}')
        observed = (d['episodes'], d['starts'])
        expected = eval_starts(ds, r['num_eval'], r['goal_offset'], 0, manifest=m)
        if expected != observed or set(observed[0]) - val:
            raise ValueError(f'archive pair mismatch {path}')
        checked[path.name] = len(set(observed[0]))
    if not checked:
        raise ValueError('no archive files found')
    return dict(
        split_sha256=m['split_sha256'],
        train=len(train),
        val=len(val),
        overlap=len(train & val),
        exact_archive_pairs=True,
        sampled_episodes=checked,
    )


if __name__ == '__main__':
    import stable_worldmodel as swm

    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--cache', default='latents/pusht.pt')
    args = ap.parse_args()
    m = read_manifest(args.manifest)
    data = swm.data.load_dataset(m['dataset_id'])
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    archives = Path('results/om_ablation/pusht/episodes').glob('*.json')
    print(json.dumps(audit_split(data, m, cache, archives), indent=2))
