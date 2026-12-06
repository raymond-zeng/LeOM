#!/usr/bin/env python3
"""Episode-clustered bootstrap CIs and paired cluster-permutation p-values."""
import argparse
import json
import numpy as np


def load_ep(path):
    with open(path) as f:
        d = json.load(f)
    return (
        np.asarray(d['episode_successes'], dtype=float),
        np.asarray(d['episodes'], dtype=int),
        d.get('row', {}),
    )


def cluster_stats(path_a, path_b, n_boot=5000, n_perm=10000, seed=0):
    sa, ea, ra = load_ep(path_a)
    sb, eb, rb = load_ep(path_b)
    if len(sa) != len(sb) or not np.array_equal(ea, eb):
        raise ValueError(f'Episode mismatch between {path_a} and {path_b}')
    uniq = np.unique(ea)
    ca = np.array([sa[ea == u].mean() for u in uniq])
    cb = np.array([sb[ea == u].mean() for u in uniq])
    wa = np.array([(ea == u).sum() for u in uniq], dtype=float)
    w = wa / wa.sum()
    diff_obs = float((w * (ca - cb)).sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    wb = wa[idx]
    wb = wb / wb.sum(axis=1, keepdims=True)
    ba = (wb * ca[idx]).sum(axis=1)
    bb = (wb * cb[idx]).sum(axis=1)
    bd = ba - bb

    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(uniq)))
    pd = (signs * (w * (ca - cb))[None, :]).sum(axis=1)
    pval = float((np.abs(pd) >= abs(diff_obs)).mean())
    return {
        'n_windows': len(sa),
        'n_clusters': len(uniq),
        'mean_a': float(sa.mean() * 100),
        'ci_a': (float(np.percentile(ba, 2.5) * 100), float(np.percentile(ba, 97.5) * 100)),
        'mean_b': float(sb.mean() * 100),
        'ci_b': (float(np.percentile(bb, 2.5) * 100), float(np.percentile(bb, 97.5) * 100)),
        'diff': diff_obs * 100,
        'ci_diff': (float(np.percentile(bd, 2.5) * 100), float(np.percentile(bd, 97.5) * 100)),
        'p_val': pval,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--boot', type=int, default=5000)
    ap.add_argument('--perm', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    r = cluster_stats(args.a, args.b, args.boot, args.perm, args.seed)
    print(
        f"N={r['n_windows']} (clusters={r['n_clusters']}): "
        f"{r['mean_a']:.1f}% [{r['ci_a'][0]:.1f}, {r['ci_a'][1]:.1f}] vs "
        f"{r['mean_b']:.1f}% [{r['ci_b'][0]:.1f}, {r['ci_b'][1]:.1f}] | "
        f"diff={r['diff']:+.1f} [{r['ci_diff'][0]:+.1f}, {r['ci_diff'][1]:+.1f}] | "
        f"p={r['p_val']:.4f}"
    )


if __name__ == '__main__':
    main()
