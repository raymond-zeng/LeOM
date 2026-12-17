"""Scale of each planner cost on the same validation pairs.

The planner scores a hop as w_tau * tau - w_fail * log p + w_dist * cost(landing, g),
so a cost head with a larger scale buys ambition (low-p commands, tier-3 search) at
a fixed w_dist. This prints mean and quantiles of Hilbert and of each d_H head given
by --option NAME=PATH, on same-episode future pairs (by block offset) and on random
pairs, plus the per-anchor Spearman against data-time offsets.

    python scripts/diag_dh_scale.py --latents latents/pusht.pt --heads runs/pusht/heads_s0.pt \
        --option qrl=runs/pusht/option_fm_s0.pt --option smdp=runs/pusht/option_fm_smdp_s0.pt \
        --out results/smdp_guided/pusht/dh_scale.json
"""

import argparse
import json
from pathlib import Path

import torch

from leom.data import add_split_args, resolve_split
from leom.data import LatentBuffer
from leom.distance import make_cost
from leom.metrics import anchor_candidates, per_anchor_spearman
from leom.train_heads import load_heads
from leom.train_option import load_option

BUCKETS = ((1, 5), (6, 20), (21, 60))


def stats(d: torch.Tensor) -> dict:
    if d.numel() == 0:  # e.g. no long offsets in short episodes
        return dict.fromkeys(('mean', 'p10', 'p50', 'p90'), float('nan'))
    q = torch.quantile(d.float().flatten().cpu(), torch.tensor([0.1, 0.5, 0.9])).tolist()
    return {'mean': d.float().mean().item(), 'p10': q[0], 'p50': q[1], 'p90': q[2]}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--latents', required=True)
    ap.add_argument('--heads', required=True)
    ap.add_argument('--option', action='append', default=[], metavar='NAME=PATH')
    ap.add_argument('--n-anchor', type=int, default=512)
    ap.add_argument('--n-cand', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out')
    add_split_args(ap, add_frac=True)
    args = ap.parse_args()
    split_kw = resolve_split(args)

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    val = LatentBuffer.load(args.latents, dev, 'val', **split_kw)
    gen = torch.Generator().manual_seed(args.seed)
    rows, cand, offs = anchor_candidates(val, args.n_anchor, args.n_cand, gen=gen)
    za = val.z[rows].repeat_interleave(args.n_cand, 0)
    zc = val.z[cand].flatten(0, 1)
    n = len(za)
    ra, rb = val.z[val.random_rows(n, gen)], val.z[val.random_rows(n, gen)]

    costs = {}
    heads = load_heads(args.heads, dev)[0]
    if 'hilbert' in heads:
        costs['hilbert'] = make_cost('hilbert', heads)
    for spec in args.option:
        name, path = spec.split('=', 1)
        _, dH, ocfg = load_option(path, dev)
        costs[f'dH[{name}]'] = make_cost('dH', {'dH': dH})
        if ocfg.get('dH_loss') == 'smdp_td':
            costs[f'dH_linear[{name}]'] = make_cost('dH_linear', {'dH': dH}, gamma=ocfg.get('dH_gamma', 0.99))

    report = {}
    print(f'{"cost":28s} {"spearman":>8s} | ' + ' | '.join(f'k {lo}-{hi}: mean (p50)' for lo, hi in BUCKETS)
          + ' | random: mean (p10 / p50 / p90)')
    for name, cost in costs.items():
        d = cost(za, zc).view(args.n_anchor, args.n_cand)
        r = {'spearman': per_anchor_spearman(d, offs.float()), 'random': stats(cost(ra, rb))}
        for lo, hi in BUCKETS:
            m = (offs >= lo) & (offs <= hi)
            r[f'k{lo}_{hi}'] = stats(d[m])
        report[name] = r
        print(f'{name:28s} {r["spearman"]:8.3f} | '
              + ' | '.join(f'{r[f"k{lo}_{hi}"]["mean"]:7.2f} ({r[f"k{lo}_{hi}"]["p50"]:6.2f})' for lo, hi in BUCKETS)
              + f' | {r["random"]["mean"]:7.2f} ({r["random"]["p10"]:.2f} / {r["random"]["p50"]:.2f} / {r["random"]["p90"]:.2f})')
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
