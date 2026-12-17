"""Phase 0 measures on a frozen low level, from its latent cache.

    uv run python -m leom.diagnose --task pusht --latents latents/pusht.pt

Probe-read open-loop rollout error at 8/16/32 blocks (probes fit per model;
never compare models by error in their own latent spaces), Metro-WM's
saturation curve, effective rank, and the per-anchor Spearman of latent l2
against within-episode block offset. Run on every model the plan compares.
"""

import argparse
import json

import torch

from leom.data import add_split_args, resolve_split
from leom.common import CSVLog, fmt, pick_device, results_dir, seed_all
from leom.data import LatentBuffer
from leom.lowlevel import load_lewm
from leom.metrics import (anchor_candidates, effective_rank, fit_probe,
                          per_anchor_spearman, rollout_probe_error,
                          saturation_curve)
from leom.tasks import TASKS


@torch.no_grad()
def diagnose(lowlevel, train: LatentBuffer, val: LatentBuffer, probe_key=None, gen=None):
    out = {}
    if probe_key and probe_key in train.extras:
        n = min(len(train), 200_000)
        idx = torch.randperm(len(train), generator=gen)[:n].to(train.device)
        probe = fit_probe(train.z[idx], train.extras[probe_key][idx])
        out['probe_err_1'] = float((probe(val.z) - val.extras[probe_key]).norm(dim=-1).mean())
        if lowlevel is not None:
            for h, e in rollout_probe_error(lowlevel, val, probe, probe_key, gen=gen).items():
                out[f'rollout_err_{h}'] = e
    for d, v in saturation_curve(val, gen=gen).items():
        out[f'saturation_{d}'] = v
    out['eff_rank'] = effective_rank(val.z[:20000])
    rows, cand, offs = anchor_candidates(val, 128, 32, gen=gen)
    l2 = (val.z[rows][:, None] - val.z[cand]).norm(dim=-1)
    out['spearman_l2_datatime'] = per_anchor_spearman(l2, offs.float())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--latents', required=True)
    ap.add_argument('--lewm', help='omit to skip rollout error')
    ap.add_argument('--probe-key', help="extras column the state probe reads (default: the task's)")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--tag', default='')
    add_split_args(ap, add_frac=True)
    args = ap.parse_args()
    split_kw = resolve_split(args)
    gen = seed_all(args.seed)
    dev = pick_device(args.device)
    train = LatentBuffer.load(args.latents, dev, 'train', **split_kw)
    val = LatentBuffer.load(args.latents, dev, 'val', **split_kw)
    ll = load_lewm(args.lewm, TASKS[args.task]['frameskip'], dev) if args.lewm else None
    out = diagnose(ll, train, val, args.probe_key or TASKS[args.task]['probe'], gen)
    print(fmt(out))
    row = CSVLog(results_dir(args.task) / 'diagnose.csv').write(
        latents=args.latents, lewm=args.lewm, tag=args.tag, **out)
    (results_dir(args.task) / f'diagnose{args.tag}.json').write_text(json.dumps(row, indent=2))


if __name__ == '__main__':
    main()
