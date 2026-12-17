"""Diagnose epsilon-boundary arbitrage across real or imagined option hops.

Reads either:
  - `--hops <.pt>` (from `evaluate.py --save-hops`) to measure `||z_land - c|| / eps`,
    boundary saturation on arrived hops, step shrinkage, and (when `goal` + `--cost`
    are provided) phantom progress `cost(z_land, g) - cost(c, g)`;
  - `--trace <.trace.npz>` (from `evaluate.py --trace`) to measure Euclidean
    phantom progress `||z_land - g|| - ||c - g||` at real hop boundaries.

Examples:
    uv run python scripts/diag_arbitrage.py --hops landing.pt --hops2 commanded.pt --eps 10.27
    uv run python scripts/diag_arbitrage.py --trace landing.trace.npz --trace2 commanded.trace.npz --eps 10.27
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def _stats(x: np.ndarray) -> dict[str, float]:
    if len(x) == 0:
        return {'n': 0, 'mean': float('nan'), 'median': float('nan'), 'p90': float('nan')}
    return {
        'n': int(len(x)),
        'mean': float(np.mean(x)),
        'median': float(np.median(x)),
        'p90': float(np.percentile(x, 90)),
    }


def analyze_hops_dict(d: dict, eps: float, cost_fn=None, goal: torch.Tensor | None = None) -> dict:
    """Summarize ||z_land - c|| / eps and optional cost phantom progress on saved hops."""
    z0 = d['z0'].float()
    cmd = d['command'].float()
    land = d['landing'].float()
    ok = d['success'].bool().cpu().numpy()
    tau = d['tau'].float().cpu().numpy()

    err = (land - cmd).norm(dim=-1).cpu().numpy()
    rel = err / max(eps, 1e-8)
    cmd_dist = (cmd - z0).norm(dim=-1).cpu().numpy()
    land_dist = (land - z0).norm(dim=-1).cpu().numpy()
    boundary = (rel[ok] >= 0.7) & (rel[ok] <= 1.1)

    out = {
        'n_hops': int(len(z0)),
        'eps': float(eps),
        'hop_success_rate': float(ok.mean()) if len(ok) else float('nan'),
        'tau_mean': float(tau.mean()) if len(tau) else float('nan'),
        'cmd_dist': _stats(cmd_dist),
        'land_dist': _stats(land_dist),
        'err_all': _stats(err),
        'rel_eps_all': _stats(rel),
        'rel_eps_arrived': _stats(rel[ok]),
        'boundary_frac_arrived': float(boundary.mean()) if ok.any() else float('nan'),
    }
    if 'pred_p' in d:
        out['pred_p_mean'] = float(d['pred_p'].float().mean().item())
    if 'pred_tau' in d:
        out['pred_tau_mean'] = float(d['pred_tau'].float().mean().item())

    g = goal if goal is not None else d.get('goal')
    if g is not None:
        g = g.float()
        if cost_fn is None:
            c_cmd = (cmd - g).norm(dim=-1)
            c_land = (land - g).norm(dim=-1)
        else:
            with torch.no_grad():
                c_cmd = cost_fn(cmd, g)
                c_land = cost_fn(land, g)
        # Positive phantom progress means landing is farther from g than commanded c was.
        phantom = (c_land - c_cmd).cpu().numpy()
        out['phantom_cost_all'] = _stats(phantom)
        out['phantom_cost_arrived'] = _stats(phantom[ok])
    return out


def analyze_trace_dict(tr: dict, eps: float | None = None) -> dict:
    """Summarize Euclidean boundary phantom progress across closed hops in a `.trace.npz` file."""
    closed = np.asarray(tr['closed'], dtype=bool)
    arrived = np.asarray(tr['arrived'], dtype=bool)
    done = np.asarray(tr['done'], dtype=bool)
    d_goal = np.asarray(tr['d_goal'], dtype=np.float64)
    d_cmd_goal = np.asarray(tr['d_cmd_goal'], dtype=np.float64)
    d_cmd = np.asarray(tr['d_cmd'], dtype=np.float64) if 'd_cmd' in tr else None

    if len(closed) < 2:
        return {'n_hops': 0}

    # At block t >= 1 where `closed[t]` is True, `d_goal[t]` is ||z_land - g||,
    # whereas `d_cmd_goal[t - 1]` is ||c - g|| right before the hop closed & reset `cmd`.
    mask = closed[1:] & (~done[:-1])
    ok = arrived[1:][mask]
    land_g = d_goal[1:][mask]
    cmd_g = d_cmd_goal[:-1][mask]
    phantom = land_g - cmd_g

    out = {
        'n_hops': int(mask.sum()),
        'hop_success_rate': float(ok.mean()) if len(ok) else float('nan'),
        'd_cmd_goal_mean': float(cmd_g.mean()) if len(cmd_g) else float('nan'),
        'd_land_goal_mean': float(land_g.mean()) if len(land_g) else float('nan'),
        'phantom_euclid_all': _stats(phantom),
        'phantom_euclid_arrived': _stats(phantom[ok]),
        'phantom_positive_frac': float((phantom > 0).mean()) if len(phantom) else float('nan'),
    }
    if eps and d_cmd is not None:
        # At t-1, `d_cmd[t-1]` precedes the final block; only informative as an upper bound,
        # while exact ||z_land - c|| requires `--hops`. Keep optional summary clear.
        out['eps'] = float(eps)
        out['phantom_euclid_over_eps_arrived'] = _stats(phantom[ok] / eps)
    return out


def _print_summary(label: str, rep: dict):
    print(f'=== {label} ===')
    for k, v in rep.items():
        if isinstance(v, dict):
            print(f'  {k:28s}: n={v["n"]} mean={v["mean"]:.4f} med={v["median"]:.4f} p90={v["p90"]:.4f}')
        elif isinstance(v, float):
            print(f'  {k:28s}: {v:.4f}')
        else:
            print(f'  {k:28s}: {v}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hops', help='.pt saved via evaluate.py --save-hops')
    ap.add_argument('--hops2', help='optional second .pt to compare side-by-side')
    ap.add_argument('--trace', help='.trace.npz saved via evaluate.py --trace')
    ap.add_argument('--trace2', help='optional second .trace.npz to compare side-by-side')
    ap.add_argument('--eps', type=float, default=1.0)
    ap.add_argument('--heads', help='optional heads checkpoint for --cost evaluation')
    ap.add_argument('--cost', default='l2', choices=('l2', 'qrl', 'hilbert', 'hilbert_linear'))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', help='optional JSON output path')
    args = ap.parse_args()

    if not args.hops and not args.trace:
        raise SystemExit('Pass --hops <.pt> and/or --trace <.trace.npz>')

    cost_fn = None
    if args.heads and args.cost != 'l2':
        from leom.distance import make_cost
        from leom.train_heads import load_heads

        heads = load_heads(args.heads, torch.device(args.device))[0]
        cost_fn = make_cost(args.cost, heads)

    report = {}
    if args.hops:
        d1 = torch.load(args.hops, map_location=args.device, weights_only=False)
        report['hops_1'] = analyze_hops_dict(d1, args.eps, cost_fn=cost_fn)
        _print_summary(f'hops_1 ({Path(args.hops).name})', report['hops_1'])
    if args.hops2:
        d2 = torch.load(args.hops2, map_location=args.device, weights_only=False)
        report['hops_2'] = analyze_hops_dict(d2, args.eps, cost_fn=cost_fn)
        _print_summary(f'hops_2 ({Path(args.hops2).name})', report['hops_2'])
    if args.trace:
        tr1 = dict(np.load(args.trace, allow_pickle=False))
        report['trace_1'] = analyze_trace_dict(tr1, eps=args.eps)
        _print_summary(f'trace_1 ({Path(args.trace).name})', report['trace_1'])
    if args.trace2:
        tr2 = dict(np.load(args.trace2, allow_pickle=False))
        report['trace_2'] = analyze_trace_dict(tr2, eps=args.eps)
        _print_summary(f'trace_2 ({Path(args.trace2).name})', report['trace_2'])

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
