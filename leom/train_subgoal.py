"""Learned subgoal proposer for the planner (search='learned').

    uv run python -m leom.train_subgoal --task pusht --latents latents/pusht.pt \
        --kind flow --out runs/pusht/subgoal_fm_s0.pt

Two proposer architectures are supported via `--kind`:
  mlp   deterministic MSE regressor (baseline; averages across multimodal routes)
  flow  Conditional Flow Matching (OT-CFM) generative proposer p(c | z, g, k):
        samples diverse, sharp, on-manifold subgoals without snapping or a bank.

Reports (every --eval-every, held-out episodes) the mean latent error against
two baselines that, like the head, do not know how far away g is: staying put
(z), and stepping straight toward g at the median latent move per block. For
`--kind flow`, also reports validation CFM loss, best-of-8 error (mode coverage),
and sample diversity. At each eval it writes <out>.pt (latest), a kept
<out>.step<N>.pt, and <out>.state.pt (optimizer, schedule, RNG): rerunning
resumes, or exits if done.
"""

import argparse
from pathlib import Path

import torch

from leom.data import add_split_args, resolve_split, check_resume, split_identity
from leom.common import CSVLog, fmt, pick_device, results_dir, run_tag, save_atomic, seed_all
from leom.data import LatentBuffer
from leom.heads import FlowMatchingSubgoalHead, SubgoalHead
from leom.tasks import TASKS


def sample(buf, B, k_max, goal_max, gen=None, cross_frac: float = 0.0,
           cost_fn=None, cross_pool: int = 16):
    """Start rows, goals 1..goal_max blocks later (clipped to the episode),
    offsets k and their targets: the frame k blocks ahead, or the goal if
    that is closer.

    When `cross_frac > 0` and `cost_fn` (e.g., frozen HilbertHead) is given,
    replaces `cross_frac` of goals with cross-episode stitched goals: for each
    real k-step transition (z -> target), picks from `cross_pool` random buffer
    states the cross-episode goal `g` toward which (z -> target) makes the
    largest temporal progress `cost(z, g) - cost(target, g) > 0`.
    """
    dev = buf.device
    rows = buf.sample_rows(B, 2, 1, gen)
    K = torch.randint(1, goal_max + 1, (B,), generator=gen).to(dev)
    g_rows = buf.future(rows, K)
    k = torch.randint(1, k_max + 1, (B,), generator=gen).to(dev)
    t_rows = torch.minimum(buf.future(rows, k), g_rows)
    z, g, target = buf.z[rows], buf.z[g_rows], buf.z[t_rows]
    offs = (g_rows - rows) // buf.frameskip

    n_cross = int(round(B * cross_frac)) if (cross_frac > 0.0 and cost_fn is not None) else 0
    if n_cross > 0:
        with torch.no_grad():
            zc = z[:n_cross]
            kc = k[:n_cross]
            tc = buf.z[buf.future(rows[:n_cross], kc)]
            cand_rows = buf.random_rows(n_cross * cross_pool, gen)
            gc = buf.z[cand_rows]  # (n_cross * M, D)
            d0 = cost_fn(zc.repeat_interleave(cross_pool, 0), gc).view(n_cross, cross_pool)
            d1 = cost_fn(tc.repeat_interleave(cross_pool, 0), gc).view(n_cross, cross_pool)
            prog = d0 - d1
            best_prog, best_j = prog.max(dim=1)
            picked = gc.view(n_cross, cross_pool, -1)[torch.arange(n_cross, device=dev), best_j]
            use = best_prog > 0.0
            if use.any():
                g = g.clone()
                target = target.clone()
                g[:n_cross] = torch.where(use[:, None], picked, g[:n_cross])
                target[:n_cross] = torch.where(use[:, None], tc, target[:n_cross])
    return z, g, k, target, offs


def estimate_residual_scale(buf, k_max, goal_max, gap, n=16384, gen=None):
    """Per-dim std of (target - straight_line_anchor) so flow residuals are O(1)."""
    z, g, k, target, _ = sample(buf, min(n, max(2048, len(buf))), k_max, goal_max, gen)
    gz = g - z
    frac = (k * gap / gz.norm(dim=-1).clamp(min=1e-6)).clamp(max=1.0)[:, None]
    anc = z + frac * gz
    return (target - anc).std(0).clamp(min=1e-3)


def subgoal_checkpoint(head, args=None) -> dict:
    is_flow = isinstance(head, FlowMatchingSubgoalHead)
    ck = {
        'kind': 'flow' if is_flow else 'mlp',
        'state': head.state_dict(),
        'latent_dim': head.latent_dim if is_flow else head.net[-1].out_features,
        'k_max': head.k_max,
        'hidden': head.hidden if is_flow else head.net[0].out_features,
    }
    if is_flow:
        ck.update(depth=head.depth, n_steps=head.n_steps, temp=head.temp, time_dim=head.time_dim)
    if args is not None:
        ck['args'] = args if isinstance(args, dict) else vars(args)
    return ck


def load_subgoal(path, device='cpu', trainable: bool = False):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    kind = ck.get('kind', 'mlp')
    if kind == 'flow':
        head = FlowMatchingSubgoalHead(
            ck['latent_dim'], ck['k_max'], ck['hidden'],
            depth=ck.get('depth', 3),
            n_steps=ck.get('n_steps', 8),
            temp=ck.get('temp', 1.0),
            time_dim=ck.get('time_dim', 64),
        )
    elif kind == 'mlp':
        head = SubgoalHead(ck['latent_dim'], ck['k_max'], ck['hidden'])
    else:
        raise ValueError(f'unknown subgoal head kind {kind!r}')
    head.load_state_dict(ck['state'])  # includes gap (and scale for flow)
    head = head.to(device)
    if not trainable:
        head.eval().requires_grad_(False)
    return head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--latents', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kind', default='flow', choices=('mlp', 'flow'),
                    help='mlp: deterministic MSE head; flow: Conditional Flow Matching proposer')
    ap.add_argument('--frac', type=float, default=None)
    ap.add_argument('--steps', type=int, default=30_000)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--hidden', type=int, default=1024)
    ap.add_argument('--depth', type=int, default=3)
    ap.add_argument('--flow-steps', type=int, default=8, help='Euler integration steps for --kind flow')
    ap.add_argument('--flow-temp', type=float, default=1.0, help='base noise scale at sampling time')
    ap.add_argument('--k-max', type=int, default=8, help='blocks; match the option model T_max')
    ap.add_argument('--goal-max', type=int, default=40, help='blocks; cover the eval goal offsets')
    ap.add_argument('--cross-frac', type=float, default=0.0,
                    help='fraction of batch relabeled with cross-episode stitched goals (needs --heads with hilbert)')
    ap.add_argument('--cross-pool', type=int, default=16,
                    help='candidate cross-episode goals scored per row when --cross-frac > 0')
    ap.add_argument('--heads', help='train_heads checkpoint providing hilbert cost for --cross-frac > 0')
    ap.add_argument('--eval-every', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    add_split_args(ap)
    args = ap.parse_args()
    split_kw = resolve_split(args)

    gen = seed_all(args.seed)
    dev = pick_device(args.device)
    buf = LatentBuffer.load(args.latents, dev, 'train', **split_kw)
    val = LatentBuffer.load(args.latents, dev, 'val', **split_kw)
    cross_cost = None
    if args.cross_frac > 0.0:
        if not args.heads:
            raise SystemExit('--cross-frac > 0 requires --heads with a hilbert head')
        from leom.train_heads import load_heads
        hs, _ = load_heads(args.heads, dev)
        if 'hilbert' not in hs:
            raise SystemExit('--cross-frac > 0 requires a hilbert head in --heads')
        cross_cost = hs['hilbert']
    D = buf.latent_dim
    gap = buf.consecutive_gap(0.5)  # median latent move per block: the head's straight-line step
    if args.kind == 'flow':
        res_scale = estimate_residual_scale(buf, args.k_max, args.goal_max, gap, gen=gen)
        head = FlowMatchingSubgoalHead(
            D, args.k_max, args.hidden, depth=args.depth, gap=gap, scale=res_scale,
            n_steps=args.flow_steps, temp=args.flow_temp,
        ).to(dev)
    else:
        head = SubgoalHead(D, args.k_max, args.hidden, depth=args.depth, gap=gap).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    out = Path(args.out if args.out.endswith('.pt') else f'{args.out}.pt')
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_name(f'{out.stem}.state.pt')
    parts = {'head': head, 'opt': opt, 'sched': sched}
    start = 1
    if state_path.exists():  # rerun after a timed-out job: continue from the last eval
        st = torch.load(state_path, map_location=dev, weights_only=True)
        check_resume(st, args)
        for k, m in parts.items():
            m.load_state_dict(st[k])
        gen.set_state(st['gen'])
        start = st['step'] + 1
        if start > args.steps:
            print(f'[subgoal] {out} already trained ({st["step"]} steps)')
            return
        print(f'[subgoal] resuming at step {start}')
    log_tag = run_tag(kind=args.kind, frac=args.frac, s=args.seed)
    log = CSVLog(results_dir(args.task) / f'subgoal_{log_tag}.csv')
    print(f'[subgoal] kind={args.kind} D={D} rows={len(buf)} k_max={args.k_max} goal_max={args.goal_max}')

    for step in range(start, args.steps + 1):
        head.train()
        z, g, k, target, _ = sample(buf, args.batch, args.k_max, args.goal_max, gen,
                                    cross_frac=args.cross_frac, cost_fn=cross_cost,
                                    cross_pool=args.cross_pool)
        if args.kind == 'flow':
            loss = head.loss(z, g, k, target, gen=gen)
        else:
            loss = (head(z, g, k) - target).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            head.eval()
            with torch.no_grad():
                z, g, k, target, _ = sample(val, 8192, args.k_max, args.goal_max, gen)
                gz = g - z
                frac = (k * gap / gz.norm(dim=-1).clamp(min=1e-6)).clamp(max=1.0)[:, None]
                pred = head(z, g, k)
                row = {
                    'step': step, 'loss': loss.item(),
                    'err': (pred - target).norm(dim=-1).mean().item(),
                    'err_stay': (z - target).norm(dim=-1).mean().item(),
                    'err_line': (z + frac * gz - target).norm(dim=-1).mean().item(),
                }
                if args.kind == 'flow':
                    row['val_loss'] = head.loss(z, g, k, target, gen=gen).item()
                    # mode coverage (best-of-8) & spread on a 1024-row subset
                    m, nv = 8, min(1024, len(z))
                    zm = z[:nv].repeat_interleave(m, 0)
                    gm = g[:nv].repeat_interleave(m, 0)
                    km = k[:nv].repeat_interleave(m, 0)
                    samps = head.sample(zm, gm, km, gen=gen).view(nv, m, D)
                    dists = (samps - target[:nv, None]).norm(dim=-1)
                    row['err_best8'] = dists.min(dim=1).values.mean().item()
                    row['diversity'] = samps.std(dim=1).norm(dim=-1).mean().item()
            print(f'[subgoal {step}] {fmt(row)}')
            log.write(**row)
            ck = subgoal_checkpoint(head, args)
            save_atomic(ck, out)  # latest, read by evaluate --subgoal
            save_atomic(ck, out.with_name(f'{out.stem}.step{step}.pt'))  # kept
            save_atomic({'split_identity': split_identity(args), 'step': step, 'gen': gen.get_state(),
                         **{k: m.state_dict() for k, m in parts.items()}}, state_path)


if __name__ == '__main__':
    main()
