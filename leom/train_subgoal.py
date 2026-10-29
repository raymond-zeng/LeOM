"""Learned subgoal proposer for the planner (search='learned').

    uv run python -m leom.train_subgoal --task pusht --latents latents/pusht.pt \
        --out runs/pusht/subgoal_s0.pt

Restricting the planner's commands to the eval episode's own demonstration
frames (search='demo') lifted PushT success to near the oracle (offset 150:
56% vs 61%, against 41% for the unconstrained search): frame subgoals work
when they are realistic states on the way to the goal. This head proposes
them without a demonstration: from z and a goal g up to --goal-max blocks
later in the same trajectory, it regresses the latent k blocks ahead
(k <= --k-max, or the goal itself if that is closer), trained on cached
latents like pi.

Reports (every --eval-every, held-out episodes) the mean latent error against
two baselines that, like the head, do not know how far away g is: staying put
(z), and stepping straight toward g at the median latent move per block. At
each eval it writes <out>.pt (latest), a kept <out>.step<N>.pt, and
<out>.state.pt (optimizer, schedule, RNG): rerunning resumes, or exits if done.
"""

import argparse
from pathlib import Path

import torch

from leom.common import CSVLog, fmt, pick_device, results_dir, run_tag, save_atomic, seed_all
from leom.data import LatentBuffer
from leom.heads import SubgoalHead
from leom.tasks import TASKS


def sample(buf, B, k_max, goal_max, gen=None):
    """Start rows, goals 1..goal_max blocks later (clipped to the episode),
    offsets k and their targets: the frame k blocks ahead, or the goal if
    that is closer."""
    dev = buf.device
    rows = buf.sample_rows(B, 2, 1, gen)
    K = torch.randint(1, goal_max + 1, (B,), generator=gen).to(dev)
    g_rows = buf.future(rows, K)
    k = torch.randint(1, k_max + 1, (B,), generator=gen).to(dev)
    t_rows = torch.minimum(buf.future(rows, k), g_rows)
    return buf.z[rows], buf.z[g_rows], k, buf.z[t_rows], (g_rows - rows) // buf.frameskip


def load_subgoal(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    head = SubgoalHead(ck['latent_dim'], ck['k_max'], ck['hidden'])
    head.load_state_dict(ck['state'])  # includes the gap buffer
    return head.to(device).eval().requires_grad_(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--latents', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frac', type=float, default=1.0)
    ap.add_argument('--steps', type=int, default=30_000)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--hidden', type=int, default=1024)
    ap.add_argument('--k-max', type=int, default=8, help='blocks; match the option model T_max')
    ap.add_argument('--goal-max', type=int, default=40, help='blocks; cover the eval goal offsets')
    ap.add_argument('--eval-every', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()

    gen = seed_all(args.seed)
    dev = pick_device(args.device)
    buf = LatentBuffer.load(args.latents, dev, 'train', args.frac, seed=args.seed)
    val = LatentBuffer.load(args.latents, dev, 'val', seed=args.seed)
    D = buf.latent_dim
    gap = buf.consecutive_gap(0.5)  # median latent move per block: the head's straight-line step
    head = SubgoalHead(D, args.k_max, args.hidden, gap=gap).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    out = Path(args.out if args.out.endswith('.pt') else f'{args.out}.pt')
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_name(f'{out.stem}.state.pt')
    parts = {'head': head, 'opt': opt, 'sched': sched}
    start = 1
    if state_path.exists():  # rerun after a timed-out job: continue from the last eval
        st = torch.load(state_path, map_location=dev, weights_only=True)
        for k, m in parts.items():
            m.load_state_dict(st[k])
        gen.set_state(st['gen'])
        start = st['step'] + 1
        if start > args.steps:
            print(f'[subgoal] {out} already trained ({st["step"]} steps)')
            return
        print(f'[subgoal] resuming at step {start}')
    log = CSVLog(results_dir(args.task) / f'subgoal_{run_tag(frac=args.frac, s=args.seed)}.csv')
    print(f'[subgoal] D={D} rows={len(buf)} k_max={args.k_max} goal_max={args.goal_max}')

    for step in range(start, args.steps + 1):
        head.train()
        z, g, k, target, _ = sample(buf, args.batch, args.k_max, args.goal_max, gen)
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
                row = {
                    'step': step, 'loss': loss.item(),
                    'err': (head(z, g, k) - target).norm(dim=-1).mean().item(),
                    'err_stay': (z - target).norm(dim=-1).mean().item(),
                    'err_line': (z + frac * gz - target).norm(dim=-1).mean().item(),
                }
            print(f'[subgoal {step}] {fmt(row)}')
            log.write(**row)
            ck = {'state': head.state_dict(), 'latent_dim': D, 'k_max': args.k_max,
                  'hidden': args.hidden, 'args': vars(args)}
            save_atomic(ck, out)  # latest, read by evaluate --subgoal
            save_atomic(ck, out.with_name(f'{out.stem}.step{step}.pt'))  # kept
            save_atomic({'step': step, 'gen': gen.get_state(),
                         **{k: m.state_dict() for k, m in parts.items()}}, state_path)


if __name__ == '__main__':
    main()
