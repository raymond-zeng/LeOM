"""Odometry head psi(z) for the homing finisher (evaluate --odom).

    uv run python -m leom.train_odom --task pusht --latents latents/pusht.pt --out runs/pusht/odom_s0.pt

psi is trained so that psi(z_later) - psi(z) equals the summed raw env actions
between two frames of the same episode, up to `--k-max` blocks apart. It sees
latents and actions only. Each eval reports, on held-out episodes, the error of
that fit in raw action units (`err`, against `err_zero` for predicting no
movement) and, where the cache has a `state` column whose first dims are the
agent position, how well a linear map of psi's displacement matches the true
agent displacement (`agent_px`: median error, `agent_r2`). The state is read
for that report alone. At each eval it writes <out>.pt (latest) and
<out>.state.pt (optimizer, schedule, RNG): rerunning resumes, or exits if done.
"""

import argparse
from pathlib import Path

import torch

from leom.data import add_split_args, resolve_split, check_resume, split_identity
from leom.common import CSVLog, fmt, pick_device, results_dir, run_tag, save_atomic, seed_all
from leom.data import LatentBuffer
from leom.heads import OdometryHead
from leom.tasks import TASKS


def raw_cumsum(buf):
    """cs[i] = sum of the raw env actions of rows < i, so the displacement
    commanded between rows r0 <= r1 of one episode is cs[r1] - cs[r0]."""
    raw = (buf.action * buf.action_std + buf.action_mean).double()
    return torch.cat([raw.new_zeros(1, raw.size(1)), raw.cumsum(0)])


def action_step_max(buf, q: float = 0.99) -> float:
    """What the data's own actions reach in one env step: a quantile of the
    raw action norm. Caps the finisher's steps and pi's direct targets."""
    raw = buf.action * buf.action_std + buf.action_mean
    if len(raw) >= 2 ** 24:
        raw = raw[torch.randint(len(raw), (2 ** 20,), device=raw.device)]
    return raw.norm(dim=-1).quantile(q).item()


def direct_blocks(buf, cs, rows, later, step_max):
    """The straight move from frame `rows` to frame `later` as one normalised
    action block: the raw actions summed between the two frames, spread evenly
    over the block's env steps, each step capped at `step_max`. The same frame
    twice gives a hold. Like psi, it only means something where actions are
    displacement commands."""
    step = (cs[later] - cs[rows]).float() / buf.frameskip
    step = step * (step_max / step.norm(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(max=1.0)
    a = (step - buf.action_mean) / buf.action_std
    return a[:, None].expand(-1, buf.frameskip, -1).flatten(1)


def sample(buf, cs, B, k_max, gen=None):
    """Latent pairs 1..k_max blocks apart in one episode and the summed raw
    actions between them."""
    k = torch.randint(1, k_max + 1, (B,), generator=gen).to(buf.device)
    rows = buf.sample_rows(B, 2, 1, gen)
    later = buf.future(rows, k)
    return buf.z[rows], buf.z[later], (cs[later] - cs[rows]).float(), rows, later


def load_odom(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    head = OdometryHead(ck['latent_dim'], ck['action_dim'], ck['hidden'], ck['depth'])
    head.load_state_dict(ck['state'])
    return head.to(device).eval().requires_grad_(False), ck


@torch.no_grad()
def evaluate(head, val, cs, k_max, gen, n=16384):
    z0, z1, disp, rows, later = sample(val, cs, n, k_max, gen)
    pred = head(z1) - head(z0)
    row = {'err': (pred - disp).norm(dim=-1).median().item(),
           'err_zero': disp.norm(dim=-1).median().item()}
    state = val.extras.get('state')
    if state is not None and state.size(1) >= pred.size(1):
        moved = state[later, :pred.size(1)] - state[rows, :pred.size(1)]  # true agent displacement
        X = torch.cat([pred, torch.ones_like(pred[:, :1])], 1)
        W = torch.linalg.lstsq(X, moved).solution
        res = X @ W - moved
        row['agent_px'] = res.norm(dim=-1).median().item()
        row['agent_px_q90'] = res.norm(dim=-1).quantile(0.9).item()
        row['agent_r2'] = 1 - (res.pow(2).sum() / (moved - moved.mean(0)).pow(2).sum()).item()
        row['px_per_unit'] = W[:pred.size(1)].diagonal().mean().item()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--latents', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frac', type=float, default=None)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--k-max', type=int, default=8, help='largest gap between the two frames, blocks')
    ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--depth', type=int, default=3)
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    add_split_args(ap)
    args = ap.parse_args()
    split_kw = resolve_split(args)

    gen = seed_all(args.seed)
    dev = pick_device(args.device)
    buf = LatentBuffer.load(args.latents, dev, 'train', **split_kw)
    val = LatentBuffer.load(args.latents, dev, 'val', **split_kw)
    cs, cs_val = raw_cumsum(buf), raw_cumsum(val)
    head = OdometryHead(buf.latent_dim, buf.action.size(1), args.hidden, args.depth).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    out = Path(args.out if args.out.endswith('.pt') else f'{args.out}.pt')
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_name(f'{out.stem}.state.pt')
    parts = {'head': head, 'opt': opt, 'sched': sched}
    start = 1
    if state_path.exists():
        st = torch.load(state_path, map_location=dev, weights_only=True)
        check_resume(st, args)
        for k, m in parts.items():
            m.load_state_dict(st[k])
        gen.set_state(st['gen'])
        start = st['step'] + 1
        if start > args.steps:
            print(f'[odom] {out} already trained ({st["step"]} steps)')
            return
        print(f'[odom] resuming at step {start}')
    # the per-step cap of the finisher: what the data's own actions reach
    step_max = action_step_max(buf)
    log = CSVLog(results_dir(args.task) / f'odom_{run_tag(frac=args.frac, s=args.seed)}.csv')
    print(f'[odom] D={buf.latent_dim} a={buf.action.size(1)} rows={len(buf)} k_max={args.k_max} step_max={step_max:.3f}')

    for step in range(start, args.steps + 1):
        head.train()
        z0, z1, disp, _, _ = sample(buf, cs, args.batch, args.k_max, gen)
        loss = head.loss(z0, z1, disp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            head.eval()
            row = {'step': step, 'loss': loss.item(), **evaluate(head, val, cs_val, args.k_max, gen)}
            print(f'[odom {step}] {fmt(row)}')
            log.write(**row)
            save_atomic({
                'state': head.state_dict(), 'latent_dim': head.latent_dim, 'action_dim': head.action_dim,
                'hidden': head.hidden, 'depth': head.depth, 'frameskip': buf.frameskip,
                'step_max': step_max, 'k_max': args.k_max, 'metrics': row, 'args': vars(args),
            }, out)
            save_atomic({'split_identity': split_identity(args), 'step': step, 'gen': gen.get_state(),
                         **{k: m.state_dict() for k, m in parts.items()}}, state_path)


if __name__ == '__main__':
    main()
