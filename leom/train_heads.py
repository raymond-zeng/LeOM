"""Phase 1 heads on a frozen low level (+ the Phase 1b uncertainty heads).

    uv run python -m leom.train_heads --task pusht --latents latents/pusht.pt \
        --out runs/pusht/heads [--frac 0.1] [--steps 50000]

Trains, on cached latents (none of these reach the encoder):
  controller  GoalActionHead pi(a | z, z_g) on hindsight goals 1..K blocks ahead
              (--near-goal direct: inside the arrival radius the target is the
              straight move to the goal instead of the demonstrator's block;
              checked: only where the frozen model says that lands closer)
  qrl         d_psi, directed quasimetric toward data-time shortest paths (rung 4)
  hilbert     Hilbert representation (rung 3)
  idm         contrastive inverse dynamics (probe; encoder-shaping version is
              an arm of train_lowlevel.py)
  ensemble    shared-trunk dynamics heads, the disagreement signal
Measures (every --eval-every): pi's imagined reach rate by hop length (sets
the option model's hop length), per-anchor Spearman of each distance against
data-time offsets, IDM accuracy, and whether ensemble disagreement tracks the
true rollout error at each horizon.

At each eval it writes <out>.pt (latest), a kept <out>.step<N>.pt, and
<out>.state.pt (latest optimizer state, Hilbert target, RNG): rerunning the
same command resumes from it, or exits if training finished.

--base <heads.pt> retrains only the heads named in --heads: they start from
that checkpoint's weights, and its other heads are copied into --out unchanged.
"""

import argparse
from pathlib import Path

import torch

from leom.data import add_split_args, resolve_split, check_resume, split_identity
from leom.common import CSVLog, fmt, pick_device, results_dir, run_tag, save_atomic, seed_all
from leom.controller import HeadController
from leom.data import EPS_SCALE, LatentBuffer
from leom.distance import HilbertTrainer, data_qrl_step
from leom.heads import (DynamicsEnsemble, FlowActionHead, GoalActionHead, HilbertHead,
                        InverseDynamicsHead, QuasimetricHead)
from leom.hops import imagine
from leom.losses import LossRegistry, QRLDual
from leom.lowlevel import Window, load_lewm
from leom.metrics import anchor_candidates, per_anchor_spearman, spearman
from leom.tasks import TASKS
from leom.train_odom import action_step_max, direct_blocks, raw_cumsum

ALL_HEADS = ('controller', 'qrl', 'hilbert', 'idm', 'ensemble')


@torch.no_grad()
def near_goal_targets(buf, cs, rows, later, a, eps, step_max, lowlevel=None):
    """pi's targets under --near-goal direct / checked: for goals inside the
    arrival radius, the straight move to the goal (`direct_blocks`) replaces the
    demonstrator's block `a`. With `lowlevel` (checked) it replaces it only
    where the frozen model predicts the straight move lands closer to the goal
    than the demonstrator's block does, so a push the goal still needs is kept.
    Returns the targets and the rows inside the radius / relabelled."""
    z, g = buf.z[rows], buf.z[later]
    near = (g - z).norm(dim=-1) < eps
    straight = direct_blocks(buf, cs, rows, later, step_max)
    relabel = near
    if lowlevel is not None and near.any():
        i = near.nonzero().squeeze(-1)
        w = Window.single(z[i], a.size(1))
        closer = (lowlevel.next(w, straight[i]) - g[i]).norm(dim=-1) < (lowlevel.next(w, a[i]) - g[i]).norm(dim=-1)
        relabel = near.clone()
        relabel[i] = closer
    return torch.where(relabel[:, None], straight, a), near, relabel


def build_heads(D, A, names, cfg):
    h = {}
    if 'controller' in names:
        ctrl_kind = cfg.get('ctrl_kind', 'mlp')
        if ctrl_kind == 'flow':
            h['controller'] = FlowActionHead(
                D, A, hidden=cfg['ctrl_hidden'],
                depth=cfg.get('ctrl_depth', 3),
                n_steps=cfg.get('ctrl_flow_steps', 8),
                temp=cfg.get('ctrl_flow_temp', 1.0),
            )
        else:
            h['controller'] = GoalActionHead(D, A, hidden=cfg['ctrl_hidden'],
                                             depth=cfg.get('ctrl_depth', 3))
    if 'qrl' in names:
        h['qrl'] = QuasimetricHead(D, kind=cfg['qmet'])
    if 'hilbert' in names:
        h['hilbert'] = HilbertHead(D)
    if 'idm' in names:
        h['idm'] = InverseDynamicsHead(D, A)
    if 'ensemble' in names:
        h['ensemble'] = DynamicsEnsemble(D, A)
    return h


def load_heads(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    heads = build_heads(ck['latent_dim'], ck['block_dim'], ck['names'], ck['cfg'])
    for k, m in heads.items():
        m.load_state_dict(ck['state'][k])
        m.to(device).eval().requires_grad_(False)
    return heads, ck


@torch.no_grad()
def controller_reach(lowlevel, pi, buf, ks=(1, 2, 4, 8, 16), n=512, eps=None,
                     margin=2, gen=None):
    """Imagined success of pi by hop length: command = the latent k blocks
    later in the same episode, budget k + margin predictor steps."""
    out = {}
    for k in ks:
        if not len(buf.valid_rows(buf.history + k, buf.history - 1)):
            continue  # episodes too short for this hop length
        rows = buf.sample_rows(n, buf.history + k, buf.history - 1, gen)
        w, start = buf.window(rows)
        c = buf.z[start + k * buf.frameskip]
        _, _, ok, _ = imagine(lowlevel, pi, w, c, k + margin, eps)
        out[f'reach_{k}'] = ok.float().mean().item()
    return out


@torch.no_grad()
def uncertainty_tracks_error(lowlevel, ens, buf, horizons=(1, 2, 4, 8), n=512, gen=None):
    """Spearman(summed disagreement, true latent error) of open-loop rollouts
    of recorded blocks, at each horizon separately (it may decay)."""
    h = buf.history
    horizons = [H for H in horizons if len(buf.valid_rows(h + H, h + H))]
    if not horizons:
        return {}
    H = max(horizons)
    rows = buf.sample_rows(n, h + H, h + H, gen)
    z, a, _ = buf.seq(rows, h + H)
    w = Window(z[:, :h], a[:, :h - 1])
    u = torch.zeros(n, device=z.device)
    out = {}
    for t in range(H):
        blk = a[:, h - 1 + t]
        u += ens.disagreement(w.last, blk)
        w = lowlevel.step(w, blk)
        if t + 1 in horizons:
            err = (w.last - z[:, h + t]).norm(dim=-1)
            out[f'unc_rho_{t + 1}'] = spearman(u, err)
            out[f'rollout_lat_err_{t + 1}'] = err.mean().item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--latents', required=True)
    ap.add_argument('--lewm', help='defaults to the task checkpoint')
    ap.add_argument('--out', required=True)
    ap.add_argument('--heads', default=','.join(ALL_HEADS))
    ap.add_argument('--frac', type=float, default=None, help='data fraction (episodes)')
    ap.add_argument('--steps', type=int, default=50_000)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--goal-k', type=int, default=16, help='max hindsight offset (blocks) for pi')
    ap.add_argument('--near-goal', default='data', choices=('data', 'direct', 'checked'),
                    help="pi's target for goals inside the arrival radius: the demonstrator's block (data), or the "
                         'straight move to the goal, the raw actions summed from frame to goal spread over one block '
                         '(direct: goals from 0 blocks ahead, so pi also learns to hold; assumes displacement actions), '
                         'or the straight move only where the frozen model predicts it lands closer to the goal than '
                         "the demonstrator's block (checked)")
    ap.add_argument('--base', help='heads checkpoint: heads in --heads start from its weights, its others are copied to --out')
    ap.add_argument('--qmet', default='iqe', choices=('iqe', 'mrn'))
    ap.add_argument('--ctrl-kind', default='mlp', choices=('mlp', 'flow'),
                    help='mlp: deterministic GoalActionHead; flow: multimodal FlowActionHead (OT-CFM)')
    ap.add_argument('--ctrl-hidden', type=int, default=1024)
    ap.add_argument('--ctrl-depth', type=int, default=3)
    ap.add_argument('--ctrl-flow-steps', type=int, default=8, help='Euler steps for --ctrl-kind flow')
    ap.add_argument('--ctrl-flow-temp', type=float, default=1.0, help='sampling temp for --ctrl-kind flow')
    ap.add_argument('--near-k-prob', type=float, default=0.0,
                    help='probability of oversampling short horizons k in {1, 2} (universal near-goal sharpness, '
                         'no displacement-action assumption)')
    ap.add_argument('--qrl-margin', type=float, default=200.0)
    ap.add_argument('--eps-q', type=float, default=EPS_SCALE,
                    help='eps = this x median consecutive-block latent gap')
    ap.add_argument('--eval-every', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    add_split_args(ap)
    args = ap.parse_args()
    split_kw = resolve_split(args)

    gen = seed_all(args.seed)
    dev = pick_device(args.device)
    task = TASKS[args.task]
    buf = LatentBuffer.load(args.latents, dev, 'train', **split_kw)
    val = LatentBuffer.load(args.latents, dev, 'val', **split_kw)
    ll = load_lewm(args.lewm or task['lewm'], task['frameskip'], dev)
    D, A = buf.latent_dim, buf.block_dim
    names = args.heads.split(',')
    cfg = {
        'ctrl_kind': args.ctrl_kind,
        'ctrl_hidden': args.ctrl_hidden,
        'ctrl_depth': args.ctrl_depth,
        'ctrl_flow_steps': args.ctrl_flow_steps,
        'ctrl_flow_temp': args.ctrl_flow_temp,
        'qmet': args.qmet,
    }
    base = torch.load(args.base, map_location='cpu', weights_only=False) if args.base else None
    if base is not None:
        base_cfg = dict(base['cfg'])
        # allow upgrading controller kind/shape when retraining only 'controller' on top of --base
        if 'controller' in names:
            for ck_k in ('ctrl_kind', 'ctrl_hidden', 'ctrl_depth', 'ctrl_flow_steps', 'ctrl_flow_temp'):
                base_cfg[ck_k] = cfg[ck_k]
        cfg = base_cfg
    heads = build_heads(D, A, names, cfg)
    if base is not None:
        for k in names:
            if k in base['state']:
                if k == 'controller' and base['cfg'].get('ctrl_kind', 'mlp') != cfg.get('ctrl_kind', 'mlp'):
                    continue  # fresh weights when switching controller architecture
                heads[k].load_state_dict(base['state'][k])
    heads = {k: m.to(dev) for k, m in heads.items()}
    reg = LossRegistry()
    for k in heads:
        reg.add(k, 1.0, reaches_encoder=False)
    reg.check_cap()
    params = [p for m in heads.values() for p in m.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    dual = QRLDual().to(dev)
    dual_opt = torch.optim.Adam(dual.parameters(), lr=1e-2)
    hil = HilbertTrainer(heads['hilbert']) if 'hilbert' in heads else None
    eps = buf.default_eps(args.eps_q)
    direct = args.near_goal != 'data' and 'controller' in heads
    if direct:
        cs, step_max = raw_cumsum(buf), action_step_max(buf)
    out = Path(args.out if args.out.endswith('.pt') else f'{args.out}.pt')
    out.parent.mkdir(parents=True, exist_ok=True)
    state_path = out.with_name(f'{out.stem}.state.pt')
    parts = {'opt': opt, 'sched': sched, 'dual': dual, 'dual_opt': dual_opt, **heads}
    if hil is not None:
        parts['hilbert_target'] = hil.target
    start = 1
    if state_path.exists():  # rerun after a timed-out job: continue from the last eval
        st = torch.load(state_path, map_location=dev, weights_only=True)
        check_resume(st, args)
        for k, m in parts.items():
            m.load_state_dict(st[k])
        gen.set_state(st['gen'])
        start = st['step'] + 1
        if start > args.steps:
            print(f'[heads] {out} already trained ({st["step"]} steps)')
            return
        print(f'[heads] resuming at step {start}')
    tag = run_tag(frac=args.frac, s=args.seed)
    log = CSVLog(results_dir(args.task) / f'heads_{tag}.csv')
    print(f'[heads] {names} D={D} A={A} rows={len(buf)} eps={eps:.4f} {reg.describe()}')

    fs = buf.frameskip
    for step in range(start, args.steps + 1):
        for m in heads.values():
            m.train()
        rows = buf.sample_rows(args.batch, 2, 1, gen)
        z, z1, a = buf.z[rows], buf.z[rows + fs], buf.blocks(rows)
        terms, stats = {}, {}
        if 'controller' in heads:
            k = torch.randint(0 if direct else 1, args.goal_k + 1, (args.batch,), generator=gen).to(dev)
            if args.near_k_prob > 0.0:
                short = torch.rand(args.batch, generator=gen).to(dev) < args.near_k_prob
                k_short = torch.randint(1, min(3, args.goal_k + 1), (args.batch,), generator=gen).to(dev)
                k = torch.where(short, k_short, k)
            later = buf.future(rows, k)
            g, target = buf.z[later], a
            if direct:
                target, near, relabel = near_goal_targets(
                    buf, cs, rows, later, a, eps, step_max, ll if args.near_goal == 'checked' else None)
                stats['near_frac'] = near.float().mean().item()
                stats['relabel_frac'] = relabel.float().mean().item()
            ctrl_head = heads['controller']
            if isinstance(ctrl_head, FlowActionHead):
                terms['controller'] = ctrl_head.loss(z, g, target, gen=gen)
            else:
                terms['controller'] = (ctrl_head(z, g) - target).pow(2).mean()
        if 'idm' in heads:
            terms['idm'] = heads['idm'].loss(z, z1, a)
        if 'ensemble' in heads:
            terms['ensemble'] = heads['ensemble'].loss(z, a, z1)
        if hil is not None:
            terms['hilbert'] = hil.loss(buf, args.batch, gen)
        loss_dual = None
        if 'qrl' in heads:
            terms['qrl'], loss_dual, qrl_stats = data_qrl_step(
                heads['qrl'], dual, buf, args.batch, gen, margin=args.qrl_margin)
            stats.update(qrl_stats)
        loss = reg.total(terms)
        opt.zero_grad(set_to_none=True)
        dual_opt.zero_grad(set_to_none=True)
        (loss + (loss_dual if loss_dual is not None else 0)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        dual_opt.step()
        sched.step()
        if hil is not None:
            hil.update_target()

        if step % args.eval_every == 0 or step == args.steps:
            for m in heads.values():
                m.eval()
            row = {'step': step, **{f'loss_{k}': v.item() for k, v in terms.items()}, **stats}
            with torch.no_grad():
                if 'controller' in heads:
                    row.update(controller_reach(ll, HeadController(heads['controller']), val, eps=eps, gen=gen))
                r, cand, offs = anchor_candidates(val, 128, 32, gen=gen)
                for k in ('qrl', 'hilbert'):
                    if k in heads:
                        d = heads[k](val.z[r].repeat_interleave(32, 0), val.z[cand].flatten(0, 1)).view(128, 32)
                        row[f'spearman_{k}'] = per_anchor_spearman(d, offs.float())
                if 'idm' in heads:
                    vr = val.sample_rows(512, 2, 1, gen)
                    lg = heads['idm'].logits(val.z[vr], val.z[vr + fs], val.blocks(vr))
                    row['idm_top1'] = (lg.argmax(1) == torch.arange(512, device=dev)).float().mean().item()
                if 'ensemble' in heads:
                    row.update(uncertainty_tracks_error(ll, heads['ensemble'], val, gen=gen))
            print(f'[heads {step}] {fmt(row)}')
            log.write(**row)
            state = {k: m.state_dict() for k, m in heads.items()}
            if base is not None:  # the base's other heads ride along unchanged
                state = {**base['state'], **state}
            ck = {
                'names': list(state), 'cfg': cfg, 'latent_dim': D, 'block_dim': A,
                'state': state, 'eps': eps, 'frameskip': fs, 'args': vars(args),
            }
            save_atomic(ck, out)  # latest, read by later stages
            save_atomic(ck, out.with_name(f'{out.stem}.step{step}.pt'))  # kept
            save_atomic({'split_identity': split_identity(args), 'step': step, 'gen': gen.get_state(),
                         **{k: m.state_dict() for k, m in parts.items()}}, state_path)


if __name__ == '__main__':
    main()
