"""Phase 1 grounding arms and Phase 1b rollout robustness: train a LeWM.

    uv run python -m leom.train_lowlevel --task pusht --arm idm --out runs/pusht/lowlevel_idm
    uv run python -m leom.train_lowlevel --task pusht --arm lewm --rollout-steps 5 \
        --context-noise 0.1 --init quentinll/lewm-pusht --out runs/pusht/lowlevel_lore

Arms differ only in which losses reach the encoder; the inverse-dynamics and
distance heads are trained in every arm, on detached latents when they do not
shape it (Phase 1 grounding table):
  lewm      prediction + SIGReg
  idm       + contrastive inverse dynamics
  dist      + d_psi (QRL)
  nosigreg  prediction + contrastive inverse dynamics
  centered  prediction + SIGReg on window-centred latents (TC-LeWM)
  all       everything above that survives
Phase 1b: --rollout-steps R > 1 adds the multi-step self-rollout loss (the
predictor conditions on its own outputs, stop-gradient targets, LoRe
exponential horizon weights) and --context-noise adds noise on context
latents. At most four tunable weights may reach the encoder (checked).

Writes <out>/config.json + weights.pt (loadable by `--lewm <out>` everywhere)
and <out>/heads.pt after every epoch, a kept copy weights_epNNN.pt every
--keep-every epochs, and train_state.pt (latest optimizer, schedule and step):
rerunning the same command resumes from it, or exits if training finished.
Defaults follow LeWM's recipe: 10 epochs (the paper's setting on every task,
"sufficient to reach the best performance"; le-wm's config/train/lewm.yaml says
100), batch 128, AdamW lr 5e-5, weight decay 1e-3, SIGReg 0.09, bf16, clip 1.0.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from leom.data import add_split_args, resolve_split, check_resume, split_identity, dataset_partition, train_action_stats
from leom.common import CSVLog, fmt, pick_device, save_atomic, seed_all
from leom.heads import InverseDynamicsHead, QuasimetricHead
from leom.losses import LossRegistry, QRLDual, centered, lore_weights, qrl_loss
from leom.lowlevel import build_lewm, embed, lewm_config, preprocess, resolve_checkpoint, save_lewm
from leom.tasks import TASKS

ARMS = {
    #           sigreg  idm    dist   centered
    'lewm': (True, False, False, False),
    'idm': (True, True, False, False),
    'dist': (True, False, True, False),
    'nosigreg': (False, True, False, False),
    'centered': (True, False, False, True),
    'all': (True, True, True, True),
}


def registry(arm, w_sigreg, w_idm, w_dist, w_roll, rollout_steps):
    sig, idm, dist, _ = ARMS[arm]
    return (
        LossRegistry()
        .add('pred', 1.0, True, tunable=False)
        .add('sigreg', w_sigreg if sig else 0.0, True)
        .add('idm', w_idm, idm)
        .add('dist', w_dist, dist)
        .add('rollout', w_roll if rollout_steps > 1 else 0.0, True)
        .check_cap()
    )


def lowlevel_losses(model, heads, sigreg, dual, batch, act_mean, act_std, arm, history,
                    rollout_steps, context_noise, img_size, device):
    _, shape_idm, shape_dist, use_centered = ARMS[arm]
    pix = torch.as_tensor(batch['pixels'], device=device)
    B, T = pix.shape[:2]
    emb = embed(model, preprocess(pix.flatten(0, 1), img_size, device)).view(B, T, -1)
    a = torch.as_tensor(batch['action'], device=device).float().view(B, T, -1, len(act_mean))
    act = torch.nan_to_num((a - act_mean) / act_std, 0.0).flatten(2)
    act_emb = model.action_encoder(act)
    h = history
    terms = {}
    pred = model.predict(emb[:, :h], act_emb[:, :h])
    terms['pred'] = (pred - emb[:, 1:h + 1]).pow(2).mean()
    if rollout_steps > 1:
        ctx = emb[:, :h]
        if context_noise:
            ctx = ctx + context_noise * torch.randn_like(ctx)
        seq = list(ctx.unbind(1))
        w = lore_weights(rollout_steps, device=device)
        roll = 0.0
        for k in range(rollout_steps):
            lo = len(seq) - h
            nxt = model.predict(torch.stack(seq[lo:], 1), act_emb[:, lo:lo + h])[:, -1]
            roll = roll + w[k] * (nxt - emb[:, h + k].detach()).pow(2).mean()
            seq.append(nxt)
        terms['rollout'] = roll
    s_in = centered(emb) if use_centered else emb
    terms['sigreg'] = sigreg(s_in.transpose(0, 1))
    z, z1, a0 = emb[:, :-1].flatten(0, 1), emb[:, 1:].flatten(0, 1), act[:, :-1].flatten(0, 1)
    zi, z1i = (z, z1) if shape_idm else (z.detach(), z1.detach())
    terms['idm'] = heads['idm'].loss(zi, z1i, a0)
    zd, z1d = (z, z1) if shape_dist else (z.detach(), z1.detach())
    perm = torch.randperm(len(zd), device=device)
    loss_d, loss_dual, st = qrl_loss(heads['dist'](zd, z1d), torch.ones(len(zd), device=device),
                                     heads['dist'](zd, zd[perm]), dual)
    terms['dist'] = loss_d
    return terms, loss_dual, {'eff_std': emb.std(0).mean().item(), **st}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--dataset')
    ap.add_argument('--arm', default='lewm', choices=sorted(ARMS))
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', help='start from a checkpoint (fine-tune) instead of scratch')
    ap.add_argument('--history', type=int, default=3)
    ap.add_argument('--rollout-steps', type=int, default=1)
    ap.add_argument('--context-noise', type=float, default=0.0)
    ap.add_argument('--w-sigreg', type=float, default=0.09)
    ap.add_argument('--w-idm', type=float, default=0.1)
    ap.add_argument('--w-dist', type=float, default=0.01)
    ap.add_argument('--w-rollout', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--keep-every', type=int, default=1, help='also keep weights_epNNN.pt every N epochs (0: never)')
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--head-lr', type=float, default=3e-4)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--img-size', type=int, default=224)
    ap.add_argument('--max-steps', type=int, default=0, help='stop early (smoke tests)')
    ap.add_argument('--seed', type=int, default=3072)
    ap.add_argument('--device', default='auto')
    add_split_args(ap, add_frac=True)
    args = ap.parse_args()
    split_kw = resolve_split(args, args.dataset or TASKS[args.task]['dataset'])

    import stable_worldmodel as swm
    from stable_worldmodel.wm.loss import SIGReg

    seed_all(args.seed)
    dev = pick_device(args.device)
    task = TASKS[args.task]
    fs = task['frameskip']
    T = args.history + max(1, args.rollout_steps)
    ds = swm.data.load_dataset(args.dataset or task['dataset'], frameskip=fs, num_steps=T,
                               keys_to_load=['pixels', 'action'], keys_to_cache=['action'])
    if split_kw['manifest']:
        m = split_kw['manifest']
        ids, mask = dataset_partition(ds, m)
        train_ids = set(m['train_ids'])
        act_mean, act_std = (x.to(dev) for x in train_action_stats(ds, mask))
        indices = [i for i, (ep, start) in enumerate(ds.clip_indices)
                   if ids[ep] in train_ids and start + ds.span <= ds.lengths[ep]]
        if len(indices) < args.batch:
            raise ValueError('insufficient training clips for a full batch')
        ds = torch.utils.data.Subset(ds, indices)
    else:
        if args.frac != 1. or args.split_seed:
            raise ValueError('scratch data selection requires --split-manifest')
        print('[lowlevel] legacy full-dataset training, no backbone holdout')
        col = np.asarray(ds.get_col_data('action'), dtype=np.float64)
        act_mean = torch.tensor(np.nanmean(col, 0), dtype=torch.float32, device=dev)
        act_std = torch.tensor(np.nanstd(col, 0), dtype=torch.float32, device=dev).clamp(min=1e-8)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                                         num_workers=args.workers, persistent_workers=args.workers > 0)

    cfg = lewm_config(fs * len(act_mean), history=args.history, img_size=args.img_size)
    cfg['leom_training'] = {
        'split_sha256': args.split_sha256,
        'backbone_exposure': ('unknown' if args.init else 'train_only') if args.split_sha256 else 'full_dataset',
        'normalization_provenance': 'manifest_train_rows' if args.split_sha256 else 'full_dataset',
    }
    model = build_lewm(cfg)
    if args.init:
        model.load_state_dict(torch.load(resolve_checkpoint(args.init), map_location='cpu', weights_only=True))
    model.to(dev).train()
    D, A = cfg['predictor']['output_dim'], fs * len(act_mean)
    heads = {'idm': InverseDynamicsHead(D, A).to(dev), 'dist': QuasimetricHead(D).to(dev)}
    reg = registry(args.arm, args.w_sigreg, args.w_idm, args.w_dist, args.w_rollout, args.rollout_steps)
    sigreg = SIGReg().to(dev)
    dual = QRLDual().to(dev)
    opt = torch.optim.AdamW([
        {'params': model.parameters(), 'lr': args.lr},
        {'params': [p for m in heads.values() for p in m.parameters()], 'lr': args.head_lr},
    ], weight_decay=1e-3)
    dual_opt = torch.optim.Adam(dual.parameters(), lr=1e-2)
    total = args.max_steps or args.epochs * len(loader)
    warm = max(1, total // 100)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'train_state.pt'
    parts = {'model': model, 'dual': dual, 'opt': opt, 'dual_opt': dual_opt, 'sched': sched, **heads}
    step, start = 0, 0
    if state_path.exists():  # rerun after a timed-out or preempted job: continue
        state = torch.load(state_path, map_location=dev, weights_only=True)
        check_resume(state, args)
        for k, m in parts.items():
            m.load_state_dict(state[k])
        step, start = state['step'], state['epoch']
        if step >= total:
            print(f'[lowlevel] {out} already trained ({step} steps)')
            return
        print(f'[lowlevel] resuming at epoch {start}, step {step}')
    log = CSVLog(out / 'train.csv')
    print(f'[lowlevel] arm={args.arm} T={T} steps={total} {reg.describe()}')
    autocast = torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda')

    for epoch in range(start, args.epochs):
        for batch in loader:
            with autocast:
                terms, loss_dual, st = lowlevel_losses(
                    model, heads, sigreg, dual, batch, act_mean, act_std, args.arm, args.history,
                    args.rollout_steps, args.context_noise, args.img_size, dev)
                # encoder-shaping terms carry their weights; detached heads
                # train in every arm at weight 1, outside the encoder budget
                loss = sum(
                    (s.weight if s.reaches_encoder else 1.0) * terms[k]
                    for k, s in reg.specs.items() if k in terms and (s.weight or not s.reaches_encoder)
                )
            opt.zero_grad(set_to_none=True)
            dual_opt.zero_grad(set_to_none=True)
            (loss + loss_dual).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            dual_opt.step()
            sched.step()
            step += 1
            if step % 100 == 0 or step == total:
                row = {'epoch': epoch, 'step': step, **{k: v.item() for k, v in terms.items()}, **st}
                print(f'[lowlevel {step}] {fmt(row)}')
                log.write(**row)
            if step >= total:
                break
        save_lewm(model, cfg, out)
        if args.keep_every and (epoch + 1) % args.keep_every == 0:
            save_lewm(model, cfg, out, f'weights_ep{epoch + 1:03d}.pt')
        save_atomic({k: m.state_dict() for k, m in heads.items()}, out / 'heads.pt')
        save_atomic({'split_identity': split_identity(args), 'step': step, 'epoch': epoch + 1, **{k: m.state_dict() for k, m in parts.items()}}, state_path)
        if step >= total:
            break


if __name__ == '__main__':
    main()
