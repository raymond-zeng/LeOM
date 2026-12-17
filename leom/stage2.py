"""Stage 2 fitting: option model, d_H, and optional subgoal adaptation on imagined hops.

Supervised learning on imagined labels; only d_H uses dynamic programming
(through the quasimetric's triangle inequality). No gradient reaches the
encoder or the low-level predictor: both are frozen, and these losses are
registered with reaches_encoder=False.
"""

import torch

from leom.distance import hop_model_bellman_step, hop_qrl_step, hop_smdp_td_step
from leom.heads import FlowMatchingSubgoalHead, FlowOptionModel, ResidualOptionWrapper
from leom.hops import Hops
from leom.losses import option_loss
from leom.metrics import auroc, reliability
from leom.train_subgoal import sample as sample_subgoal_batch


def label_mask(hops: Hops, u_max: float | None) -> torch.Tensor:
    """Drop labels whose rollouts the Phase 1b signal marks unreliable."""
    if u_max is None or u_max == float('inf'):
        return torch.ones(len(hops), dtype=torch.bool, device=hops.z0.device)
    return hops.unc < u_max


def _om_loss(om, z0, command, landing, tau, success, keep, w_tau=0.1, gen=None):
    if isinstance(om, FlowOptionModel):
        return om.loss(z0, command, landing, tau, success, keep, w_tau=w_tau, gen=gen)
    pred = om(z0, command)
    return option_loss(pred, landing, tau, success, keep, w_tau)


def option_step(om, opt, hops: Hops, idx, keep, w_tau=0.1,
                chain_steps: list[Hops] | None = None, chain_idx=None,
                w_chain: float = 0.0, gen=None, u_max: float = float('inf'),
                reg_l2: float = 0.0):
    """Single-hop + optional compositional multi-hop supervision for O(z, c).

    When `chain_steps` (aligned list of K constituent `Hops`) and `w_chain > 0`
    are given, rolls `om` forward on its own detached predicted landings
    `z_hat_k` and supervises hop `k` from `z_hat_k`, training `O` to stay
    accurate under multi-hop composition while respecting `u_max` reliability masks.
    """
    h = hops.index(idx)
    loss, terms = _om_loss(om, h.z0, h.command, h.landing, h.tau, h.success, keep[idx], w_tau, gen=gen)
    if reg_l2 > 0.0 and isinstance(om, ResidualOptionWrapper):
        l_reg = om.delta(h.z0, h.command).pow(2).mean()
        loss = loss + reg_l2 * l_reg
        terms['res'] = l_reg
    if chain_steps and chain_idx is not None and w_chain > 0.0 and len(chain_steps) >= 2:
        c0 = chain_steps[0].index(chain_idx)
        cum_keep = label_mask(c0, u_max)
        with torch.no_grad():
            z_hat = om(c0.z0, c0.command)['landing'].detach()
        chain_loss = z_hat.new_zeros(())
        n_terms = 0
        for k in range(1, len(chain_steps)):
            ck = chain_steps[k].index(chain_idx)
            cum_keep = cum_keep & label_mask(ck, u_max)
            lk, _ = _om_loss(om, z_hat, ck.command, ck.landing, ck.tau, ck.success, cum_keep, w_tau, gen=gen)
            chain_loss = chain_loss + lk
            n_terms += 1
            if k + 1 < len(chain_steps):
                with torch.no_grad():
                    z_hat = om(z_hat, ck.command)['landing'].detach()
        chain_loss = chain_loss / max(1, n_terms)
        loss = loss + w_chain * chain_loss
        terms['chain'] = chain_loss
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(om.parameters(), 1.0)
    opt.step()
    return {f'om_{k}': v.item() for k, v in terms.items()}


def dH_step(head, dual, opt, dual_opt, hops: Hops, idx, buffer, T_max,
            fail_penalty=5.0, gen=None, chained: Hops | None = None,
            chained_idx=None, keep: torch.Tensor | None = None, **qrl_kw):
    # T_max and fail_penalty are unused since d_H prices a hop at its own tau;
    # kept so callers need not change.
    if keep is not None:
        valid = idx[keep[idx]]
        if len(valid) > 0:
            idx = valid
    c_sub = None
    if chained is not None and chained_idx is not None:
        c_sub = chained.index(chained_idx)
    loss, loss_dual, stats = hop_qrl_step(head, dual, hops.index(idx), buffer, gen,
                                          chained=c_sub, **qrl_kw)
    opt.zero_grad(set_to_none=True)
    dual_opt.zero_grad(set_to_none=True)
    (loss + loss_dual).backward()
    opt.step()
    dual_opt.step()
    return {f'dH_{k}': v for k, v in stats.items()}


def dH_smdp_step(head, target_head, opt, hops: Hops, idx, buffer, eps: float,
                 gen=None, chained: Hops | None = None, chained_idx=None,
                 keep: torch.Tensor | None = None, expectile: float = 0.8,
                 gamma: float = 0.99, tau_ema: float = 0.005,
                 p_land: float = 0.20, p_cmd: float = 0.15, p_future: float = 0.25):
    """SMDP expectile-TD update for directed controller-time d_H with target EMA."""
    if keep is not None:
        valid = idx[keep[idx]]
        if len(valid) > 0:
            idx = valid
    c_sub = None
    if chained is not None and chained_idx is not None:
        c_sub = chained.index(chained_idx)
    loss, stats = hop_smdp_td_step(
        head, target_head, hops.index(idx), buffer, eps, gen,
        chained=c_sub, expectile=expectile, gamma=gamma,
        p_land=p_land, p_cmd=p_cmd, p_future=p_future,
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        for p, q in zip(head.parameters(), target_head.parameters()):
            q.lerp_(p, tau_ema)
    return {f'dH_{k}': v for k, v in stats.items()}


def dH_model_bellman_step(head, target_head, om, opt, hops: Hops, idx, buffer, eps: float,
                          proposer=None, gen=None, keep: torch.Tensor | None = None,
                          tau_ema: float = 0.005, **bellman_kw):
    """Model-based SMDP Bellman optimality update for d_H through frozen O(z, c)."""
    if keep is not None:
        valid = idx[keep[idx]]
        if len(valid) > 0:
            idx = valid
    loss, stats = hop_model_bellman_step(
        head, target_head, om, hops.index(idx), buffer, eps,
        proposer=proposer, gen=gen, **bellman_kw,
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        for p, q in zip(head.parameters(), target_head.parameters()):
            q.lerp_(p, tau_ema)
    return {f'dH_{k}': v for k, v in stats.items()}


class ImaginedTrajPool:
    """Ring buffer of imagined trajectories (N, T+1, D) executed by the current
    controller inside the frozen world model, for hindsight subgoal adaptation."""

    def __init__(self, capacity: int = 4096):
        self.capacity = capacity
        self.z: torch.Tensor | None = None
        self.unc: torch.Tensor | None = None

    def __len__(self):
        return 0 if self.z is None else len(self.z)

    def add(self, traj_z: torch.Tensor, traj_unc: torch.Tensor | None = None):
        if self.z is None:
            self.z = traj_z[-self.capacity:].detach()
            self.unc = None if traj_unc is None else traj_unc[-self.capacity:].detach()
        else:
            self.z = torch.cat([self.z, traj_z.detach()])[-self.capacity:]
            if traj_unc is not None and self.unc is not None:
                self.unc = torch.cat([self.unc, traj_unc.detach()])[-self.capacity:]

    @torch.no_grad()
    def sample_hindsight(self, B: int, k_max: int, goal_max: int = 30,
                         u_max: float = float('inf'), gap: float = 0.0, gen=None):
        """Sample controller-feasible hindsight triples (z, g, k, target, weight)
        from stored imagined rollouts."""
        assert self.z is not None and len(self.z) > 0
        dev = self.z.device
        N, L, _ = self.z.shape  # L = T + 1
        T = L - 1
        g_dev = gen.device if gen is not None else dev
        ep = torch.randint(N, (B,), generator=gen, device=g_dev).to(dev)
        i = torch.randint(0, T, (B,), generator=gen, device=g_dev).to(dev)
        max_span = torch.clamp(T - i, max=goal_max)
        u = torch.rand(B, generator=gen, device=g_dev).to(dev)
        span = 1 + (u * max_span.float()).long().clamp(max=max_span - 1)
        j = (i + span).clamp(max=T)
        k = torch.randint(1, k_max + 1, (B,), generator=gen, device=g_dev).to(dev)
        t = torch.minimum(i + k, j)

        z = self.z[ep, i]
        g = self.z[ep, j]
        target = self.z[ep, t]
        w = torch.ones(B, device=dev)
        if gap > 0.0:
            moved = (target - z).norm(dim=-1) >= 0.25 * gap
            w = w * moved.float()
        if self.unc is not None and u_max < float('inf'):
            # cumulative step uncertainty along [i, j)
            cs = torch.cat([torch.zeros(N, 1, device=dev), self.unc.cumsum(1)], 1)
            seg_u = cs[ep, j] - cs[ep, i]
            budget = u_max * (span.float() / max(1.0, float(k_max))).clamp(min=1.0)
            w = w * (seg_u <= budget).float()
        return z, g, k, target, w


def subgoal_adapt_step(proposer, opt, om, cost_fn, hops: Hops, keep: torch.Tensor,
                       buf, batch: int = 512, goal_max: int = 40,
                       traj_pool: ImaginedTrajPool | None = None,
                       u_max: float = float('inf'),
                       off_frac: float = 0.4, traj_frac: float = 0.3,
                       expert_frac: float = 0.0, planner=None,
                       p_gamma: float = 2.0, awr_beta: float = 2.0,
                       awr_w_tau: float = 0.5, awr_max: float = 10.0, gen=None):
    """Adapt the subgoal proposer in imagination to the current controller pi.

    Mixes up to four controller-aligned sources:
      1. Offline dataset triples weighted by p_om(z, target)^p_gamma (prunes
         demonstrator subgoals the current controller cannot execute).
      2. Hindsight triples from ImaginedTrajPool (guaranteed feasible under pi).
      3. Successful reliable imagined hops weighted by controller-time progress advantage.
      4. Option-planned expert iteration targets (when `planner` and `expert_frac > 0`):
         distills the multi-hop option planner's best first subgoal c*(z, g).
    """
    dev = buf.device
    k_max = proposer.k_max
    gap = float(proposer.gap.item()) if hasattr(proposer, 'gap') else 0.0
    zs, gs, ks, tgts, ws = [], [], [], [], []
    stats = {}

    has_traj = traj_pool is not None and len(traj_pool) > 0
    has_exp = planner is not None and expert_frac > 0.0
    n_off = int(round(batch * off_frac))
    n_traj = int(round(batch * traj_frac)) if has_traj else 0
    n_exp = int(round(batch * expert_frac)) if has_exp else 0
    n_hop = max(0, batch - n_off - n_traj - n_exp)

    # 1. Option-filtered offline anchor
    if n_off > 0:
        zo, go, ko, to, _ = sample_subgoal_batch(buf, n_off, k_max, goal_max, gen)
        with torch.no_grad():
            p_ok = torch.sigmoid(om(zo, to)['p_logit'])
            wo = p_ok.pow(p_gamma)
        zs.append(zo); gs.append(go); ks.append(ko); tgts.append(to); ws.append(wo)
        stats['sg_off_p'] = p_ok.mean().item()

    # 2. Hindsight imagined trajectories
    if n_traj > 0:
        zt, gt, kt, tt, wt = traj_pool.sample_hindsight(n_traj, k_max, goal_max, u_max, gap, gen)
        if wt.sum() > 0:
            zs.append(zt); gs.append(gt); ks.append(kt); tgts.append(tt); ws.append(wt)
            stats['sg_traj_keep'] = (wt > 0).float().mean().item()

    # 3. Advantage-weighted successful imagined hops (distills progress landings)
    if n_hop > 0:
        ok_idx = torch.nonzero(keep & hops.success).squeeze(-1)
        if len(ok_idx) > 0:
            g_dev = gen.device if gen is not None else dev
            pick = ok_idx[torch.randint(len(ok_idx), (n_hop,), generator=gen, device=g_dev).to(dev)]
            zh = hops.z0[pick]
            lh = hops.landing[pick]
            tauh = hops.tau[pick]
            # sample goals from buffer (mix random and near-landing progress queries)
            gh = buf.z[buf.random_rows(n_hop, gen)]
            with torch.no_grad():
                adv = cost_fn(zh, gh) - cost_fn(lh, gh) - awr_w_tau * tauh
                # keep only positive-progress hops, clipped exponential weights
                wh = torch.where(
                    adv > 0.0,
                    torch.exp((adv / max(awr_beta, 1e-4)).clamp(max=10.0)).clamp(max=awr_max),
                    torch.zeros_like(adv),
                )
            if wh.sum() > 0:
                kh = tauh.round().long().clamp(1, k_max)
                zs.append(zh); gs.append(gh); ks.append(kh); tgts.append(lh); ws.append(wh)
                stats['sg_hop_pos'] = (adv > 0).float().mean().item()

    # 4. Option-planner expert iteration distillation (multihop c*(z, g))
    if n_exp > 0:
        if has_traj:
            ze, ge, _, _, _ = traj_pool.sample_hindsight(n_exp, k_max, goal_max, u_max, gap, gen)
        else:
            ze, ge, _, _, _ = sample_subgoal_batch(buf, n_exp, k_max, goal_max, gen)
        was_train = proposer.training
        proposer.eval()
        with torch.no_grad():
            cmds_e, pred_e = planner.plan(ze, ge)
            ce = cmds_e[:, 0]
            pe = pred_e['p'][:, 0]
            te = pred_e['tau'][:, 0]
            le = pred_e['landing'][:, 0]
            adv_e = cost_fn(ze, ge) - cost_fn(le, ge) - awr_w_tau * te
            ok_e = (pe >= 0.5) & (adv_e > 0.0)
            we = torch.where(
                ok_e,
                torch.exp((adv_e / max(awr_beta, 1e-4)).clamp(max=10.0)).clamp(max=awr_max),
                torch.zeros_like(adv_e),
            )
        if was_train:
            proposer.train()
        if we.sum() > 0:
            ke = te.round().long().clamp(1, k_max)
            zs.append(ze); gs.append(ge); ks.append(ke); tgts.append(ce); ws.append(we)
            stats['sg_exp_keep'] = ok_e.float().mean().item()

    if not zs:
        return stats
    z = torch.cat(zs)
    g = torch.cat(gs)
    k = torch.cat(ks)
    target = torch.cat(tgts)
    w = torch.cat(ws)
    if w.sum() <= 1e-8:
        return stats

    proposer.train()
    if isinstance(proposer, FlowMatchingSubgoalHead):
        loss = proposer.loss(z, g, k, target, weights=w, gen=gen)
    else:
        pred = proposer(z, g, k)
        per = (pred - target).pow(2).mean(dim=-1)
        loss = (w * per).sum() / w.sum().clamp(min=1e-8)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(proposer.parameters(), 1.0)
    opt.step()
    stats['sg_loss'] = loss.item()
    return stats


@torch.no_grad()
def evaluate_option_model(om, hops: Hops, batch=4096):
    """Calibration against labels it was not trained on: ECE of predicted
    success, |tau error| on successes, landing error, accuracy, and
    failure discrimination."""
    ps, taus, lands, uncs = [], [], [], []
    for i in range(0, len(hops), batch):
        h = hops.index(slice(i, i + batch))
        out = om(h.z0, h.command)
        ps.append(torch.sigmoid(out['p_logit']))
        taus.append(out['tau'])
        lands.append(out['landing'])
        if 'unc' in out:
            uncs.append(out['unc'])
    p, tau, land = torch.cat(ps), torch.cat(taus), torch.cat(lands)
    y = hops.success
    ece, _ = reliability(p, y)
    ok = y.bool()
    row = {
        'ece': ece,
        'acc': ((p > 0.5) == ok).float().mean().item(),
        'success_rate': ok.float().mean().item(),
        'tau_mae': (tau - hops.tau)[ok].abs().mean().item() if ok.any() else float('nan'),
        'land_err': (land - hops.landing).norm(dim=-1).mean().item(),
        'land_err_rel': ((land - hops.landing).norm(dim=-1).mean()
                         / (hops.landing - hops.z0).norm(dim=-1).mean().clamp(min=1e-8)).item(),
        'p_ok': p[ok].mean().item() if ok.any() else float('nan'),
        'p_fail': p[~ok].mean().item() if (~ok).any() else float('nan'),
        'fail_auroc': auroc(1.0 - p, ~ok),
    }
    if uncs:
        unc = torch.cat(uncs)
        row['unc_ok'] = unc[ok].mean().item() if ok.any() else float('nan')
        row['unc_fail'] = unc[~ok].mean().item() if (~ok).any() else float('nan')
        row['unc_auroc'] = auroc(unc, ~ok)
    return row


def calibrate_option_ensemble(om, hops: Hops, batch: int = 4096) -> dict[str, float]:
    """Fit OptionEnsemble's post-hoc calibration parameters on held-out hops."""
    if not hasattr(om, 'fit_calibration'):
        return {}
    return om.fit_calibration(hops.z0, hops.command, hops.success, batch=batch)


def finetune_on_real_hops(om, opt, real: Hops, imagined: Hops | None = None,
                          steps=200, batch=256, w_tau=0.1, real_frac=0.5,
                          reg_l2: float = 0.0, gen=None):
    """Phase 3 component 5: executed hops correct the option model (or residual
    adapter) and anchor stage-2 labels; mixing imagined hops preserves coverage."""
    keep_r = torch.ones(len(real), dtype=torch.bool, device=real.z0.device)
    stats = {}
    targets = list(om.models) if (hasattr(om, 'models') and not isinstance(om, ResidualOptionWrapper)) else [om]
    for _ in range(steps):
        nr = batch if imagined is None else int(batch * real_frac)
        idx = torch.randint(len(real), (nr,), generator=gen).to(real.z0.device)
        h, keep = real.index(idx), keep_r[idx]
        if imagined is not None and batch - nr > 0:
            j = torch.randint(len(imagined), (batch - nr,), generator=gen).to(real.z0.device)
            h = h.cat(imagined.index(j))
            keep = torch.cat([keep, torch.ones(batch - nr, dtype=torch.bool, device=keep.device)])
        full = torch.arange(len(h), device=keep.device)
        for m in targets:
            stats = option_step(m, opt, h, full, keep, w_tau, reg_l2=reg_l2)
    return stats
