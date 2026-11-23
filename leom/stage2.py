"""Stage 2 fitting: option model and d_H on imagined hops.

Supervised learning on imagined labels; only d_H uses dynamic programming
(through the quasimetric's triangle inequality). No gradient reaches the
encoder or the low-level predictor: both are frozen, and these losses are
registered with reaches_encoder=False.
"""

import torch

from leom.distance import hop_qrl_step
from leom.hops import Hops
from leom.losses import option_loss
from leom.metrics import reliability


def label_mask(hops: Hops, u_max: float | None) -> torch.Tensor:
    """Drop labels whose rollouts the Phase 1b signal marks unreliable."""
    if u_max is None or u_max == float('inf'):
        return torch.ones(len(hops), dtype=torch.bool, device=hops.z0.device)
    return hops.unc < u_max


def option_step(om, opt, hops: Hops, idx, keep, w_tau=0.1):
    h = hops.index(idx)
    pred = om(h.z0, h.command)
    loss, terms = option_loss(pred, h.landing, h.tau, h.success, keep[idx], w_tau)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return {f'om_{k}': v.item() for k, v in terms.items()}


def dH_step(head, dual, opt, dual_opt, hops: Hops, idx, buffer, T_max,
            fail_penalty=5.0, gen=None, chained: Hops | None = None,
            chained_idx=None, **qrl_kw):
    # T_max and fail_penalty are unused since d_H prices a hop at its own tau;
    # kept so callers need not change.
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


@torch.no_grad()
def evaluate_option_model(om, hops: Hops, batch=4096):
    """Calibration against labels it was not trained on: ECE of predicted
    success, |tau error| on successes, landing error, and accuracy."""
    ps, taus, lands = [], [], []
    for i in range(0, len(hops), batch):
        h = hops.index(slice(i, i + batch))
        out = om(h.z0, h.command)
        ps.append(torch.sigmoid(out['p_logit']))
        taus.append(out['tau'])
        lands.append(out['landing'])
    p, tau, land = torch.cat(ps), torch.cat(taus), torch.cat(lands)
    y = hops.success
    ece, _ = reliability(p, y)
    ok = y.bool()
    return {
        'ece': ece,
        'acc': ((p > 0.5) == ok).float().mean().item(),
        'success_rate': ok.float().mean().item(),
        'tau_mae': (tau - hops.tau)[ok].abs().mean().item() if ok.any() else float('nan'),
        'land_err': (land - hops.landing).norm(dim=-1).mean().item(),
        'land_err_rel': ((land - hops.landing).norm(dim=-1).mean()
                         / (hops.landing - hops.z0).norm(dim=-1).mean().clamp(min=1e-8)).item(),
    }


def finetune_on_real_hops(om, opt, real: Hops, imagined: Hops | None = None,
                          steps=200, batch=256, w_tau=0.1, real_frac=0.5, gen=None):
    """Phase 3 component 5: executed hops correct the option model and
    anchor the stage-2 labels; mixing in imagined hops keeps coverage."""
    keep_r = torch.ones(len(real), dtype=torch.bool, device=real.z0.device)
    stats = {}
    for _ in range(steps):
        nr = batch if imagined is None else int(batch * real_frac)
        idx = torch.randint(len(real), (nr,), generator=gen).to(real.z0.device)
        h, keep = real.index(idx), keep_r[idx]
        if imagined is not None and batch - nr > 0:
            j = torch.randint(len(imagined), (batch - nr,), generator=gen).to(real.z0.device)
            h = h.cat(imagined.index(j))
            keep = torch.cat([keep, torch.ones(batch - nr, dtype=torch.bool, device=keep.device)])
        full = torch.arange(len(h), device=keep.device)
        stats = option_step(om, opt, h, full, keep, w_tau)
    return stats
