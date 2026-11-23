"""Losses, plus the registry that enforces the plan's loss-weight cap.

Rule (Evaluation protocol): at most four tunable weights on losses that reach
the encoder; detached heads do not count. Every training entry point
registers its losses and calls `check_cap()` before the first step.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class LossSpec:
    name: str
    weight: float
    reaches_encoder: bool
    tunable: bool = True  # False for the fixed reference term (prediction)


@dataclass
class LossRegistry:
    max_tunable_encoder_weights: int = 4
    specs: dict = field(default_factory=dict)

    def add(self, name, weight, reaches_encoder, tunable=True):
        self.specs[name] = LossSpec(name, weight, reaches_encoder, tunable)
        return self

    def n_tunable_encoder(self) -> int:
        return sum(
            s.reaches_encoder and s.tunable and s.weight != 0
            for s in self.specs.values()
        )

    def check_cap(self):
        n = self.n_tunable_encoder()
        if n > self.max_tunable_encoder_weights:
            names = [
                s.name for s in self.specs.values()
                if s.reaches_encoder and s.tunable and s.weight != 0
            ]
            raise ValueError(
                f'{n} tunable encoder-shaping loss weights {names}; '
                f'the plan caps this at {self.max_tunable_encoder_weights}'
            )
        return self

    def total(self, terms: dict) -> torch.Tensor:
        return sum(self.specs[k].weight * v for k, v in terms.items())

    def describe(self) -> str:
        return ', '.join(
            f'{s.name}={s.weight:g}{"*" if s.reaches_encoder else ""}'
            for s in self.specs.values()
        ) + '  (* reaches encoder)'


# ---------------------------------------------------------------------------
# QRL (Wang et al., 2023): maximise distances between random pairs subject to
# local constraints d(s, s') <= cost on observed transitions. With a
# quasimetric head the triangle inequality makes the Bellman inequality
# d(s, g) <= cost + d(s', g) hold by construction.
# ---------------------------------------------------------------------------


class QRLDual(nn.Module):
    """Lagrange multiplier for the local constraint, updated by dual ascent."""

    def __init__(self, init: float = 1.0):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor(float(init)).expm1().log())

    @property
    def lam(self):
        return F.softplus(self.raw)


def qrl_loss(d_local, cost, d_far, dual: QRLDual, eps: float = 0.25,
             margin: float = 100.0, beta: float = 0.1,
             d_lower: torch.Tensor | None = None, cost_lower: torch.Tensor | None = None):
    """d_local: d(s, s') on transitions with known `cost`; d_far: d on random
    pairs (push-up, saturating at `margin`).
    Optional d_lower, cost_lower: lower-bound constraints d >= cost_lower
    (e.g. timed-out hops where d(z0, c) >= T_max).
    Returns (model loss, dual loss, stats). Minimise both; the dual loss ascends
    lambda on violation."""
    push = F.softplus(margin - d_far, beta=beta).mean()
    viol_upper = F.relu(d_local - cost).square().mean()
    viol_lower = torch.tensor(0.0, device=d_local.device)
    if d_lower is not None and len(d_lower) > 0 and cost_lower is not None:
        viol_lower = F.relu(cost_lower - d_lower).square().mean()
    viol = viol_upper + viol_lower
    lam = dual.lam
    loss_model = push + lam.detach() * viol
    loss_dual = -lam * (viol.detach() - eps ** 2)
    stats = {
        'qrl_push': push.item(), 'qrl_viol': viol.item(), 'qrl_viol_upper': viol_upper.item(),
        'qrl_viol_lower': viol_lower.item(), 'qrl_lam': lam.item(),
        'd_far': d_far.mean().item(),
    }
    return loss_model, loss_dual, stats


def bellman_hinge(d_start_goal, cost, d_land_goal):
    """d(z0, g) <= cost + sg[d(landing, g)]; only needed when the distance
    head is not a quasimetric (e.g. an MLP ablation)."""
    return F.relu(d_start_goal - cost - d_land_goal.detach()).square().mean()


def hilbert_loss(head, target_head, z, z_next, g, is_goal, expectile=0.95,
                 gamma=0.99):
    """Action-free expectile TD on V(s, g) = -||phi(s) - phi(g)|| (Park et
    al., 2024 / HILP). Targets come from a slow-moving copy of the head."""
    with torch.no_grad():
        v_next = -target_head(z_next, g)
        reward = is_goal.float() - 1.0
        target = reward + gamma * (1.0 - is_goal.float()) * v_next
    v = -head(z, g)
    adv = target - v
    w = torch.where(adv > 0, expectile, 1 - expectile)
    return (w * adv.square()).mean()


# ---------------------------------------------------------------------------
# option model
# ---------------------------------------------------------------------------


def option_loss(pred: dict, landing, tau, success, keep, w_tau=0.1,
                sigma: float = 1.0):
    """Landing regression (or mixture NLL), |tau error|, success BCE; rows
    with keep = 0 (unreliable imagined labels) are dropped."""
    land = pred['landings']
    if land.size(1) == 1:
        l_land = (land[:, 0] - landing).pow(2).mean(-1)
    else:
        sq = (land - landing[:, None]).pow(2).sum(-1) / (2 * sigma ** 2)
        logw = pred['mode_logits'].log_softmax(-1)
        l_land = -(logw - sq).logsumexp(-1) / land.size(-1)
    l_tau = (pred['tau'] - tau).abs()
    l_p = F.binary_cross_entropy_with_logits(
        pred['p_logit'], success.float(), reduction='none'
    )
    w = keep.float()
    denom = w.sum().clamp(min=1)
    terms = {
        'land': (w * l_land).sum() / denom,
        'tau': (w * l_tau).sum() / denom,
        'p': (w * l_p).sum() / denom,
    }
    return terms['land'] + w_tau * terms['tau'] + terms['p'], terms


# ---------------------------------------------------------------------------
# low-level training terms (Phase 1 grounding arms, Phase 1b)
# ---------------------------------------------------------------------------


def lore_weights(n: int, decay: float = 0.5, device=None) -> torch.Tensor:
    """Dual-WM's LoRe: exponentially decaying horizon weights, summing to 1.
    On TwoRoom, 5 steps beat 1 and 10; exponential beat linear and uniform."""
    w = decay ** torch.arange(n, dtype=torch.float32, device=device)
    return w / w.sum()


def centered(z: torch.Tensor) -> torch.Tensor:
    """Window-centred latents for TC-LeWM-style centred SIGReg: removes what
    stays constant within a clip, the episode-constant shortcut."""
    return z - z.mean(dim=1, keepdim=True)
