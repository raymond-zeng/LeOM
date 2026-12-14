"""Goal-conditioned controllers pi(window, command) -> next action block.

Which controller the option model describes is an open question in the plan
(single-pass INTACT-style, iterative LePlanner-style, Hilbert-style, or
LeWAM). `make_controller` keeps it a config choice: 'head' is the trained
GoalActionHead, 'cem' needs no training, and the `Weakened` wrapper builds the
deliberately weakened controllers for the swap experiment. Weakening acts on
the controller's output, never on the environment, so the world model stays
valid.
"""

import torch

from leom.heads import FlowActionHead, GoalActionHead
from leom.lowlevel import LowLevel, Window


class Controller:
    def __call__(self, window: Window, command: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class HeadController(Controller):
    """Wraps a `GoalActionHead` or `FlowActionHead`.

    For `FlowActionHead`, optional `n_samples > 1` with `lowlevel` draws `M`
    candidate action blocks from the learned flow distribution and picks the
    one whose 1-step predicted latent `lowlevel.next(w, a)` lands closest to
    `command` (optionally gated to `||command - z|| < select_radius`). This
    provides a general, world-model-native precision finisher with zero
    displacement-action or odometry assumptions.
    """

    def __init__(self, head: GoalActionHead | FlowActionHead,
                 lowlevel: LowLevel | None = None,
                 n_samples: int = 1, select_radius: float = 0.0,
                 flow_steps: int | None = None, flow_temp: float | None = None):
        self.head = head
        self.ll = lowlevel
        self.n_samples = max(1, int(n_samples))
        self.select_radius = float(select_radius)
        self.flow_steps = flow_steps
        self.flow_temp = flow_temp

    @torch.no_grad()
    def __call__(self, window, command):
        z = window.last
        if not isinstance(self.head, FlowActionHead):
            return self.head(z, command)
        if self.n_samples <= 1 or self.ll is None:
            return self.head.sample(z, command, steps=self.flow_steps, temp=self.flow_temp)
        B = len(z)
        M = self.n_samples
        if self.select_radius > 0.0:
            near = (command - z).norm(dim=-1) < self.select_radius
            if not near.any():
                return self.head.sample(z, command, steps=self.flow_steps, temp=self.flow_temp)
            out = self.head.sample(z, command, steps=self.flow_steps, temp=self.flow_temp)
            idx = near.nonzero().squeeze(-1)
            w_sub = window.select(idx)
            z_sub, c_sub = z[idx], command[idx]
            a_cand = self.head.sample(
                z_sub.repeat_interleave(M, 0), c_sub.repeat_interleave(M, 0),
                steps=self.flow_steps, temp=self.flow_temp,
            )
            z_next = self.ll.next(w_sub.repeat(M), a_cand)
            d = (z_next - c_sub.repeat_interleave(M, 0)).norm(dim=-1).view(len(idx), M)
            best = d.argmin(dim=1)
            out[idx] = a_cand.view(len(idx), M, -1)[torch.arange(len(idx), device=z.device), best]
            return out
        a_cand = self.head.sample(
            z.repeat_interleave(M, 0), command.repeat_interleave(M, 0),
            steps=self.flow_steps, temp=self.flow_temp,
        )
        z_next = self.ll.next(window.repeat(M), a_cand)
        d = (z_next - command.repeat_interleave(M, 0)).norm(dim=-1).view(B, M)
        best = d.argmin(dim=1)
        return a_cand.view(B, M, -1)[torch.arange(B, device=z.device), best]


class ModelCEMController(Controller):
    """Short-horizon CEM in the frozen world model toward the command.

    With `proposal` set it searches around that controller's open-loop
    proposal instead of from zero: the plan's fallback for raw action-space
    CEM, which collapsed to 3-8% on small human datasets.
    """

    def __init__(self, lowlevel: LowLevel, horizon=5, samples=256, elites=32,
                 iters=4, init_std=1.0, proposal: Controller | None = None,
                 cost=None, a_max=3.0, act_filter=None):
        self.ll = lowlevel
        self.horizon, self.samples, self.elites, self.iters = horizon, samples, elites, iters
        self.init_std = init_std
        self.proposal = proposal
        self.cost = cost or (lambda z, c: (z - c).pow(2).sum(-1))
        self.a_max = a_max
        # (N, A) -> (N, A) actuator handicap, e.g. `Weakened.apply`. The search then
        # runs in commanded space: it rolls out and returns the filtered actions, so
        # `proposal` must be the un-handicapped controller or the filter lands twice.
        self.act_filter = act_filter

    @torch.no_grad()
    def plan(self, window: Window, command: torch.Tensor):
        B, A, H, S = window.z.size(0), self.ll.action_dim, self.horizon, self.samples
        max_b = max(1, 4096 // max(1, S))
        if B > max_b:
            return torch.cat(
                [self.plan(window.select(slice(i, i + max_b)), command[i:i + max_b])
                 for i in range(0, B, max_b)],
                dim=0,
            )
        dev = window.z.device
        mean = torch.zeros(B, H, A, device=dev)
        if self.proposal is not None:
            w = window
            for t in range(H):
                mean[:, t] = self.proposal(w, command)
                a_t = mean[:, t] if self.act_filter is None else self.act_filter(mean[:, t])
                w = self.ll.step(w, a_t)
        std = torch.full_like(mean, self.init_std)
        cmd = command.repeat_interleave(S, 0)
        rep = window.repeat(S)
        best = mean
        for _ in range(self.iters):
            acts = mean[:, None] + std[:, None] * torch.randn(B, S, H, A, device=dev)
            acts = acts.clamp(-self.a_max, self.a_max)
            acts[:, 0] = mean  # keep the incumbent
            w = rep
            flat = acts.flatten(0, 1)
            if self.act_filter is not None:
                flat = self.act_filter(flat.flatten(0, 1)).view_as(flat)
            run = torch.zeros(B * S, device=dev)
            for t in range(H):
                w = self.ll.step(w, flat[:, t])
                run = run + self.cost(w.last, cmd)  # every step, so it holds
            cost = run.view(B, S)
            top = cost.topk(self.elites, dim=1, largest=False).indices
            el = acts.gather(1, top[..., None, None].expand(-1, -1, H, A))
            mean, std = el.mean(1), el.std(1).clamp(min=0.05)
            best = el[:, 0]
        return best

    def __call__(self, window, command):
        a = self.plan(window, command)[:, 0]
        return a if self.act_filter is None else self.act_filter(a)


class Weakened(Controller):
    """Caps per-env-step action magnitude, applies directional/anisotropic scaling,
    and/or disables env action dims.

    Works in normalised units; a disabled raw dim is pinned to the normalised
    value of raw 0, i.e. -mean / std.
    """

    def __init__(self, base: Controller, frameskip: int, env_action_dim: int,
                 max_norm: float | None = None, disabled_dims=(),
                 action_mean=None, action_std=None,
                 aniso_dim: int | None = None, aniso_scale: float = 1.0,
                 aniso_sign: int = -1):
        self.base = base
        self.fs, self.ad = frameskip, env_action_dim
        self.max_norm = max_norm
        self.disabled = list(disabled_dims)
        if self.disabled:
            self.zero = (-action_mean / action_std)[self.disabled]
        self.aniso_dim = aniso_dim
        self.aniso_scale = aniso_scale
        self.aniso_sign = aniso_sign

    def __call__(self, window, command):
        return self.apply(self.base(window, command))

    def apply(self, a: torch.Tensor) -> torch.Tensor:
        """The handicap alone, on an (N, frameskip * env_action_dim) action block."""
        a = a.view(-1, self.fs, self.ad).clone()
        if self.max_norm is not None:
            n = a.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            a = a * (self.max_norm / n).clamp(max=1.0)
        if self.disabled:
            a[..., self.disabled] = self.zero.to(a)
        if self.aniso_dim is not None and self.aniso_scale != 1.0:
            val = a[..., self.aniso_dim]
            mask = (val < 0) if self.aniso_sign < 0 else (val > 0)
            a[..., self.aniso_dim] = torch.where(mask, val * self.aniso_scale, val)
        return a.flatten(1)


class HomingFinisher:
    """The last stretch: once the latent is within `radius` of the goal, move
    the agent itself the displacement it still owes.

    The arrival radius is coarse next to a task's success test. On PushT 35-70%
    of failed episodes had the block inside the tolerance while the agent was
    not at its own goal position, which moves the latent little. `odom`
    (`heads.OdometryHead`) reads that displacement in raw action units, and the
    homing block spreads it over the block's env steps, capped at `step_max`
    per step. Rows outside the radius, or already within `tol` of the goal's
    agent position, keep the block they came with.

    With `lowlevel` set the homing block must also win in the frozen model: it
    replaces the incoming block only where its predicted next latent is closer
    to the goal than the incoming block's. Inside the radius the controller may
    still be moving the object, and homing then would walk the agent away from
    its work (at PushT offset 25 the unchecked rule lost 40 episodes in 1000
    while gaining 97).
    """

    def __init__(self, odom, action_mean, action_std, frameskip: int, radius: float,
                 step_max: float, tol: float = 0.05, lowlevel: LowLevel | None = None):
        self.odom = odom
        self.mean, self.std = action_mean, action_std
        self.fs, self.radius, self.step_max, self.tol = frameskip, radius, step_max, tol
        self.ll = lowlevel

    @torch.no_grad()
    def __call__(self, window: Window, goal: torch.Tensor, block: torch.Tensor):
        """Window, (B, D) goal, (B, A) normalised action block -> the block
        with homing rows replaced, and the (B,) mask of those rows."""
        z = window.last
        owed = self.odom(goal) - self.odom(z)  # raw action units
        home = ((z - goal).norm(dim=-1) < self.radius) & (owed.norm(dim=-1) > self.tol)
        step = owed / self.fs
        step = step * (self.step_max / step.norm(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(max=1.0)
        a = ((step - self.mean.to(step)) / self.std.to(step))[:, None].expand(-1, self.fs, -1).flatten(1)
        a = a.to(block.dtype)
        if self.ll is not None and home.any():
            rows = home.nonzero().squeeze(-1)
            w, g = window.select(rows), goal[rows]
            d_home = (self.ll.next(w, a[rows]) - g).norm(dim=-1)
            d_keep = (self.ll.next(w, block[rows]) - g).norm(dim=-1)
            home = home.clone()
            home[rows] = d_home < d_keep
        return torch.where(home[:, None], a, block), home


def make_controller(kind: str, lowlevel: LowLevel, head=None, **kw) -> Controller:
    if kind == 'head':
        head_kw = {k: kw[k] for k in ('n_samples', 'select_radius', 'flow_steps', 'flow_temp') if k in kw}
        return HeadController(head, lowlevel=lowlevel if head_kw.get('n_samples', 1) > 1 else None, **head_kw)
    if kind == 'cem':
        return ModelCEMController(lowlevel, **kw)
    if kind == 'head+cem':
        return ModelCEMController(lowlevel, proposal=HeadController(head), **kw)
    raise ValueError(kind)
