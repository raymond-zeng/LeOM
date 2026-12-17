"""Heads on the frozen latent (Phase 1, 1b) and the option model (Phase 2).

Everything here reads latents z (B, D) and action blocks a (B, A) produced by
`lowlevel.py`; none of it reaches the encoder unless `train_lowlevel.py`
explicitly routes a loss there (see `losses.LossRegistry`).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def mlp(din: int, hidden: int, dout: int, depth: int = 2, norm: bool = True):
    layers, d = [], din
    for _ in range(depth):
        layers += [nn.Linear(d, hidden)]
        if norm:
            layers += [nn.LayerNorm(hidden)]
        layers += [nn.GELU()]
        d = hidden
    layers += [nn.Linear(d, dout)]
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# quasimetrics: directed, d(x, x) = 0, triangle inequality by construction
# ---------------------------------------------------------------------------


def iqe_components(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Interval Quasimetric Embedding (Wang & Isola, 2022).

    x, y: (..., k, c). For each of the k components, the length of the union
    of the intervals [x_i, max(x_i, y_i)] over its c coordinates -> (..., k).
    """
    c = x.shape[-1]
    valid = x < y
    xy = torch.cat(torch.broadcast_tensors(x, y), dim=-1)
    sxy, ixy = xy.sort(dim=-1)
    # +1 when an interval opens (an x end), -1 when it closes (a y end)
    neg_inc = torch.gather(valid, -1, ixy % c) * torch.where(ixy < c, -1, 1)
    neg_f = (torch.cumsum(neg_inc, -1) < 0).to(sxy.dtype) * -1.0
    neg_incf = torch.cat([neg_f[..., :1], torch.diff(neg_f, dim=-1)], -1)
    return (sxy * neg_incf).sum(-1)


class QuasimetricHead(nn.Module):
    """d(z, g) >= 0, directed. `kind='iqe'` (max-mean reduced IQE) or 'mrn'
    (asymmetric max-ReLU part + symmetric Euclidean part). Units are those of
    the costs it is trained against (predictor steps)."""

    def __init__(self, latent_dim: int, hidden: int = 512, emb: int = 256,
                 kind: str = 'iqe', components: int = 16, depth: int = 2):
        super().__init__()
        self.kind = kind
        self.components = components
        self.phi = mlp(latent_dim, hidden, emb, depth)
        self.raw_alpha = nn.Parameter(torch.zeros(()))  # iqe max/mean mix
        self.scale = nn.Parameter(torch.zeros(()))

    def embed(self, z):
        return self.phi(z)

    def dist_emb(self, ex, ey):
        if self.kind == 'iqe':
            k = self.components
            comp = iqe_components(ex.unflatten(-1, (k, -1)), ey.unflatten(-1, (k, -1)))
            a = torch.sigmoid(self.raw_alpha)
            d = a * comp.amax(-1) + (1 - a) * comp.mean(-1)
        elif self.kind == 'mrn':
            h = ex.size(-1) // 2
            asym = F.relu(ex[..., :h] - ey[..., :h]).amax(-1)
            sym = (ex[..., h:] - ey[..., h:]).norm(dim=-1)
            d = asym + sym
        else:
            raise ValueError(self.kind)
        return d * self.scale.exp()

    def forward(self, z, g):
        return self.dist_emb(self.embed(z), self.embed(g))


class HilbertHead(nn.Module):
    """Hilbert representation phi (Park et al., 2024): ||phi(s) - phi(g)||
    approximates the optimal temporal distance, trained action-free by
    expectile TD (`losses.hilbert_loss`). Symmetric: rung 3 of the ladder."""

    def __init__(self, latent_dim: int, hidden: int = 512, emb: int = 32, depth: int = 2):
        super().__init__()
        self.phi = mlp(latent_dim, hidden, emb, depth)

    def forward(self, z, g):
        return (self.phi(z) - self.phi(g)).norm(dim=-1)


class ResidualQuasimetricHead(nn.Module):
    """Hybrid directed quasimetric: d(z, g) = alpha * base(z, g) + delta(z, g).

    Combines a frozen smooth long-range metric base (e.g., `HilbertHead`) with
    a trainable directed `QuasimetricHead` residual `delta` initialized near
    zero. Because `alpha > 0` and both terms satisfy `d(x, x) = 0` and the
    triangle inequality, their sum is strictly a directed quasimetric:
      - Nominally (when controller time ~ data time), `delta ~ 0` and it retains
        Hilbert's full long-range ordering.
      - Under controller shift (weakened pi, CEM swap, one-way doors), `delta`
        learns asymmetric controller-time penalties in imagination.
    """

    def __init__(self, latent_dim: int, base: nn.Module | None = None,
                 hidden: int = 512, emb: int = 256, kind: str = 'iqe',
                 components: int = 16, depth: int = 2, init_residual_log_scale: float = -4.0):
        super().__init__()
        self.base = base if base is not None else HilbertHead(latent_dim)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.delta = QuasimetricHead(latent_dim, hidden=hidden, emb=emb,
                                     kind=kind, components=components, depth=depth)
        with torch.no_grad():
            self.delta.scale.fill_(init_residual_log_scale)
        # softplus(raw_base_scale) starts at 1.0
        self.raw_base_scale = nn.Parameter(torch.tensor(float(math.log(math.expm1(1.0)))))

    def forward(self, z, g):
        with torch.no_grad():
            b = self.base(z, g)
        alpha = F.softplus(self.raw_base_scale)
        return alpha * b + self.delta(z, g)


# ---------------------------------------------------------------------------
# grounding heads
# ---------------------------------------------------------------------------


class InverseDynamicsHead(nn.Module):
    """Contrastive inverse dynamics: score(z_t, z_t+1, a_t) against in-batch
    actions. AC-MTM found plain regression collapsed on 2 of 3 Reacher seeds
    once SIGReg was dropped, hence InfoNCE. SMWM's caveat: it can
    under-encode what the agent does not control (a goal marker)."""

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 512,
                 emb: int = 128, temperature: float = 0.1):
        super().__init__()
        self.f = mlp(2 * latent_dim, hidden, emb)
        self.g = mlp(action_dim, hidden, emb)
        self.temperature = temperature

    def logits(self, z, z_next, a):
        u = F.normalize(self.f(torch.cat([z, z_next], -1)), dim=-1)
        v = F.normalize(self.g(a), dim=-1)
        return u @ v.T / self.temperature

    def loss(self, z, z_next, a):
        lg = self.logits(z, z_next, a)
        return F.cross_entropy(lg, torch.arange(len(lg), device=lg.device))


class GoalActionHead(nn.Module):
    """p(a | z, z_g), INTACT/DA-LeWM style, trained on hindsight goals from
    the same trajectory. Used as the controller pi: it maps a command latent
    to the next normalised action block."""

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 1024,
                 depth: int = 3, a_max: float = 3.0):
        super().__init__()
        self.net = mlp(3 * latent_dim, hidden, action_dim, depth)
        self.a_max = a_max

    def forward(self, z, g):
        a = self.net(torch.cat([z, g, g - z], -1))
        return self.a_max * torch.tanh(a / self.a_max)


class FlowActionHead(nn.Module):
    """Conditional Flow Matching (OT-CFM) multimodal controller p(a | z, g).

    Replaces single-mode MSE `GoalActionHead` and eliminates task-specific
    displacement/odometry finishers (`HomingFinisher`):
      - Multimodal action distribution avoids averaging conflicting trajectories.
      - Multiscale goal-residual conditioning (`g - z`, unit direction
        `(g - z) / (||g - z|| + eps)`, and `log(||g - z|| + eps)`) keeps the
        controller sharp both far away and inside the near-goal radius.
      - Drop-in compatible with `GoalActionHead` via `forward(z, g)`.
    """

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 1024,
                 depth: int = 3, a_max: float = 3.0, n_steps: int = 8,
                 temp: float = 1.0, time_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden = hidden
        self.depth = depth
        self.a_max = a_max
        self.n_steps = n_steps
        self.temp = temp
        self.time_dim = time_dim

        # [z, g, g - z, dir(g - z), log(||g - z|| + 1e-3)] -> 4*D + 1
        self.cond_enc = nn.Sequential(
            nn.Linear(4 * latent_dim + 1, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.x_proj = nn.Linear(action_dim, hidden)
        self.time_emb = nn.Sequential(
            _SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.blocks = nn.ModuleList(_AdaResBlock(hidden) for _ in range(depth))
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, action_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _encode_cond(self, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        gz = g - z
        dist = gz.norm(dim=-1, keepdim=True)
        direction = gz / (dist + 1e-3)
        log_dist = torch.log(dist + 1e-3)
        return self.cond_enc(torch.cat([z, g, gz, direction, log_dist], dim=-1))

    def velocity(self, a_t: torch.Tensor, t: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = h_cond + self.x_proj(a_t)
        for blk in self.blocks:
            h = blk(h, t_emb)
        return self.out_proj(self.out_norm(h))

    def loss(self, z: torch.Tensor, g: torch.Tensor, target_a: torch.Tensor,
             weights: torch.Tensor | None = None, gen=None) -> torch.Tensor:
        B = z.size(0)
        a1 = target_a.clamp(-self.a_max, self.a_max)
        if gen is not None:
            a0 = torch.randn(a1.shape, generator=gen, device=gen.device, dtype=a1.dtype).to(a1.device)
            t = torch.rand((B, 1), generator=gen, device=gen.device, dtype=a1.dtype).to(a1.device)
        else:
            a0 = torch.randn_like(a1)
            t = torch.rand((B, 1), device=a1.device, dtype=a1.dtype)
        at = (1.0 - t) * a0 + t * a1
        u = a1 - a0
        h_cond = self._encode_cond(z, g)
        v = self.velocity(at, t, h_cond)
        per_sample = (v - u).pow(2).mean(dim=-1)
        if weights is not None:
            w = weights.to(per_sample.dtype).clamp(min=0.0)
            return (w * per_sample).sum() / w.sum().clamp(min=1e-8)
        return per_sample.mean()

    def sample(self, z: torch.Tensor, g: torch.Tensor, steps: int | None = None,
               temp: float | None = None, gen=None, chunk: int = 32768, noise=None) -> torch.Tensor:
        steps = self.n_steps if steps is None else steps
        temp = self.temp if temp is None else temp
        if len(z) > chunk:
            return torch.cat([
                self.sample(z[i:i + chunk], g[i:i + chunk], steps=steps, temp=temp, gen=gen, chunk=chunk,
                            noise=None if noise is None else noise[i:i + chunk])
                for i in range(0, len(z), chunk)
            ])
        B = z.size(0)
        h_cond = self._encode_cond(z, g)
        if temp == 0.0:
            a = torch.zeros((B, self.action_dim), device=z.device, dtype=z.dtype)
        elif noise is not None:
            a = noise * temp
        elif gen is not None:
            # Match B=1 noise for paired branch execution. Normal RNG kernels
            # can produce different prefixes for different request shapes.
            first = torch.randn((1, self.action_dim), generator=gen, device=gen.device, dtype=z.dtype)
            if B > 1:
                rest = torch.randn((B - 1, self.action_dim), generator=gen, device=gen.device, dtype=z.dtype)
                first = torch.cat((first, rest))
            a = first.to(z.device) * temp
        else:
            a = torch.randn((B, self.action_dim), device=z.device, dtype=z.dtype) * temp
        dt = 1.0 / max(1, steps)
        for i in range(steps):
            t = torch.full((B, 1), i * dt, device=z.device, dtype=z.dtype)
            a = a + dt * self.velocity(a, t, h_cond)
        return self.a_max * torch.tanh(a / self.a_max)

    def forward(self, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.sample(z, g)


class OdometryHead(nn.Module):
    """psi(z): coordinates in which the agent's own displacement is the sum of
    the actions it took, psi(z_later) - psi(z) = sum of the raw env actions in
    between. Trained from latents and actions alone (no state labels), so it
    only means something where actions are displacement commands; the fit on
    held-out episodes says whether they are (PushT: one action unit moves the
    agent about 39 px per env step, R^2 0.98). psi is defined up to a constant,
    which cancels in the only way it is used: psi(goal) - psi(z), the agent
    displacement still owed (`controller.HomingFinisher`)."""

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.latent_dim, self.action_dim, self.hidden, self.depth = latent_dim, action_dim, hidden, depth
        self.net = mlp(latent_dim, hidden, action_dim, depth)

    def forward(self, z):
        return self.net(z)

    def loss(self, z0, z1, disp):
        """disp (B, a): summed raw actions from the frame of z0 to that of z1."""
        return F.smooth_l1_loss(self(z1) - self(z0), disp)


class SubgoalHead(nn.Module):
    """Learned subgoal proposer: the latent k blocks ahead on the way from z to
    goal g, trained like pi on hindsight goals from the same trajectory. It
    stands in for the demonstration frames of search='demo' (which the planner
    scores to near the oracle). Predictions are a learned correction to a
    straight step toward g at the typical latent move per block (`gap`), and
    start out equal to it."""

    def __init__(self, latent_dim: int, k_max: int = 8, hidden: int = 1024, depth: int = 3,
                 gap: float = 1.0):
        super().__init__()
        self.k_max = k_max
        self.register_buffer('gap', torch.tensor(float(gap)))
        self.net = mlp(3 * latent_dim + k_max, hidden, latent_dim, depth)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, g, k):
        """k: (B,) long in 1..k_max."""
        gz = g - z
        frac = (k * self.gap / gz.norm(dim=-1).clamp(min=1e-6)).clamp(max=1.0)[:, None]
        kk = F.one_hot(k - 1, self.k_max).to(z.dtype)
        return z + frac * gz + self.net(torch.cat([z, g, gz, kk], -1))


class _SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t * freqs[None, :] * (2.0 * math.pi)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class _AdaResBlock(nn.Module):
    """Pre-norm residual MLP block with FiLM / AdaLN time modulation."""

    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.mod = nn.Linear(hidden, 2 * hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.mod(t_emb).chunk(2, dim=-1)
        x = self.norm(h) * (1.0 + scale) + shift
        return h + self.fc2(F.gelu(self.fc1(x)))


class FlowMatchingSubgoalHead(nn.Module):
    """Conditional Flow Matching (OT-CFM) subgoal proposer p(c | z, g, k).

    Transports Gaussian noise r_0 ~ N(0, I) to the standardised residual
    r_1 = (c - anchor(z, g, k)) / scale, producing sharp, multimodal,
    on-manifold subgoal proposals with no test-time latent bank or snapping.
    Supports weighted CFM loss for option-aligned adaptation in imagination.
    """

    def __init__(self, latent_dim: int, k_max: int = 8, hidden: int = 1024, depth: int = 3,
                 gap: float = 1.0, scale: torch.Tensor | float = 1.0,
                 n_steps: int = 8, temp: float = 1.0, time_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.k_max = k_max
        self.hidden = hidden
        self.depth = depth
        self.n_steps = n_steps
        self.temp = temp
        self.time_dim = time_dim
        self.register_buffer('gap', torch.tensor(float(gap)))
        sc = torch.as_tensor(scale, dtype=torch.float32)
        if sc.ndim == 0:
            sc = sc.expand(latent_dim).clone()
        self.register_buffer('scale', sc.clamp(min=1e-3))

        self.cond_enc = nn.Sequential(
            nn.Linear(3 * latent_dim + k_max, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.x_proj = nn.Linear(latent_dim, hidden)
        self.time_emb = nn.Sequential(
            _SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.blocks = nn.ModuleList(_AdaResBlock(hidden) for _ in range(depth))
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def anchor(self, z: torch.Tensor, g: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        gz = g - z
        frac = (k * self.gap / gz.norm(dim=-1).clamp(min=1e-6)).clamp(max=1.0)[:, None]
        return z + frac * gz

    def _encode_cond(self, z: torch.Tensor, g: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        gz = g - z
        kk = F.one_hot(k - 1, self.k_max).to(z.dtype)
        return self.cond_enc(torch.cat([z, g, gz, kk], -1))

    def velocity(self, r_t: torch.Tensor, t: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = h_cond + self.x_proj(r_t)
        for blk in self.blocks:
            h = blk(h, t_emb)
        return self.out_proj(self.out_norm(h))

    def loss(self, z: torch.Tensor, g: torch.Tensor, k: torch.Tensor, target: torch.Tensor,
             weights: torch.Tensor | None = None, gen=None) -> torch.Tensor:
        """Optimal-transport conditional flow matching loss, with optional
        per-sample weights for advantage-weighted / option-aligned updates."""
        B = z.size(0)
        anc = self.anchor(z, g, k)
        r1 = (target - anc) / self.scale
        if gen is not None:
            r0 = torch.randn(r1.shape, generator=gen, device=gen.device, dtype=r1.dtype).to(r1.device)
            t = torch.rand((B, 1), generator=gen, device=gen.device, dtype=r1.dtype).to(r1.device)
        else:
            r0 = torch.randn_like(r1)
            t = torch.rand((B, 1), device=r1.device, dtype=r1.dtype)
        rt = (1.0 - t) * r0 + t * r1
        u = r1 - r0
        h_cond = self._encode_cond(z, g, k)
        v = self.velocity(rt, t, h_cond)
        per_sample = (v - u).pow(2).mean(dim=-1)
        if weights is not None:
            w = weights.to(per_sample.dtype).clamp(min=0.0)
            return (w * per_sample).sum() / w.sum().clamp(min=1e-8)
        return per_sample.mean()

    def sample(self, z: torch.Tensor, g: torch.Tensor, k: torch.Tensor,
               steps: int | None = None, temp: float | None = None,
               gen=None, chunk: int = 32768, noise=None) -> torch.Tensor:
        steps = self.n_steps if steps is None else steps
        temp = self.temp if temp is None else temp
        if len(z) > chunk:
            return torch.cat([
                self.sample(z[i:i + chunk], g[i:i + chunk], k[i:i + chunk],
                            steps=steps, temp=temp, gen=gen, chunk=chunk,
                            noise=None if noise is None else noise[i:i + chunk])
                for i in range(0, len(z), chunk)
            ])
        B = z.size(0)
        anc = self.anchor(z, g, k)
        h_cond = self._encode_cond(z, g, k)
        if noise is not None:
            r = noise
        elif gen is not None:
            r = torch.randn((B, self.latent_dim), generator=gen, device=gen.device, dtype=z.dtype).to(z.device)
        else:
            r = torch.randn((B, self.latent_dim), device=z.device, dtype=z.dtype)
        r = r * temp
        dt = 1.0 / max(1, steps)
        for i in range(steps):
            t = torch.full((B, 1), i * dt, device=z.device, dtype=z.dtype)
            r = r + dt * self.velocity(r, t, h_cond)
        return anc + r * self.scale

    def sample_guided(self, z: torch.Tensor, g: torch.Tensor, k: torch.Tensor,
                      energy_fn, guide_scale: float = 0.5, guide_every: int = 2,
                      guide_clip: float = 1.0, steps: int | None = None,
                      temp: float | None = None, gen=None,
                      chunk: int = 16384) -> torch.Tensor:
        """Option-guided ODE sampling: steers the Euler trajectory toward lower
        `energy_fn(z, c_hat, g)` evaluated on the 1-step clean endpoint estimate
        `c_hat = anc + (r_t + (1 - t) * v_t) * scale`. The final Euler step is
        always unguided so proposals project back onto the latent manifold.
        """
        if guide_scale <= 0.0:
            return self.sample(z, g, k, steps=steps, temp=temp, gen=gen, chunk=chunk)
        steps = self.n_steps if steps is None else steps
        temp = self.temp if temp is None else temp
        if len(z) > chunk:
            return torch.cat([
                self.sample_guided(
                    z[i:i + chunk], g[i:i + chunk], k[i:i + chunk], energy_fn,
                    guide_scale=guide_scale, guide_every=guide_every, guide_clip=guide_clip,
                    steps=steps, temp=temp, gen=gen, chunk=chunk,
                )
                for i in range(0, len(z), chunk)
            ])
        B = z.size(0)
        with torch.no_grad():
            anc = self.anchor(z, g, k)
            h_cond = self._encode_cond(z, g, k)
            if gen is not None:
                r = torch.randn((B, self.latent_dim), generator=gen, device=gen.device, dtype=z.dtype).to(z.device)
            else:
                r = torch.randn((B, self.latent_dim), device=z.device, dtype=z.dtype)
            r = r * temp
        dt = 1.0 / max(1, steps)
        stride = max(1, guide_every)
        clip = max(float(guide_clip), 1e-6)
        for i in range(steps):
            t_val = i * dt
            with torch.no_grad():
                t = torch.full((B, 1), t_val, device=z.device, dtype=z.dtype)
                v_t = self.velocity(r, t, h_cond)
            if i < steps - 1 and (i % stride == 0):
                with torch.enable_grad():
                    r1_hat = (r + (1.0 - t_val) * v_t).detach().requires_grad_(True)
                    c_hat = anc + r1_hat * self.scale
                    energy = energy_fn(z, c_hat, g)
                    grad_r = torch.autograd.grad(energy.sum(), r1_hat, allow_unused=True)[0]
                if grad_r is not None:
                    grad_r = torch.nan_to_num(grad_r.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                    g_rms = grad_r.pow(2).mean(dim=-1, keepdim=True).sqrt()
                    step_g = grad_r * (clip / g_rms.clamp(min=1e-8)).clamp(max=1.0)
                    v_t = v_t - guide_scale * step_g
            r = r + dt * v_t
        return anc + r * self.scale

    def forward(self, z: torch.Tensor, g: torch.Tensor, k: torch.Tensor,
                steps: int | None = None, temp: float | None = None) -> torch.Tensor:
        return self.sample(z, g, k, steps=steps, temp=temp)


class DynamicsEnsemble(nn.Module):
    """Shared-trunk heads predicting the next latent from (z, a): the Phase 1b
    disagreement signal. Biased Dreams reports disagreement stops tracking
    accumulated error in long rollouts, so it masks labels; it is not the
    only surprise signal."""

    def __init__(self, latent_dim: int, action_dim: int, n: int = 5,
                 hidden: int = 1024):
        super().__init__()
        self.trunk = mlp(latent_dim + action_dim, hidden, hidden, depth=2)
        self.heads = nn.ModuleList(nn.Linear(hidden, latent_dim) for _ in range(n))

    def forward(self, z, a):
        h = F.gelu(self.trunk(torch.cat([z, a], -1)))
        return torch.stack([z + hd(h) for hd in self.heads], 0)  # (n, B, D)

    def loss(self, z, a, z_next):
        # each head sees its own bootstrap mask so the heads disagree off-data
        pred = self(z, a)
        mask = torch.rand(pred.shape[:2], device=z.device) < 0.8
        err = (pred - z_next[None]).pow(2).mean(-1)
        return (err * mask).sum() / mask.sum().clamp(min=1)

    @torch.no_grad()
    def disagreement(self, z, a):
        return self(z, a).var(0).mean(-1)


# ---------------------------------------------------------------------------
# the option model O(z, c) -> landing, duration, success
# ---------------------------------------------------------------------------


class OptionModel(nn.Module):
    """What pi does with command c from state z: where it lands, after how
    many predictor steps, and whether it gets within eps of c.

    `n_modes > 1` predicts a mixture of landings (the teleport mazes need a
    distribution; the plan leaves single vs mixture open). Landings are
    residuals on z.
    """

    def __init__(self, latent_dim: int, hidden: int = 1024, depth: int = 3,
                 n_modes: int = 1):
        super().__init__()
        self.n_modes = n_modes
        self.latent_dim = latent_dim
        self.trunk = mlp(3 * latent_dim, hidden, hidden, depth)
        self.land = nn.Linear(hidden, n_modes * latent_dim)
        self.out = nn.Linear(hidden, 2 + n_modes)  # log tau, p logit, mode logits

    def forward(self, z, c):
        h = F.gelu(self.trunk(torch.cat([z, c, c - z], -1)))
        land = z[:, None] + self.land(h).view(-1, self.n_modes, self.latent_dim)
        o = self.out(h)
        tau = 1.0 + F.softplus(o[:, 0])
        return {
            'landings': land,  # (B, K, D)
            'mode_logits': o[:, 2:],  # (B, K)
            'landing': self.mean_landing(land, o[:, 2:]),
            'tau': tau,
            'p_logit': o[:, 1],
        }

    @staticmethod
    def mean_landing(land, mode_logits):
        if land.size(1) == 1:
            return land[:, 0]
        w = mode_logits.softmax(-1)
        return (w[..., None] * land).sum(1)


class FlowOptionModel(nn.Module):
    """Distributional option model O(z, c) -> (p(z_land | z, c), tau, p_logit).

    Uses Conditional Flow Matching (OT-CFM) to predict sharp, on-manifold,
    multimodal landing distributions for long-horizon options (e.g., T_max=16..24
    or stochastic/bimodal dynamics), while predicting scalar duration `tau` and
    success logit `p_logit` from the shared (z, c, c - z) trunk.

    Drop-in compatible with `OptionModel` and `OptionEnsemble`.
    """

    def __init__(self, latent_dim: int, hidden: int = 1024, depth: int = 3,
                 n_modes: int = 1, scale: torch.Tensor | float = 1.0,
                 n_steps: int = 6, temp: float = 1.0, time_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.depth = depth
        self.n_modes = max(1, int(n_modes))
        self.n_steps = n_steps
        self.temp = temp
        self.time_dim = time_dim
        sc = torch.as_tensor(scale, dtype=torch.float32)
        if sc.ndim == 0:
            sc = sc.expand(latent_dim).clone()
        self.register_buffer('scale', sc.clamp(min=1e-3))

        self.cond_enc = nn.Sequential(
            nn.Linear(3 * latent_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.scalar_out = nn.Linear(hidden, 2)  # log tau, p logit
        self.x_proj = nn.Linear(latent_dim, hidden)
        self.time_emb = nn.Sequential(
            _SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.blocks = nn.ModuleList(_AdaResBlock(hidden) for _ in range(depth))
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, latent_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _encode_cond(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.cond_enc(torch.cat([z, c, c - z], dim=-1))

    def velocity(self, r_t: torch.Tensor, t: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = h_cond + self.x_proj(r_t)
        for blk in self.blocks:
            h = blk(h, t_emb)
        return self.out_proj(self.out_norm(h))

    def loss(self, z: torch.Tensor, c: torch.Tensor, landing: torch.Tensor,
             tau: torch.Tensor, success: torch.Tensor, keep: torch.Tensor,
             w_tau: float = 0.1, gen=None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B = z.size(0)
        h_cond = self._encode_cond(z, c)
        o = self.scalar_out(h_cond)
        pred_tau = 1.0 + F.softplus(o[:, 0])
        p_logit = o[:, 1]

        r1 = (landing - z) / self.scale
        if gen is not None:
            r0 = torch.randn(r1.shape, generator=gen, device=gen.device, dtype=r1.dtype).to(r1.device)
            t = torch.rand((B, 1), generator=gen, device=gen.device, dtype=r1.dtype).to(r1.device)
        else:
            r0 = torch.randn_like(r1)
            t = torch.rand((B, 1), device=r1.device, dtype=r1.dtype)
        rt = (1.0 - t) * r0 + t * r1
        u = r1 - r0
        v = self.velocity(rt, t, h_cond)
        l_land = (v - u).pow(2).mean(dim=-1)
        l_tau = (pred_tau - tau).abs()
        l_p = F.binary_cross_entropy_with_logits(p_logit, success.float(), reduction='none')

        w = keep.float()
        denom = w.sum().clamp(min=1.0)
        terms = {
            'land': (w * l_land).sum() / denom,
            'tau': (w * l_tau).sum() / denom,
            'p': (w * l_p).sum() / denom,
        }
        return terms['land'] + w_tau * terms['tau'] + terms['p'], terms

    def sample_landings(self, z: torch.Tensor, c: torch.Tensor, n_samples: int = 1,
                        steps: int | None = None, temp: float | None = None,
                        gen=None, h_cond: torch.Tensor | None = None,
                        chunk: int = 32768) -> torch.Tensor:
        """Draw `n_samples` on-manifold landings per (z, c) -> (B, n_samples, D)."""
        B = z.size(0)
        M = max(1, int(n_samples))
        steps = self.n_steps if steps is None else steps
        temp = self.temp if temp is None else temp
        if B * M > chunk and B > 1:
            bs = max(1, chunk // M)
            return torch.cat([
                self.sample_landings(
                    z[i:i + bs], c[i:i + bs], n_samples=M, steps=steps, temp=temp, gen=gen,
                    h_cond=None if h_cond is None else h_cond[i:i + bs], chunk=chunk,
                )
                for i in range(0, B, bs)
            ], dim=0)
        if h_cond is None:
            h_cond = self._encode_cond(z, c)
        h_rep = h_cond.repeat_interleave(M, 0) if M > 1 else h_cond
        N = B * M
        if temp == 0.0:
            r = torch.zeros((N, self.latent_dim), device=z.device, dtype=z.dtype)
        elif gen is not None:
            r = torch.randn((N, self.latent_dim), generator=gen, device=gen.device, dtype=z.dtype).to(z.device) * temp
        else:
            r = torch.randn((N, self.latent_dim), device=z.device, dtype=z.dtype) * temp
        dt = 1.0 / max(1, steps)
        for i in range(steps):
            t = torch.full((N, 1), i * dt, device=z.device, dtype=z.dtype)
            r = r + dt * self.velocity(r, t, h_rep)
        z_rep = z.repeat_interleave(M, 0) if M > 1 else z
        return (z_rep + r * self.scale).view(B, M, self.latent_dim)

    def forward(self, z: torch.Tensor, c: torch.Tensor,
                steps: int | None = None, temp: float | None = None,
                n_samples: int | None = None) -> dict[str, torch.Tensor]:
        h_cond = self._encode_cond(z, c)
        o = self.scalar_out(h_cond)
        tau = 1.0 + F.softplus(o[:, 0])
        M = self.n_modes if n_samples is None else max(1, int(n_samples))
        landings = self.sample_landings(z, c, n_samples=M, steps=steps,
                                        temp=temp, h_cond=h_cond)
        mode_logits = z.new_zeros((z.size(0), M))
        unc = (
            (landings - landings.mean(1, keepdim=True)).pow(2).sum(-1).mean(1).sqrt()
            if M > 1 else z.new_zeros(z.size(0))
        )
        return {
            'landings': landings,  # (B, M, D)
            'mode_logits': mode_logits,  # (B, M)
            'landing': landings[:, 0],  # sharp on-manifold sample (never a blurred mode average)
            'tau': tau,
            'p_logit': o[:, 1],
            'unc': unc,
        }


class OptionEnsemble(nn.Module):
    """Deep ensemble of E OptionModels exposing epistemic uncertainty and
    calibrated probabilities. Drop-in compatible with OptionModel."""

    def __init__(self, models: list[OptionModel]):
        super().__init__()
        if not models:
            raise ValueError('OptionEnsemble requires at least one OptionModel')
        self.models = nn.ModuleList(models)
        self.latent_dim = models[0].latent_dim
        self.n_modes = models[0].n_modes
        self.register_buffer('logit_scale', torch.tensor(1.0))
        self.register_buffer('logit_bias', torch.tensor(0.0))
        self.register_buffer('unc_alpha', torch.tensor(0.0))

    def _raw_forward(self, z: torch.Tensor, c: torch.Tensor) -> dict[str, torch.Tensor]:
        outs = [m(z, c) for m in self.models]
        if len(outs) == 1:
            out = dict(outs[0])
            zeros = z.new_zeros(len(z))
            out['unc'] = zeros
            out['unc_p'] = zeros
            out['unc_tau'] = zeros
            return out
        lands = torch.stack([o['landing'] for o in outs], 0)
        taus = torch.stack([o['tau'] for o in outs], 0)
        ps = torch.sigmoid(torch.stack([o['p_logit'] for o in outs], 0))
        landing = lands.mean(0)
        p_mean = ps.mean(0).clamp(1e-6, 1.0 - 1e-6)
        unc = (lands - landing[None]).pow(2).sum(-1).mean(0).sqrt()
        return {
            'landings': torch.cat([o['landings'] for o in outs], 1),
            'mode_logits': torch.cat([F.log_softmax(o['mode_logits'], -1) for o in outs], -1),
            'landing': landing,
            'tau': taus.mean(0),
            'p_logit': torch.logit(p_mean),
            'unc': unc,
            'unc_p': ps.std(0, unbiased=False),
            'unc_tau': taus.std(0, unbiased=False),
        }

    def _calibrated(self, out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out['p_logit'] = out['p_logit'] * self.logit_scale + self.logit_bias - self.unc_alpha * out['unc']
        return out

    def forward(self, z: torch.Tensor, c: torch.Tensor, chunk: int = 16384) -> dict[str, torch.Tensor]:
        N = len(z)
        if N > chunk and not torch.is_grad_enabled():
            first = self._calibrated(self._raw_forward(z[:chunk], c[:chunk]))
            out = {k: v.new_empty((N, *v.shape[1:])) for k, v in first.items()}
            for k, v in first.items():
                out[k][:chunk] = v
            del first
            for i in range(chunk, N, chunk):
                sub = self._calibrated(self._raw_forward(z[i:i + chunk], c[i:i + chunk]))
                for k, v in sub.items():
                    out[k][i:i + chunk] = v
            return out
        return self._calibrated(self._raw_forward(z, c))

    def fit_calibration(self, z: torch.Tensor, c: torch.Tensor, y: torch.Tensor,
                        batch: int = 4096, steps: int = 300, lr: float = 0.05, *,
                        fit_uncertainty: bool = True) -> dict[str, float]:
        """Fit temperature, bias, and nonnegative epistemic shrinkage alpha on held-out hops."""
        raw_logits, uncs = [], []
        with torch.no_grad():
            for i in range(0, len(z), batch):
                raw = self._raw_forward(z[i:i + batch], c[i:i + batch])
                raw_logits.append(raw['p_logit'].detach())
                uncs.append(raw['unc'].detach())
        logits = torch.cat(raw_logits)
        unc = torch.cat(uncs)
        target = y.float().to(logits.device)
        dev = logits.device
        log_scale = torch.zeros((), device=dev, requires_grad=True)
        bias = torch.zeros((), device=dev, requires_grad=True)
        raw_alpha = torch.full((), -3.0, device=dev, requires_grad=True)
        opt = torch.optim.Adam([log_scale, bias, raw_alpha], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            cal_logit = logits * log_scale.exp() + bias
            if fit_uncertainty:
                cal_logit = cal_logit - F.softplus(raw_alpha) * unc
            loss = F.binary_cross_entropy_with_logits(cal_logit, target) + 1e-4 * (log_scale.pow(2) + bias.pow(2))
            loss.backward()
            opt.step()
        with torch.no_grad():
            self.logit_scale.copy_(log_scale.exp().detach())
            self.logit_bias.copy_(bias.detach())
            self.unc_alpha.copy_(F.softplus(raw_alpha).detach() if fit_uncertainty else 0.)
        return {
            'cal_scale': float(self.logit_scale),
            'cal_bias': float(self.logit_bias),
            'cal_alpha': float(self.unc_alpha),
        }


class ResidualOptionWrapper(nn.Module):
    """Lightweight residual delta over a frozen option model for online real-hop grounding."""

    def __init__(self, base: nn.Module, hidden: int = 256):
        super().__init__()
        self.base = base.eval()
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.latent_dim = base.latent_dim
        self.n_modes = getattr(base, 'n_modes', 1)
        self.trunk = nn.Sequential(
            nn.Linear(3 * self.latent_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden, self.latent_dim + 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def delta(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(torch.cat([z, c, c - z], dim=-1)))

    def forward(self, z: torch.Tensor, c: torch.Tensor, chunk: int = 16384) -> dict[str, torch.Tensor]:
        if len(z) > chunk and not torch.is_grad_enabled():
            first = self.forward(z[:chunk], c[:chunk], chunk=chunk)
            out = {k: v.new_empty((len(z), *v.shape[1:])) for k, v in first.items()}
            for k, v in first.items():
                out[k][:chunk] = v
            for i in range(chunk, len(z), chunk):
                sub = self.forward(z[i:i + chunk], c[i:i + chunk], chunk=chunk)
                for k, v in sub.items():
                    out[k][i:i + chunk] = v
            return out
        with torch.no_grad():
            out = dict(self.base(z, c))
        d = self.delta(z, c)
        dl, dt, dp = d[:, :self.latent_dim], d[:, self.latent_dim], d[:, self.latent_dim + 1]
        out['landing'] = out['landing'] + dl
        if 'landings' in out:
            out['landings'] = out['landings'] + dl[:, None]
        out['tau'] = (out['tau'] + dt).clamp(min=1.0)
        out['p_logit'] = out['p_logit'] + dp
        return out
