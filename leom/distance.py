"""The distance ladder and the published must-beat cost.

Rung 1  l2 in the low-level latent                        cost 'l2'
Rung 2  CTWM commute-time latent                          retrained encoder: run CTWM's code
Rung 3  Hilbert distance, expectile TD (Park et al.)      cost 'hilbert'
Rung 4  data-time quasimetric: QRL on recorded steps      cost 'qrl'
Rung 5  controller-time d_H: QRL over imagined hops       cost 'dH'
Beside: NGC's training-free kNN-graph geodesic            cost 'ngc'

Rungs 4 and 5 share the head class and the objective; they differ only in
whose transitions define the local constraint, the demonstrator's or pi's.
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from leom.hops import Hops
from leom.losses import hilbert_loss, qrl_loss, smdp_td_loss


def push_pairs(buffer, B, same_traj_frac=0.5, gen=None):
    """Push-up pairs: across trajectories, and within the same trajectory
    (Gulati & Nemenman) so episode-constant features are no shortcut."""
    n_same = int(B * same_traj_frac)
    a = buffer.random_rows(B, gen)
    b = buffer.random_rows(B, gen)
    if n_same:
        r = a[:n_same]
        span = (buffer.ep_end[r] - buffer.ep_start[r]).float()
        u = torch.rand(n_same, generator=gen).to(r.device)
        b[:n_same] = buffer.ep_start[r] + (u * span).long()
    return buffer.z[a], buffer.z[b]


def data_qrl_step(head, dual, buffer, B, gen=None, same_traj_frac=0.5, **qrl_kw):
    """Rung 4: d(z_t, z_{t+1}) <= 1 block on recorded transitions."""
    rows = buffer.sample_rows(B, 2, 0, gen)
    z, z1 = buffer.z[rows], buffer.z[rows + buffer.frameskip]
    fa, fb = push_pairs(buffer, B, same_traj_frac, gen)
    return qrl_loss(head(z, z1), torch.ones(B, device=z.device), head(fa, fb), dual, **qrl_kw)


def hop_qrl_step(head, dual, hops: Hops, buffer, gen=None, same_traj_frac=0.5,
                 chained: Hops | None = None, **qrl_kw):
    """Rung 5, d_H: controller-time over imagined hops (PR #1 loss).

    Pull-down: every hop gives d_H(z0, landing) <= tau, since pi got there in
    tau steps whether or not it hit the command (tau = T_max on a timeout).
    A reached command, within eps of the landing, also gives
    d_H(z0, command) <= tau. Chained hops optionally add d_H(z0, landing_K) <= sum(tau_k).
    Push-up: random buffer pairs plus the commands pi did not reach.
    """
    ok = hops.success
    d_local = torch.cat([head(hops.z0, hops.landing), head(hops.z0[ok], hops.command[ok])])
    cost = torch.cat([hops.tau, hops.tau[ok]])
    if chained is not None:
        d_local = torch.cat([d_local, head(chained.z0, chained.landing)])
        cost = torch.cat([cost, chained.tau])
    fa, fb = push_pairs(buffer, len(hops), same_traj_frac, gen)
    far = torch.cat([head(fa, fb), head(hops.z0[~ok], hops.command[~ok])])
    return qrl_loss(d_local, cost, far, dual, **qrl_kw)


def hop_smdp_td_step(head, target_head, hops: Hops, buffer, eps: float, gen=None,
                     chained: Hops | None = None, expectile: float = 0.8,
                     gamma: float = 0.99, p_land: float = 0.20, p_cmd: float = 0.15,
                     p_future: float = 0.25, future_p: float = 0.05):
    """Rung 5 (SMDP Expectile-TD): directed controller-time Bellman backup on
    `QuasimetricHead` (or `ResidualQuasimetricHead`) over imagined hops.

    Goals mix four sources:
      - `p_land`: hindsight landing (or reached command) with is_goal=True,
        anchoring 1-hop duration d_H(z0, landing) -> (1 - gamma^tau)/(1 - gamma).
      - `p_cmd`: the hop's own command (including unreached commands, backed up
        via multi-hop TD rather than falsely pushed to margin=200).
      - `p_future`: geometric same-trajectory future goals (k ~ Geom(future_p),
        just like HilbertTrainer) for hops with `start_row >= 0`, giving dense
        mid- and long-range on-trajectory supervision so d_H does not compress
        far distances.
      - remaining `1 - p_land - p_cmd - p_future`: random buffer states for
        global multi-hop coverage (including unreachable / backward goals -> 1/(1-gamma)).
    """
    z0, cmd, land, tau, ok = hops.z0, hops.command, hops.landing, hops.tau, hops.success
    srow = hops.start_row
    if chained is not None and len(chained) > 0:
        z0 = torch.cat([z0, chained.z0])
        cmd = torch.cat([cmd, chained.command])
        land = torch.cat([land, chained.landing])
        tau = torch.cat([tau, chained.tau])
        ok = torch.cat([ok, chained.success])
        if srow is not None and chained.start_row is not None:
            srow = torch.cat([srow, chained.start_row])
        elif srow is not None:
            srow = torch.cat([srow, torch.full((len(chained),), -1, dtype=srow.dtype, device=srow.device)])

    B, dev = len(z0), z0.device
    g_dev = gen.device if gen is not None else dev
    u = torch.rand(B, generator=gen, device=g_dev).to(dev)

    # Default: random buffer goals
    g = buffer.z[buffer.random_rows(B, gen)]
    is_goal = (land - g).norm(dim=-1) < eps

    # Trajectory-future goals (when hop start_row is known on buffer)
    if p_future > 0.0 and srow is not None:
        m_fut = (u >= p_land + p_cmd) & (u < p_land + p_cmd + p_future) & (srow >= 0)
        if m_fut.any():
            idx_f = m_fut.nonzero().squeeze(-1)
            k_fut = torch.distributions.Geometric(probs=torch.tensor(future_p)).sample((len(idx_f),)).long().to(dev) + 1
            f_rows = buffer.future(srow[idx_f], k_fut)
            g_fut = buffer.z[f_rows]
            g = g.clone()
            g[idx_f] = g_fut
            is_goal = is_goal.clone()
            is_goal[idx_f] = (land[idx_f] - g_fut).norm(dim=-1) < eps

    # Command goals (ok commands arrived within eps -> is_goal=True; ~ok backed up)
    m_cmd = (u >= p_land) & (u < p_land + p_cmd)
    if m_cmd.any():
        g = torch.where(m_cmd[:, None], cmd, g)
        is_goal = torch.where(m_cmd, ok | ((land - cmd).norm(dim=-1) < eps), is_goal)

    # Hindsight landing goals (only for hops that actually moved, avoiding z0 == land)
    moved = (land - z0).norm(dim=-1) > 1e-3
    m_land = (u < p_land) & moved
    if m_land.any():
        use_cmd = (torch.rand(B, generator=gen, device=g_dev).to(dev) < 0.5) & ok
        h_goal = torch.where(use_cmd[:, None], cmd, land)
        g = torch.where(m_land[:, None], h_goal, g)
        is_goal = torch.where(m_land, torch.ones_like(is_goal), is_goal)

    return smdp_td_loss(head, target_head, z0, land, tau, g, is_goal,
                        expectile=expectile, gamma=gamma)


def hop_model_bellman_step(head, target_head, om, hops: Hops, buffer, eps: float,
                           proposer=None, gen=None, gamma: float = 0.99,
                           n_cands: int = 16, fail_penalty: float = 1.0,
                           softmin_temp: float = 0.0, expectile: float = 0.5,
                           res_l2: float = 1e-3, p_future: float = 0.40,
                           p_land: float = 0.15, future_p: float = 0.05):
    """Model-based SMDP Bellman optimality backup through the frozen option model O(z, c).

    Eliminates the off-policy random-hop bias of `hop_smdp_td_step`: for each `(z0, g)` anchor
    pair, samples `n_cands` goal-directed options `c_i` (goal + proposer/interpolated/pool
    waypoints), queries `om(z0, c_i)` to predict `(landing_i, tau_i, p_i)`, and backs up
    min_i [ (1 - gamma^tau_i)/(1 - gamma) - fail_penalty * log(p_i) + gamma^tau_i * I_not_goal * d_H(land_i, g) ].
    """
    z0, cmd, land, ok = hops.z0, hops.command, hops.landing, hops.success
    srow = hops.start_row
    B, D = z0.shape
    dev = z0.device
    g_dev = gen.device if gen is not None else dev
    u = torch.rand(B, generator=gen, device=g_dev).to(dev)

    g = buffer.z[buffer.random_rows(B, gen)]
    if p_future > 0.0 and srow is not None:
        m_fut = (u < p_future) & (srow >= 0)
        if m_fut.any():
            idx_f = m_fut.nonzero().squeeze(-1)
            k_fut = torch.distributions.Geometric(probs=torch.tensor(future_p)).sample((len(idx_f),)).long().to(dev) + 1
            f_rows = buffer.future(srow[idx_f], k_fut)
            g = g.clone()
            g[idx_f] = buffer.z[f_rows]

    moved = (land - z0).norm(dim=-1) > 1e-3
    m_land = (u >= p_future) & (u < p_future + p_land) & moved
    if m_land.any():
        use_cmd = (torch.rand(B, generator=gen, device=g_dev).to(dev) < 0.5) & ok
        h_goal = torch.where(use_cmd[:, None], cmd, land)
        g = torch.where(m_land[:, None], h_goal, g)

    M = max(2, int(n_cands))
    std = buffer.latent_std().clamp(min=1e-3)
    with torch.no_grad():
        parts = [g[:, None], cmd[:, None]]  # direct goal + on-policy pool command
        n_rem = M - 2
        if n_rem > 0:
            if proposer is not None:
                z_rep = z0[:, None].expand(B, n_rem, D).reshape(B * n_rem, D)
                g_rep = g[:, None].expand(B, n_rem, D).reshape(B * n_rem, D)
                k = torch.randint(1, proposer.k_max + 1, (B * n_rem,), generator=gen, device=g_dev).to(dev)
                if hasattr(proposer, 'sample'):
                    c_prop = proposer.sample(z_rep, g_rep, k)
                else:
                    c_prop = proposer(z_rep, g_rep, k)
                parts.append(c_prop.view(B, n_rem, D))
            else:
                alphas = torch.linspace(0.15, 0.85, n_rem, device=dev).view(1, n_rem, 1)
                c_interp = z0[:, None] + alphas * (g - z0)[:, None]
                noise = torch.randn((B, n_rem, D), generator=gen, device=g_dev).to(dev) * (0.15 * std)
                parts.append(c_interp + noise)
        cands = torch.cat(parts, dim=1)  # (B, M, D)
        z_flat = z0[:, None].expand(B, M, D).reshape(B * M, D)
        g_flat = g[:, None].expand(B, M, D).reshape(B * M, D)
        c_flat = cands.reshape(B * M, D)
        out = om(z_flat, c_flat)
        land_i = out['landing']
        tau_i = out['tau'].clamp(min=1.0)
        p_i = torch.sigmoid(out['p_logit']).clamp(min=1e-4)
        g_tau = gamma ** tau_i
        step_cost = (1.0 - g_tau) / (1.0 - gamma)
        if fail_penalty > 0.0:
            step_cost = step_cost - fail_penalty * torch.log(p_i)
        is_goal = (land_i - g_flat).norm(dim=-1) < eps
        v_next = target_head(land_i, g_flat)
        cand_d = (step_cost + g_tau * (1.0 - is_goal.float()) * v_next).view(B, M)
        if softmin_temp > 0.0:
            target_d = -softmin_temp * torch.logsumexp(-cand_d / softmin_temp, dim=1)
        else:
            target_d = cand_d.min(dim=1).values
        already = (z0 - g).norm(dim=-1) < eps
        max_d = 0.99 / (1.0 - gamma)
        target_d = torch.where(already, torch.zeros_like(target_d), target_d).clamp(0.0, max_d)

    pred_d = head(z0, g)
    if expectile != 0.5:
        adv = (-target_d) - (-pred_d)
        w = torch.where(adv > 0, expectile, 1.0 - expectile)
        loss = (w * adv.square()).mean()
    else:
        loss = F.smooth_l1_loss(pred_d, target_d, beta=2.0)

    res_norm = 0.0
    if res_l2 > 0.0 and hasattr(head, 'delta'):
        d_res = head.delta(z0, g)
        a_err = F.softplus(head.raw_base_scale) - 1.0
        loss = loss + res_l2 * (d_res.pow(2).mean() + a_err.pow(2))
        res_norm = float(d_res.abs().mean().item())

    stats = {
        'td_loss': float(loss.item()),
        'd_mean': float(pred_d.mean().item()),
        'd_target': float(target_d.mean().item()),
    }
    if res_l2 > 0.0 and hasattr(head, 'delta'):
        stats['res_mean'] = res_norm
    return loss, stats


class HilbertTrainer:
    def __init__(self, head, tau_ema=0.005, expectile=0.95, gamma=0.99, p_random_goal=0.3):
        self.head = head
        self.target = copy.deepcopy(head).requires_grad_(False)
        self.tau_ema, self.expectile, self.gamma = tau_ema, expectile, gamma
        self.p_random_goal = p_random_goal

    def loss(self, buffer, B, gen=None):
        rows = buffer.sample_rows(B, 2, 0, gen)
        z, z1 = buffer.z[rows], buffer.z[rows + buffer.frameskip]
        k = torch.distributions.Geometric(probs=torch.tensor(0.05)).sample((B,)).long() + 1
        g_rows = buffer.future(rows, k.to(rows.device))
        rnd = torch.rand(B, generator=gen).to(rows.device) < self.p_random_goal
        g_rows = torch.where(rnd, buffer.random_rows(B, gen), g_rows)
        is_goal = g_rows == rows + buffer.frameskip
        return hilbert_loss(self.head, self.target, z, z1, buffer.z[g_rows], is_goal,
                            self.expectile, self.gamma)

    @torch.no_grad()
    def update_target(self):
        for p, q in zip(self.head.parameters(), self.target.parameters()):
            q.lerp_(p, self.tau_ema)


class NGC:
    """Training-free cost (NGC): shortest paths on a k-nearest-neighbour graph
    of training latents, entered and left through each query's nearest
    nodes. If d_H cannot beat it, the learned head is not paying its way."""

    def __init__(self, buffer, n_nodes=20000, k=10, seed=0):
        from scipy.sparse import csr_matrix

        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(buffer), generator=g)[:n_nodes]
        self.nodes = buffer.z[idx.to(buffer.device)]
        self.k = k
        d = torch.cdist(self.nodes, self.nodes)
        d.fill_diagonal_(float('inf'))
        w, nb = d.topk(k, largest=False)
        rows = np.repeat(np.arange(len(self.nodes)), k)
        w, nb = w.cpu().numpy().ravel(), nb.cpu().numpy().ravel()
        m = csr_matrix((w, (rows, nb)), shape=(len(self.nodes),) * 2)
        self.graph = m.maximum(m.T)  # symmetric kNN graph
        self._cache = {}

    def _to_goal(self, g: torch.Tensor) -> torch.Tensor:
        """(B, D) goals -> (B, M) graph distance from every node to each goal."""
        from scipy.sparse.csgraph import dijkstra

        key = (g.shape, float(g.sum()), float(g.abs().sum()))
        if key in self._cache:
            return self._cache[key]
        dg, ng = torch.cdist(g, self.nodes).min(-1)
        sp = dijkstra(self.graph, directed=False, indices=ng.cpu().numpy())
        out = torch.as_tensor(sp, dtype=torch.float32, device=g.device) + dg[:, None]
        self._cache = {key: out}
        return out

    @torch.no_grad()
    def __call__(self, z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """z: (N, D) with g: (N, D); rows sharing a goal share the Dijkstra."""
        ug, inv = torch.unique(g, dim=0, return_inverse=True)
        to_goal = self._to_goal(ug)  # (U, M)
        dz, nz = torch.cdist(z, self.nodes).topk(self.k, largest=False)
        return (dz + to_goal[inv[:, None], nz]).min(-1).values


def make_cost(name: str, heads: dict | None = None, buffer=None, gamma: float = 0.99):
    """cost(z, g) -> (N,) for the ladder rung `name`."""
    heads = heads or {}
    if name == 'l2':
        return lambda z, g: (z - g).norm(dim=-1)
    if name in ('qrl', 'hilbert'):
        head = heads[name]
        return lambda z, g: head(z, g)
    if name == 'dH':
        head = heads['dH']
        def dH_batched(z, g, chunk=32768):
            if len(z) <= chunk:
                return head(z, g)
            return torch.cat([head(z[i:i + chunk], g[i:i + chunk]) for i in range(0, len(z), chunk)])
        return dH_batched
    if name in ('dH_linear', 'dH_undiscounted'):
        base = make_cost('dH', heads)
        log_gamma = np.log(gamma)
        return lambda z, g: torch.log((1.0 - (1.0 - gamma) * base(z, g)).clamp(min=1e-4)) / log_gamma
    if name in ('hilbert_linear', 'hilbert_undiscounted'):
        head = heads['hilbert']
        log_gamma = np.log(gamma)
        return lambda z, g: torch.log((1.0 - (1.0 - gamma) * head(z, g)).clamp(min=1e-4)) / log_gamma
    if name == 'ngc':
        return NGC(buffer)
    raise ValueError(f'unknown cost {name!r} (rung 2, CTWM, needs its own encoder)')
