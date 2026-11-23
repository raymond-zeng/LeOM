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

from leom.hops import Hops
from leom.losses import hilbert_loss, qrl_loss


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
    """Rung 5, d_H: controller-time over imagined hops (and optional chained hops).

    Pull-down:
      - Actual landing: d_H(z0, landing) <= tau (no eps-teleport slack to command).
      - Chained hops: d_H(z0, landing_K) <= sum(tau_k) on multi-hop chains.
      - 1-step data transitions: d_H(z_t, z_{t+1}) <= 1 block from buffer to anchor the metric.
    Push-up:
      - Random buffer pairs (across and within trajectory) pushed toward margin.
    Lower bound:
      - Timed-out commands: d_H(z0, command) >= T_max via hinge loss (no push-to-200).
    """
    ok = hops.success
    # 1. Pull down only to where pi actually landed (eliminates eps-radius teleport slack)
    d_local = head(hops.z0, hops.landing)
    cost = hops.tau

    # 2. Chained hops pull-down
    if chained is not None:
        d_chain = head(chained.z0, chained.landing)
        cost_chain = chained.tau
        d_local = torch.cat([d_local, d_chain])
        cost = torch.cat([cost, cost_chain])

    # 3. 1-step data transitions to anchor the unit distance
    if buffer is not None and hasattr(buffer, 'sample_rows') and hasattr(buffer, 'frameskip'):
        b_step = min(len(hops), 512)
        s_rows = buffer.sample_rows(b_step, 2, 0, gen)
        d_step = head(buffer.z[s_rows], buffer.z[s_rows + buffer.frameskip])
        cost_step = torch.ones(b_step, device=hops.z0.device)
        d_local = torch.cat([d_local, d_step])
        cost = torch.cat([cost, cost_step])

    # 4. Push-up on random pairs only (do NOT push failed single hops to margin=200)
    fa, fb = push_pairs(buffer, len(hops), same_traj_frac, gen)
    far = head(fa, fb)

    # 5. Lower-bound hinge for timed-out hops: d_H(z0, c) >= T_max
    d_lower, cost_lower = None, None
    if (~ok).any():
        d_lower = head(hops.z0[~ok], hops.command[~ok])
        cost_lower = hops.tau[~ok]

    return qrl_loss(d_local, cost, far, dual, d_lower=d_lower, cost_lower=cost_lower, **qrl_kw)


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


def make_cost(name: str, heads: dict | None = None, buffer=None):
    """cost(z, g) -> (N,) for the ladder rung `name`."""
    heads = heads or {}
    if name == 'l2':
        return lambda z, g: (z - g).norm(dim=-1)
    if name in ('qrl', 'hilbert', 'dH'):
        head = heads[name]
        return lambda z, g: head(z, g)
    if name in ('hilbert_linear', 'hilbert_undiscounted'):
        head = heads['hilbert']
        gamma = 0.99
        log_gamma = np.log(gamma)
        return lambda z, g: torch.log((1.0 - (1.0 - gamma) * head(z, g)).clamp(min=1e-4)) / log_gamma
    if name == 'ngc':
        return NGC(buffer)
    raise ValueError(f'unknown cost {name!r} (rung 2, CTWM, needs its own encoder)')
