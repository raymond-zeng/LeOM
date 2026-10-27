"""A laptop-sized world with ground truth, for validating the machinery.

A point in the unit square, latent = position, one predictor step = one
move of up to `speed` per axis. A wall at x = 0.5 has a one-way door
(left -> right only, y in [0.4, 0.6]); an optional teleporter makes landings
bimodal. The world model is exact, so failures are the controller's:

* pi is greedy (straight at the command), so it stalls on the wall whenever
  the command is across it and not in line with the door. Unreachable
  commands exist by construction, the case Claim A is about.
* The demonstrator routes through the door with detours, so data time and
  controller time differ.
* Right -> left is impossible for anyone: true distance is infinite and
  d_H should be large in that direction only.
"""

from collections import deque

import numpy as np
import torch

from leom.data import LatentBuffer
from leom.lowlevel import LowLevel

WALL, DOOR = 0.5, (0.4, 0.6)
TP_IN, TP_OUT, TP_R = (0.25, 0.85), (0.8, 0.15), 0.06


class ToyWorld(LowLevel):
    history_size = 1
    latent_dim = 2
    action_dim = 2
    frameskip = 1

    def __init__(self, speed=0.05, teleport=False, seed=0):
        super().__init__()
        self.speed = speed
        self.teleport = teleport
        self.gen = torch.Generator().manual_seed(seed)

    def move(self, p, a):
        q = (p + self.speed * a.clamp(-1, 1)).clamp(0, 1)
        left_to_right = (p[:, 0] < WALL) & (q[:, 0] >= WALL)
        in_door = (q[:, 1] >= DOOR[0]) & (q[:, 1] <= DOOR[1])
        q[:, 0] = torch.where(left_to_right & ~in_door, WALL - 1e-3, q[:, 0])
        right_to_left = (p[:, 0] >= WALL) & (q[:, 0] < WALL)
        q[:, 0] = torch.where(right_to_left, WALL, q[:, 0])
        if self.teleport:
            hit = (q - torch.tensor(TP_IN)).norm(dim=-1) < TP_R
            jump = hit & (torch.rand(len(q), generator=self.gen) < 0.5).to(q.device)
            q[jump] = torch.tensor(TP_OUT, device=q.device)
        return q

    def next(self, window, a_block):
        self.calls += len(a_block)
        return self.move(window.last, a_block)


def greedy(speed=0.05):
    """pi: straight at the command, no knowledge of walls."""
    def ctrl(window, command):
        return ((command - window.last) / speed).clamp(-1, 1)
    return ctrl


def expert_episode(world: ToyWorld, rng: np.random.Generator, T=40):
    """Random goal-reaching with a detour waypoint; crosses left -> right
    through the door, never asks for the impossible direction."""
    p = rng.uniform(0.02, 0.98, 2)
    goal = rng.uniform(0.02, 0.98, 2)
    if p[0] >= WALL:
        goal[0] = rng.uniform(WALL + 0.02, 0.98)
    ways = []
    if rng.random() < 0.5:
        ways.append(rng.uniform(0.02, 0.98, 2))
        if p[0] >= WALL:
            ways[-1][0] = rng.uniform(WALL + 0.02, 0.98)
    if p[0] < WALL <= goal[0] or (ways and p[0] < WALL <= ways[0][0]):
        ways = [w for w in ways if w[0] < WALL] + [np.array([WALL - 0.03, 0.5]),
                                                  np.array([WALL + 0.03, 0.5])]
    ways.append(goal)
    ps, acts = [], []
    for _ in range(T):
        while len(ways) > 1 and np.linalg.norm(ways[0] - p) < 0.03:
            ways.pop(0)
        a = np.clip((ways[0] - p) / world.speed, -1, 1) + rng.normal(0, 0.3, 2)
        a = np.clip(a, -1, 1)
        ps.append(p.copy())
        acts.append(a)
        p = world.move(torch.tensor(p[None], dtype=torch.float32),
                       torch.tensor(a[None], dtype=torch.float32))[0].double().numpy()
    return np.array(ps), np.array(acts)


def make_buffer(world, n_episodes=300, T=40, seed=0, device='cpu') -> LatentBuffer:
    rng = np.random.default_rng(seed)
    zs, acts, eps = [], [], []
    for e in range(n_episodes):
        p, a = expert_episode(world, rng, T)
        zs.append(torch.tensor(p, dtype=torch.float32))
        acts.append(torch.tensor(a, dtype=torch.float32))
        eps.append(torch.full((T,), e))
    return LatentBuffer(
        torch.cat(zs), torch.cat(acts), torch.cat(eps), frameskip=1, history=1,
        action_mean=torch.zeros(2), action_std=torch.ones(2),
        extras={'state': torch.cat(zs)}, device=device,
    )


class GridBFS:
    """Shortest number of moves on a grid of the world's dynamics (8
    directions + stay), for ground-truth distances. inf when unreachable."""

    def __init__(self, world: ToyWorld, res=0.025):
        # cell centres; the wall x = 0.5 is a cell boundary, so a point pinned
        # at 0.499 maps to the left side and one at 0.5 to the right
        n = int(round(1 / res))
        self.n, self.res = n, res
        xs = (torch.arange(n) + 0.5) * res
        pts = torch.stack(torch.meshgrid(xs, xs, indexing='ij'), -1).view(-1, 2)
        dirs = torch.tensor([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=torch.float32)
        tele = world.teleport
        world.teleport = False
        nxt = [self.cell(world.move(pts, d.expand(len(pts), 2))) for d in dirs]
        world.teleport = tele
        self.adj = torch.stack(nxt, 1).numpy()  # (cells, 9)

    def cell(self, p):
        ij = (p / self.res).floor().long().clamp(0, self.n - 1)
        return ij[:, 0] * self.n + ij[:, 1]

    def from_cell(self, s):
        dist = np.full(len(self.adj), np.inf)
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if dist[v] == np.inf:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    def distances(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """(A, D) starts, (A, C, D) targets -> (A, C) moves."""
        ca, cb = self.cell(a), self.cell(b.reshape(-1, 2)).view(b.shape[:2])
        rows = [torch.tensor(self.from_cell(int(s)))[cb[i]] for i, s in enumerate(ca)]
        return torch.stack(rows).float()


def crossing_tasks(n, seed=0):
    """Starts left of the wall, goals right of it, both in the same band away
    from the door's rows, so pi aimed at the goal stalls against the wall
    (sliding along it never reaches the door) and a detour is required."""
    rng = np.random.default_rng(seed)
    low = rng.random(n) < 0.5
    band = lambda: np.where(low, rng.uniform(0.05, 0.25, n), rng.uniform(0.75, 0.95, n))
    start = np.stack([rng.uniform(0.1, 0.4, n), band()], 1)
    goal = np.stack([rng.uniform(0.6, 0.9, n), band()], 1)
    return torch.tensor(start, dtype=torch.float32), torch.tensor(goal, dtype=torch.float32)


@torch.no_grad()
def run_episodes(world, agent, start, goal, budget=60, eps=0.03):
    from leom.lowlevel import Window

    B = len(start)
    agent.reset(B, start.device)
    w = Window.single(start.clone(), world.action_dim)
    done = torch.zeros(B, dtype=torch.bool)
    steps = torch.full((B,), budget)
    for t in range(budget):
        a = agent.act(w, goal)
        w = world.step(w, a)
        hit = ~done & ((w.last - goal).norm(dim=-1) < eps)
        steps[hit] = t + 1
        done |= hit
        if done.all():
            break
    return done.float().mean().item(), steps.float().mean().item()
