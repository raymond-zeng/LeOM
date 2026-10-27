"""Stage 2 labels: imagined hops of the controller inside the frozen model.

One hop: from a dataset history window, run pi closed-loop toward a command c
for at most T_max predictor steps. Record where it stopped, the first step at
which it came within eps of c (T_max if never), whether it got there, and the
summed uncertainty along the way. No environment is touched.
"""

from dataclasses import dataclass

import torch

from leom.data import LatentBuffer
from leom.lowlevel import LowLevel, Window

SOURCES = ('future', 'other', 'perturbed', 'local', 'planner')


@dataclass
class Hops:
    z0: torch.Tensor  # (B, D) start latent (newest frame of the window)
    command: torch.Tensor  # (B, D)
    landing: torch.Tensor  # (B, D) where the option terminated
    tau: torch.Tensor  # (B,) predictor steps, float
    success: torch.Tensor  # (B,) bool
    unc: torch.Tensor  # (B,) summed uncertainty
    source: torch.Tensor | None = None  # (B,) index into SOURCES

    def cat(self, other: 'Hops') -> 'Hops':
        f = lambda a, b: None if a is None else torch.cat([a, b])
        return Hops(*(f(getattr(self, k), getattr(other, k)) for k in self.__dataclass_fields__))

    def index(self, idx) -> 'Hops':
        return Hops(*(None if getattr(self, k) is None else getattr(self, k)[idx]
                      for k in self.__dataclass_fields__))

    def __len__(self):
        return len(self.z0)

    def to(self, device):
        return Hops(*(None if getattr(self, k) is None else getattr(self, k).to(device)
                      for k in self.__dataclass_fields__))


@torch.no_grad()
def imagine(lowlevel: LowLevel, controller, window: Window, command: torch.Tensor,
            T_max: int, eps: float, uncertainty=None):
    """Run the controller toward `command`; rows freeze once they arrive, so
    the landing is where the option terminated."""
    B, dev = command.size(0), command.device
    tau = torch.full((B,), float(T_max), device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    unc = torch.zeros(B, device=dev)
    landing = window.last.clone()
    w = window
    for t in range(T_max):
        if done.all():
            break
        live = ~done
        # finished rows keep stepping (cheaper than re-batching) but are ignored
        a = controller(w, command)
        if uncertainty is not None:
            unc += uncertainty(w.last, a) * live
        w = lowlevel.step(w, a)
        landing[live] = w.last[live]
        hit = live & ((w.last - command).norm(dim=-1) < eps)
        tau[hit] = t + 1
        done |= hit
    return landing, tau, done, unc


class CommandProposal:
    """Commands for stage 2: a latent 1..T_max blocks later in the same
    trajectory, a latent from another trajectory, a perturbed later latent, a
    perturbation of the start latent itself (short commands in every
    direction, including across obstacles the data never crosses), or a
    command the planner actually proposed (so the option model is trained
    where the search goes)."""

    DEFAULT_WEIGHTS = {'future': 0.4, 'other': 0.15, 'perturbed': 0.15,
                       'local': 0.2, 'planner': 0.1}

    def __init__(self, buffer: LatentBuffer, T_max: int, weights=None,
                 sigma: float = 0.5, sigma_local: float = 0.3,
                 planner_capacity: int = 200_000):
        self.buf = buffer
        self.T_max = T_max
        w = weights or self.DEFAULT_WEIGHTS
        self.weights = torch.tensor([w.get(s, 0.0) for s in SOURCES])
        self.sigma = sigma
        self.sigma_local = sigma_local
        self.std = buffer.latent_std()
        self.planner = torch.empty(0, buffer.latent_dim, device=buffer.device)
        self.capacity = planner_capacity

    def add_planner_commands(self, c: torch.Tensor):
        self.planner = torch.cat([self.planner, c.to(self.planner)])[-self.capacity:]

    def sample(self, start_rows: torch.Tensor, gen=None):
        B, dev = len(start_rows), start_rows.device
        w = self.weights.clone()
        if len(self.planner) == 0:
            w[SOURCES.index('planner')] = 0
        src = torch.multinomial(w / w.sum(), B, replacement=True, generator=gen).to(dev)
        k = torch.randint(1, self.T_max + 1, (B,), generator=gen).to(dev)
        c = self.buf.z[self.buf.future(start_rows, k)].clone()
        other = src == SOURCES.index('other')
        c[other] = self.buf.z[self.buf.random_rows(int(other.sum()), gen)]
        pert = src == SOURCES.index('perturbed')
        noise = torch.randn(int(pert.sum()), c.size(1), generator=gen).to(dev)
        c[pert] = c[pert] + self.sigma * self.std * noise
        loc = src == SOURCES.index('local')
        noise = torch.randn(int(loc.sum()), c.size(1), generator=gen).to(dev)
        c[loc] = self.buf.z[start_rows[loc]] + self.sigma_local * self.std * noise
        plan = src == SOURCES.index('planner')
        if plan.any():
            j = torch.randint(len(self.planner), (int(plan.sum()),), generator=gen).to(dev)
            c[plan] = self.planner[j]
        return c, src


class PairPool:
    """(start window, command) pairs from where the planner actually searched,
    collected by running the agent inside the frozen model
    (`planner.imagined_episodes`). Dataset starts never cover states only
    the agent reaches (pressed against an obstacle, after a failed hop), and
    the planner exploits the option model exactly there."""

    def __init__(self, capacity: int = 200_000):
        self.capacity = capacity
        self.z = self.a = self.c = None

    def __len__(self):
        return 0 if self.c is None else len(self.c)

    def add(self, window: Window, commands: torch.Tensor):
        """window rows (N, ...) with commands (N, K, D): every command of the
        plan is paired with the state it was planned from."""
        K = commands.size(1)
        w = window.repeat(K)
        c = commands.flatten(0, 1)
        if self.c is None:
            self.z, self.a, self.c = w.z, w.a, c
        else:
            n = self.capacity
            self.z = torch.cat([self.z, w.z])[-n:]
            self.a = torch.cat([self.a, w.a])[-n:]
            self.c = torch.cat([self.c, c])[-n:]

    def sample(self, b, gen=None):
        j = torch.randint(len(self), (b,), generator=gen).to(self.c.device)
        return Window(self.z[j], self.a[j]), self.c[j]


@torch.no_grad()
def generate_hops(lowlevel, controller, buffer: LatentBuffer, proposal: CommandProposal,
                  n: int, T_max: int, eps: float, uncertainty=None, batch: int = 1024,
                  gen=None, pairs: PairPool | None = None, pair_frac: float = 0.3) -> Hops:
    out = None
    for i in range(0, n, batch):
        b = min(batch, n - i)
        nb = int(b * pair_frac) if pairs is not None and len(pairs) else 0
        rows = buffer.sample_rows(b - nb, buffer.history, buffer.history - 1, gen)
        window, start = buffer.window(rows)
        c, src = proposal.sample(start, gen)
        if nb:
            pw, pc = pairs.sample(nb, gen)
            if pw.z.size(1) == window.z.size(1):
                window = Window(torch.cat([window.z, pw.z]), torch.cat([window.a, pw.a]))
                c = torch.cat([c, pc])
                src = torch.cat([src, torch.full((nb,), SOURCES.index('planner'), device=src.device)])
        land, tau, ok, unc = imagine(lowlevel, controller, window, c, T_max, eps, uncertainty)
        h = Hops(window.last, c, land, tau, ok, unc, src)
        out = h if out is None else out.cat(h)
    return out
