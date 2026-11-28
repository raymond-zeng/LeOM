"""Latent cache and sampling.

Stage 2 never retrains the encoder, so the dataset is encoded once
(`python -m leom.encode`) at full frame rate and everything downstream reads
latents. Row r holds the frame at step s of its episode and the raw env action
taken there. An action block at row r is actions r..r+frameskip-1, z-scored
and concatenated, exactly how LeWM's dataloader groups them (block k leaves
frame k).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from leom.lowlevel import Window

# Arrival radius eps = EPS_SCALE x the median latent move per block. On PushT
# oracle subgoals every 1-2 blocks (offset 50) reached 45/62% at 0.5x, 77/79%
# at 2x (pi alone 76%); at 0.5x a third of them were only left on timeout.
EPS_SCALE = 2.0


def encode_dataset(lowlevel, dataset, out_path, extra_keys=('state', 'proprio'),
                   max_episodes=None, chunk=256, log_every=100):
    """Encode every frame of a stable-worldmodel dataset reader.

    Writes z (N, D) fp16, raw action (N, a), episode (N,), step (N,), the
    action z-score stats, and any `extra_keys` columns (for probes and
    ground-truth distances). Action stats are fitted on all rows, as
    `column_normalizer` does for LeWM training.
    """
    n_ep = len(dataset.lengths)
    if max_episodes:
        n_ep = min(n_ep, max_episodes)
    zs, acts, eps, steps = [], [], [], []
    extras = {k: [] for k in extra_keys}
    for ep in range(n_ep):
        d = dataset.load_episode(ep)
        pix = d['pixels']
        z = lowlevel.encode(pix, chunk=chunk).half().cpu()
        T = z.size(0)
        zs.append(z)
        acts.append(torch.as_tensor(np.asarray(d['action']), dtype=torch.float32).reshape(T, -1))
        eps.append(torch.full((T,), ep, dtype=torch.int32))
        steps.append(torch.arange(T, dtype=torch.int32))
        for k in extra_keys:
            if k in d:
                extras[k].append(torch.as_tensor(np.asarray(d[k]), dtype=torch.float32).reshape(T, -1))
        del d, pix, z
        if log_every and (ep + 1) % log_every == 0:
            import gc
            gc.collect()
            print(f'[encode] {ep + 1}/{n_ep} episodes')
    action = torch.cat(acts)
    finite = action[torch.isfinite(action).all(-1)]
    out = {
        'z': torch.cat(zs),
        'action': action,
        'episode': torch.cat(eps),
        'step': torch.cat(steps),
        'action_mean': finite.mean(0),
        'action_std': finite.std(0).clamp(min=1e-8),
        'frameskip': lowlevel.frameskip,
        'history': lowlevel.history_size,
        'extras': {k: torch.cat(v) for k, v in extras.items() if v},
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_path)
    return out


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray


def episode_split(episodes: np.ndarray, frac: float = 1.0, val_frac: float = 0.05,
                  seed: int = 0) -> Split:
    """Hold out `val_frac` of episodes, then keep `frac` of the rest (the
    1 / 3 / 10 / 100% data sweep subsamples whole episodes)."""
    ids = np.unique(episodes)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(val_frac * len(ids)))) if len(ids) > 1 else 0
    val, train = ids[:n_val], ids[n_val:]
    train = train[:max(1, int(round(frac * len(train))))]
    return Split(np.sort(train), np.sort(val))


class LatentBuffer:
    """Cached latents on one device, sampled at block stride."""

    def __init__(self, z, action, episode, frameskip, history,
                 action_mean, action_std, extras=None, device='cpu'):
        dev = torch.device(device)
        self.z = z.float().to(dev)
        self.frameskip = int(frameskip)
        self.history = int(history)
        self.action_mean = action_mean.float().to(dev)
        self.action_std = action_std.float().to(dev)
        a = (action.float().to(dev) - self.action_mean) / self.action_std
        self.action = torch.nan_to_num(a, 0.0)
        self.episode = episode.long().to(dev)
        self.extras = {k: v.float().to(dev) for k, v in (extras or {}).items()}
        n = len(self.z)
        # first and one-past-last row of each row's episode
        change = torch.ones(n, dtype=torch.bool, device=dev)
        change[1:] = self.episode[1:] != self.episode[:-1]
        starts = torch.nonzero(change).squeeze(-1)
        ends = torch.cat([starts[1:], torch.tensor([n], device=dev)])
        seg = torch.cumsum(change.long(), 0) - 1
        self.ep_start, self.ep_end = starts[seg], ends[seg]
        self.device = dev

    @classmethod
    def load(cls, path, device='cpu', split='train', frac=1.0, val_frac=0.05, seed=0):
        d = torch.load(path, map_location='cpu', weights_only=False)
        keep = np.ones(len(d['z']), dtype=bool)
        if split != 'all':
            sp = episode_split(d['episode'].numpy(), frac, val_frac, seed)
            keep = np.isin(d['episode'].numpy(), getattr(sp, split))
        k = torch.from_numpy(keep)
        return cls(
            d['z'][k], d['action'][k], d['episode'][k], d['frameskip'],
            d['history'], d['action_mean'], d['action_std'],
            {n: v[k] for n, v in d.get('extras', {}).items()}, device,
        )

    def __len__(self):
        return len(self.z)

    @property
    def latent_dim(self):
        return self.z.size(1)

    @property
    def block_dim(self):
        return self.frameskip * self.action.size(1)

    def episodes(self):
        return torch.unique(self.episode)

    # --- indexing ---------------------------------------------------------

    def blocks(self, rows: torch.Tensor) -> torch.Tensor:
        """(B,) rows -> (B, frameskip * a) normalised action blocks; actions
        past the episode end are zero (the dataloader's nan_to_num)."""
        idx = rows[:, None] + torch.arange(self.frameskip, device=self.device)
        ok = idx < self.ep_end[rows][:, None]
        a = self.action[idx.clamp(max=len(self) - 1)] * ok[..., None]
        return a.flatten(1)

    def valid_rows(self, n_frames: int, n_blocks: int | None = None) -> torch.Tensor:
        """Rows r such that frames r, r+fs, ... (n_frames of them) and the
        block leaving each of the first `n_blocks` stay in the episode."""
        n_blocks = n_frames if n_blocks is None else n_blocks
        span = max((n_frames - 1) * self.frameskip + 1, n_blocks * self.frameskip)
        r = torch.arange(len(self), device=self.device)
        return r[r + span <= self.ep_end]

    def sample_rows(self, B, n_frames, n_blocks=None, gen=None):
        rows = self.valid_rows(n_frames, n_blocks)
        if not len(rows):
            raise ValueError(f'no episode is long enough for {n_frames} frames at stride {self.frameskip}')
        pick = torch.randint(len(rows), (B,), device='cpu', generator=gen)
        return rows[pick.to(self.device)]

    def seq(self, rows, L):
        """z (B, L, D) at block stride from `rows`, and a (B, L, A) with
        a[:, k] the block leaving frame k."""
        idx = rows[:, None] + self.frameskip * torch.arange(L, device=self.device)
        a = torch.stack([self.blocks(idx[:, k]) for k in range(L)], 1)
        return self.z[idx], a, idx

    def window(self, rows) -> tuple[Window, torch.Tensor]:
        """History window whose oldest frame is `rows`; returns the window and
        the row of its newest frame (the hop's start state)."""
        h = self.history
        z, a, idx = self.seq(rows, h)
        return Window(z, a[:, :h - 1]), idx[:, -1]

    def future(self, rows, k):
        """Row k blocks after `rows`, clipped to the episode's last frame."""
        return torch.minimum(rows + self.frameskip * k, self.ep_end[rows] - 1)

    def random_rows(self, B, gen=None):
        return torch.randint(len(self), (B,), generator=gen).to(self.device)

    def latent_std(self) -> torch.Tensor:
        return self.z.std(0)

    def consecutive_gap(self, q: float = 0.5, n: int = 20000) -> float:
        """Quantile of ||z_{t+fs} - z_t||: the scale for eps."""
        rows = self.sample_rows(n, 2, 0)
        gap = (self.z[rows + self.frameskip] - self.z[rows]).norm(dim=-1)
        return float(gap.quantile(q))

    def random_gap(self, q: float = 0.5, n: int = 20000) -> float:
        """Quantile of ||z_a - z_b|| across random dataset rows."""
        a = self.random_rows(n)
        b = self.random_rows(n)
        return float((self.z[a] - self.z[b]).norm(dim=-1).quantile(q))

    def default_eps(self, scale: float = EPS_SCALE, max_rand_frac: float = 0.55) -> float:
        """Arrival radius: scale x median block gap, capped below random-pair saturation."""
        raw = scale * self.consecutive_gap(0.5)
        if max_rand_frac <= 0.0:
            return raw
        return min(raw, max_rand_frac * self.random_gap(0.5))
