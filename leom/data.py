"""Latent cache and sampling.

Stage 2 never retrains the encoder, so the dataset is encoded once
(`python -m leom.encode`) at full frame rate and everything downstream reads
latents. Row r holds the frame at step s of its episode and the raw env action
taken there. An action block at row r is actions r..r+frameskip-1, z-scored
and concatenated, exactly how LeWM's dataloader groups them (block k leaves
frame k).
"""

import hashlib
import json
import warnings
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
                   max_episodes=None, chunk=256, log_every=100, *, manifest=None,
                   backbone_exposure='unknown', train_normalization=False):
    """Encode every frame of a stable-worldmodel dataset reader.

    Writes z (N, D) fp16, raw action (N, a), episode (N,), step (N,), the
    action z-score stats, and any `extra_keys` columns (for probes and
    ground-truth distances). Legacy caches retain their original full-cache normalization.
    """
    n_ep = len(dataset.lengths)
    if max_episodes:
        n_ep = min(n_ep, max_episodes)
    m = read_manifest(manifest) if manifest is not None else None
    ids = np.arange(n_ep)
    if m:
        ids, mask = dataset_partition(dataset, m)
    if train_normalization or backbone_exposure == 'train_only':
        if not m:
            raise ValueError('train-only normalization requires a manifest')
        stats = train_action_stats(dataset, mask)
    else:
        stats = None
    zs, acts, eps, steps = [], [], [], []
    extras = {k: [] for k in extra_keys}
    for ep in range(n_ep):
        d = dataset.load_episode(ep)
        pix = d['pixels']
        z = lowlevel.encode(pix, chunk=chunk).half().cpu()
        T = z.size(0)
        zs.append(z)
        acts.append(torch.as_tensor(np.asarray(d['action']), dtype=torch.float32).reshape(T, -1))
        eps.append(torch.full((T,), int(ids[ep]), dtype=torch.int64))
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
        'split_sha256': m['split_sha256'] if m else None,
        'backbone_exposure': backbone_exposure,
        'normalization_provenance': 'manifest_train_rows' if stats else 'all_cached_rows',
        'partial_cache': n_ep < len(dataset.lengths),
        'action_mean': stats[0] if stats else finite.mean(0),
        'action_std': stats[1] if stats else finite.std(0).clamp(min=1e-8),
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


def episode_columns(dataset):
    names = set(dataset.column_names) | set(getattr(dataset, '_schema_names', ()))
    key = 'episode_idx' if 'episode_idx' in names else 'ep_idx'
    return tuple(np.asarray(dataset.get_col_data(k)).reshape(-1) for k in (key, 'step_idx'))


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def build_manifest(episodes, steps, task, dataset_id, revision, split_seed=0, frac=1., val_frac=.05, *, cal_count=0):
    ep, step = np.asarray(episodes), np.asarray(steps)
    if ep.ndim != 1 or ep.shape != step.shape or any(x.dtype.kind not in 'iu' for x in (ep, step)):
        raise ValueError('expected aligned integer episode and step vectors')
    ids, inv, counts = np.unique(ep, return_inverse=True, return_counts=True)
    if len(ids) < 2 or not revision or not 0 < frac <= 1 or not 0 < val_frac < 1:
        raise ValueError('need a revision, valid fractions and at least two episodes')
    last = np.full(len(ids), -1, dtype=np.int64)
    np.maximum.at(last, inv, step)
    sp = episode_split(ids, frac, val_frac, split_seed)
    if not len(sp.train):
        raise ValueError('empty training split')
    data = dict(schema_version=1, task=task, dataset_id=str(dataset_id), dataset_revision=revision,
                population_sha256=_digest(list(zip(ids.tolist(), counts.tolist(), last.tolist()))),
                split_seed=split_seed, frac=float(frac), val_frac=float(val_frac),
                train_ids=sp.train.tolist(), val_ids=sp.val.tolist(),
                unused_ids=np.setdiff1d(ids, np.concatenate((sp.train, sp.val))).tolist())
    if cal_count:
        # Sample one per length stratum before subsampling. Preserve the
        # legacy validation set and nest all fractions under the same holdout.
        pool = np.setdiff1d(ids, sp.val)
        if not 0 < cal_count < len(pool):
            raise ValueError('calibration must leave at least one training episode')
        rng = np.random.default_rng(split_seed)
        order = rng.permutation(pool)
        ordered = order[np.argsort(counts[np.searchsorted(ids, order)], kind='stable')]
        cal = np.sort([rng.choice(bin_ids) for bin_ids in np.array_split(ordered, cal_count)])
        available = order[~np.isin(order, cal)]
        # Fraction refers to the original non-validation population.
        n = min(len(sp.train), len(available))
        data.update(schema_version=2, cal_count=int(cal_count), cal_ids=cal.tolist(),
                    train_ids=np.sort(available[:n]).tolist(), unused_ids=np.sort(available[n:]).tolist())
    return dict(data, split_sha256=_digest(data))


def read_manifest(source, *, split_seed=None, frac=None, val_frac=None, task=None, dataset_id=None):
    m = dict(source) if isinstance(source, dict) else json.loads(Path(source).read_text())
    digest = m.pop('split_sha256')
    if m['schema_version'] not in (1,2) or digest != _digest(m):
        raise ValueError('invalid split manifest version or checksum')
    for key, requested in dict(split_seed=split_seed, frac=frac, val_frac=val_frac,
                               task=task, dataset_id=dataset_id).items():
        if requested is not None and m[key] != requested:
            raise ValueError(f'{key} conflicts with split manifest')
    return dict(m, split_sha256=digest)


def verify_population(m, ep, step):
    expected = build_manifest(ep, step, m['task'], m['dataset_id'], m['dataset_revision'],
                              m['split_seed'], m['frac'], m['val_frac'], cal_count=m.get('cal_count', 0))
    if expected != m:
        raise ValueError('dataset population or partition differs from split manifest')


def dataset_partition(ds, m):
    """Map reader ordinals to raw IDs. Never assume raw IDs are consecutive."""
    ep, step = episode_columns(ds)
    verify_population(m, ep, step)
    offsets = np.asarray(ds.offsets, dtype=np.int64)
    ids = ep[offsets]
    if len(np.unique(ids)) != len(ids) or not np.array_equal(np.repeat(ids, ds.lengths), ep):
        raise ValueError('reader offsets do not describe contiguous episodes')
    if not np.array_equal(step, np.arange(len(ep)) - np.repeat(offsets, ds.lengths)):
        raise ValueError('inconsistent step indices')
    return ids, np.isin(ep, m['train_ids'])


def train_action_stats(ds, mask):
    if getattr(ds, 'transform', None) is not None:
        raise ValueError('strict normalization requires untransformed raw actions')
    col = np.asarray(ds.get_col_data('action'))[mask].astype(np.float64).reshape(mask.sum(), -1)
    mean, std = np.nanmean(col, axis=0), np.nanstd(col, axis=0)
    if not np.isfinite([mean, std]).all():
        raise ValueError('invalid training action statistics')
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32).clamp(min=1e-8)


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
    def load(cls, path, device='cpu', split='train', frac=None, val_frac=None, seed=None,
             *, split_seed=None, manifest=None):
        if seed is not None:
            warnings.warn('seed is deprecated, use split_seed', DeprecationWarning, stacklevel=2)
            if split_seed is not None and seed != split_seed:
                raise ValueError('conflicting split seeds')
            split_seed = seed
        if split not in ('all', 'train', 'val', 'cal'):
            raise ValueError('unknown split')
        if split == 'cal' and manifest is None:
            raise ValueError('calibration requires a three-way manifest')
        d = torch.load(path, map_location='cpu', weights_only=False)
        ep = d['episode'].numpy()
        if manifest is not None:
            m = read_manifest(manifest, split_seed=split_seed, frac=frac, val_frac=val_frac)
            if d.get('split_sha256') not in (None, m['split_sha256']):
                raise ValueError('cache split hash mismatch')
            if d.get('partial_cache'):
                missing = set(m['train_ids'] + m['val_ids'] + m['unused_ids'] + m.get('cal_ids', [])) - set(np.unique(ep))
                if not np.isin(ep, m['train_ids'] + m['val_ids'] + m['unused_ids'] + m.get('cal_ids', [])).all():
                    raise ValueError('unknown cache episode')
                warnings.warn(f'partial cache missing {len(missing)} episodes')
            else:
                verify_population(m, ep, d['step'].numpy())
            sp = Split(np.asarray(m['train_ids']), np.asarray(m['val_ids']))
        else:
            if d.get('split_sha256') or d.get('partial_cache'):
                raise ValueError('cache requires its split manifest')
            sp = episode_split(ep, 1. if frac is None else frac, .05 if val_frac is None else val_frac,
                               0 if split_seed is None else split_seed)
        if split == 'cal':
            if not m.get('cal_ids'):
                raise ValueError('calibration requires a three-way manifest')
            keep = np.isin(ep, m['cal_ids'])
        else:
            keep = np.ones(len(ep), dtype=bool) if split == 'all' else np.isin(ep, getattr(sp, split))
        if not keep.any():
            raise ValueError(f'empty {split} split')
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


def add_split_args(parser, *, add_frac=False):
    parser.add_argument('--split-manifest')
    parser.add_argument('--split-seed', type=int)
    if add_frac:
        parser.add_argument('--frac', type=float)


def resolve_split(args, dataset_id=None):
    """Resolve omitted flags from the manifest, explicit conflicts are errors."""
    m = None
    if args.split_manifest:
        m = read_manifest(args.split_manifest, task=getattr(args, 'task', None),
                          dataset_id=dataset_id, split_seed=args.split_seed, frac=args.frac)
    defaults = m or dict(frac=1., split_seed=0, val_frac=.05)
    if args.frac is None:
        args.frac = defaults['frac']
    if not 0 < args.frac <= 1:
        raise ValueError('frac must be in (0, 1]')
    if args.split_seed is None:
        args.split_seed = defaults['split_seed']
    args.split_sha256 = defaults.get('split_sha256')
    return dict(manifest=m, split_seed=args.split_seed, frac=args.frac, val_frac=defaults['val_frac'])


def split_identity(args):
    return (args.split_sha256, args.split_seed, args.frac)


def check_resume(state, args):
    if state.get('split_identity') != split_identity(args):
        raise ValueError('resume split mismatch or unverified legacy state, use a new output path')
