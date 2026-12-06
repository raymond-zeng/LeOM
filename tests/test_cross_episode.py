import numpy as np
import torch

from leom.data import episode_split
from leom.evaluate import CrossEpisodeDataset, cross_episode_pairs


class _FakeDataset:
    def __init__(self, n_eps=40, ep_len=30, frameskip=5):
        self.frameskip = frameskip
        self.column_names = ['episode_idx', 'step_idx', 'pixels', 'state', 'action']
        self.ep = np.repeat(np.arange(n_eps), ep_len)
        self.step = np.tile(np.arange(ep_len), n_eps)
        self.n_eps = n_eps
        self.ep_len = ep_len

    def get_col_data(self, col):
        return self.ep if col == 'episode_idx' else self.step

    def load_chunk(self, episodes_idx, start_steps, end_steps):
        out = []
        for ep, s, e in zip(episodes_idx, start_steps, end_steps):
            assert e <= self.ep_len
            n_steps = (e - s) // self.frameskip
            assert n_steps >= 1
            pix = torch.full((n_steps, 3, 4, 4), float(ep * 100 + s))
            state = torch.full((n_steps, 2), float(ep * 100 + s))
            act = torch.zeros((n_steps, self.frameskip * 2))
            out.append({
                'pixels': pix,
                'state': state,
                'action': act,
                'episode_idx': torch.full((n_steps,), int(ep)),
                'step_idx': torch.full((n_steps,), int(s)),
            })
        return out


def test_cross_episode_pairs_and_dataset():
    ds = _FakeDataset(n_eps=40, ep_len=30, frameskip=5)
    sp = episode_split(np.arange(40), frac=1.0, val_frac=0.2, seed=0)
    ep_i, st_i, ep_g, st_g = cross_episode_pairs(
        ds, n=12, seed=7, split='val', val_frac=0.2, frac=1.0, min_rem=ds.frameskip
    )
    val_set = set(sp.val)
    assert len(ep_i) == len(st_i) == len(ep_g) == len(st_g) == 12
    for ei, si, eg, sg in zip(ep_i, st_i, ep_g, st_g):
        assert ei in val_set and eg in val_set
        assert ei != eg
        assert si + ds.frameskip < ds.ep_len
        assert sg + ds.frameskip < ds.ep_len

    cds = CrossEpisodeDataset(ds, ep_i, st_i, ep_g, st_g, frameskip=ds.frameskip)
    chunks = cds.load_chunk(np.arange(12), np.zeros(12, dtype=int), np.full(12, 2, dtype=int))
    assert len(chunks) == 12
    for k, ch in enumerate(chunks):
        assert ch['pixels'].shape == (2, 3, 4, 4)
        assert ch['state'].shape == (2, 2)
        assert float(ch['state'][0, 0]) == float(ep_i[k] * 100 + st_i[k])
        assert float(ch['state'][-1, 0]) == float(ep_g[k] * 100 + st_g[k])
