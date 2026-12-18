import argparse
import json

import numpy as np
import pytest
import torch

from leom.data import (LatentBuffer, build_manifest, check_resume, encode_dataset,
                       episode_split, read_manifest, resolve_split, split_identity)
from leom.evaluate import cross_episode_pairs, eval_starts


class Reader:
    column_names = ['episode_idx', 'step_idx', 'action']
    lengths = 3 + np.arange(200) % 12
    offsets = np.cumsum(lengths) - lengths
    ids = np.arange(200) * 7 + 4
    ep = np.repeat(ids, lengths)
    step = np.arange(len(ep)) - np.repeat(offsets, lengths)

    def __init__(self):
        self.actions = np.stack([self.ep, self.step], axis=1).astype(np.float32)

    def get_col_data(self, key):
        return dict(episode_idx=self.ep, step_idx=self.step, action=self.actions)[key]

    def load_episode(self, i):
        rows = self.ep == self.ids[i]
        return dict(action=self.actions[rows], pixels=self.step[rows])


class Encoder:
    frameskip = 5
    history_size = 3

    def encode(self, pixels, chunk):
        return torch.tensor(pixels[:, None])


@pytest.mark.parametrize('seed,frac', [(0, 1.), (17, .1)])
def test_fixed_membership_and_normalization(tmp_path, seed, frac):
    ds = Reader()
    order = np.random.default_rng(3).permutation(len(ds.ep))
    m = build_manifest(ds.ep[order], ds.step[order], 'pusht', 'fixture', 'revision', seed, frac)
    expected = episode_split(ds.ep, frac, seed=seed)
    assert m['train_ids'] == expected.train.tolist()
    assert m['val_ids'] == expected.val.tolist()
    assert set(m['train_ids']) <= set(episode_split(ds.ep, seed=seed).train)
    path = tmp_path / 'split.json'
    path.write_text(json.dumps(m))
    train = np.isin(ds.ep, expected.train)
    ds.actions[~train] = 1e7
    cache = tmp_path / 'cache.pt'
    out = encode_dataset(Encoder(), ds, cache, manifest=path, backbone_exposure='train_only')
    assert out['split_sha256'] == m['split_sha256']
    assert out['normalization_provenance'] == 'manifest_train_rows'
    np.testing.assert_allclose(out['action_mean'], ds.actions[train].mean(0), rtol=1e-6)
    np.testing.assert_allclose(out['action_std'], ds.actions[train].astype(float).std(0), rtol=1e-6)
    pairs = []
    for model_seed in range(3):
        args = argparse.Namespace(seed=model_seed, split_manifest=path, split_seed=None, frac=None)
        kw = resolve_split(args)
        buf = LatentBuffer.load(cache, **kw)
        val = LatentBuffer.load(cache, split='val', **kw)
        assert set(buf.episode.tolist()) == set(expected.train)
        assert set(val.episode.tolist()) == set(expected.val)
        assert not set(buf.episode.tolist()).intersection(val.episode.tolist())
        starts = eval_starts(ds, 10, 2, 0, **kw)
        cross = cross_episode_pairs(ds, 10, 0, **kw)
        assert set(cross[0] + cross[2]) <= set(expected.val)
        assert all(a != b for a, b in zip(cross[0], cross[2]))
        pairs.append((starts, cross))
        assert starts != eval_starts(ds, 10, 2, 1, **kw)
        check_resume({'split_identity': split_identity(args)}, args)
        with pytest.raises(ValueError, match='resume'):
            check_resume({'split_identity': ('wrong', seed, frac)}, args)
    assert pairs[0] == pairs[1] == pairs[2]
    with pytest.raises(ValueError, match='frac'):
        LatentBuffer.load(cache, manifest=m, frac=.25)
    with pytest.raises(ValueError, match='split_seed'):
        read_manifest(path, split_seed=seed+1)
    with pytest.raises(ValueError, match='checksum'):
        read_manifest(dict(m, train_ids=[]))
    with pytest.raises(ValueError, match='requires'):
        LatentBuffer.load(cache)
    with pytest.raises(ValueError, match='hash'):
        LatentBuffer.load(cache, manifest=build_manifest(ds.ep, ds.step, 'pusht', 'fixture', 'other'))


def test_partial_cache_and_legacy_seed(tmp_path):
    ds = Reader()
    m = build_manifest(ds.ep, ds.step, 'pusht', 'fixture', 'revision')
    cache = tmp_path / 'cache.pt'
    encode_dataset(Encoder(), ds, cache, max_episodes=50, manifest=m)
    with pytest.warns(UserWarning, match='partial'):
        buf = LatentBuffer.load(cache, manifest=m)
    assert set(buf.episode.tolist()) == set(m['train_ids']).intersection(ds.ids[:50])
    encode_dataset(Encoder(), ds, cache)
    with pytest.warns(DeprecationWarning):
        old = LatentBuffer.load(cache, seed=17)
    assert torch.equal(old.episode, LatentBuffer.load(cache, split_seed=17).episode)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match='conflicting'):
        LatentBuffer.load(cache, seed=1, split_seed=0)


def test_dedicated_calibration_nested_fractions(tmp_path):
    ds = Reader()
    def make(frac):
        return build_manifest(ds.ep, ds.step, 'pusht', 'fixture', 'rev', frac=frac, cal_count=20)

    full, low = make(1), make(.05)
    assert full['val_ids'] == low['val_ids'] == episode_split(ds.ep).val.tolist()
    assert full['cal_ids'] == low['cal_ids']
    assert len(low['train_ids']) == 10
    assert set(low['train_ids']) < set(full['train_ids'])
    assert sorted(sum((low[k+'_ids'] for k in ['train','cal','val','unused']), [])) == ds.ids.tolist()
    cache = tmp_path/'latents.pt'
    encode_dataset(Encoder(), ds, cache, manifest=low, backbone_exposure='train_only')
    for key in ('train','val','cal'):
        buf = LatentBuffer.load(cache, split=key, manifest=low)
        assert buf.episodes().tolist() == low[key+'_ids']
    a, _, b, _ = cross_episode_pairs(ds, 100, 0, split='train', manifest=low, frac=.05)
    assert set(a+b) <= set(low['train_ids'])
