"""Phase 2 extensions to the paired Stage 1 runner."""
import numpy as np
import torch
from leom.factorial import Arm
from leom.data import LatentBuffer
from leom.evaluate import cross_episode_pairs, CrossEpisodeDataset
from leom.heads import OptionEnsemble
from leom.hops import CommandProposal, generate_hops


def batch():
    def prop(k):
        return Arm(1, 1, k, 'none', 'proposer')

    def om(model, width=768, depth=5):
        return Arm(width, depth, 'om', 'om', model)

    methods = [prop('fixed2'), prop('uniform'), Arm(768, 5, 'geo', 'geo', 'matched'),
               om('matched'), om('ens')]
    nominal = [prop(f'fixed{k}') for k in (4, 6, 8)]
    nominal += [om('ens', s, 1) for s in (8, 64, 768)]
    nominal += [om(m) for m in ('ens_land', 'ens_cost', 'cal', 'lcb')]
    return ([('nominal', a) for a in nominal] +
            [('cross', a) for a in [prop('flat'), prop('retrieve'), *methods]] +
            [('stitched', a) for a in methods])


def cross_data(dataset, manifest, fit, n=500):
    # Reserve endpoints by episode before selecting pairs. Goals never appear
    # in geometry training. Source lanes retain the original out-of-fold rule.
    pool = np.array(sorted(set(manifest['val_ids']) - set(map(int, fit['folds']))))
    goals = set(np.random.default_rng(911).permutation(pool)[:len(pool)//2])
    pairs = cross_episode_pairs(dataset, 5000, 0, min_rem=5, manifest=manifest)
    keep = [p for p in zip(*pairs) if p[0] not in goals and p[2] in goals]
    np.random.default_rng(912).shuffle(keep)
    keep = keep[:n]
    if len(keep) != n:
        raise ValueError('insufficient eligible pairs')
    data = list(map(list, zip(*keep)))
    return CrossEpisodeDataset(dataset, *data, frameskip=5), data


class Swap(torch.nn.Module):
    def __init__(self, endpoint, running):
        super().__init__()
        self.endpoint, self.running = endpoint, running

    def forward(self, z, c):
        out = self.running(z, c)
        return dict(out, landing=self.endpoint(z, c)['landing'])


def exclude_evaluation(val, episodes):
    keep = ~torch.isin(val.episode, torch.as_tensor(episodes, device=val.device))
    if not keep.any():
        raise ValueError('no calibration episodes remain')
    return LatentBuffer(val.z[keep], val.action[keep]*val.action_std + val.action_mean,
                        val.episode[keep], val.frameskip, val.history,
                        val.action_mean, val.action_std, device=val.device)


def calibrate(model, path, manifest, dev, ll, ctrl, episodes):
    val = LatentBuffer.load(path, dev, 'val', manifest=manifest)
    val = exclude_evaluation(val, episodes)
    proposal = CommandProposal(val, 8, weights={**CommandProposal.DEFAULT_WEIGHTS, 'planner': 0})
    hops = generate_hops(ll, ctrl, val, proposal, 8192, 8, 10.21, gen=torch.Generator().manual_seed(913))
    model = OptionEnsemble([model]).to(dev)
    stats = model.fit_calibration(hops.z0, hops.command, hops.success)
    stats['calibration_episodes'] = val.episodes().tolist()
    return model, stats


def retrieval(path, manifest, dev):
    buf = LatentBuffer.load(path, dev, 'train', manifest=manifest)
    rows = torch.randperm(len(buf), generator=torch.Generator().manual_seed(0))[:20000]
    bank = buf.z[rows.to(dev)]
    def retrieve(z, goal):
        # Snap a waypoint up to one arrival radius along the goal chord
        # to its nearest training latent.
        offset = goal - z
        query = z + 10.21 * torch.nn.functional.normalize(offset, dim=1)
        return bank[torch.cdist(query, bank).argmin(1)]
    return retrieve
