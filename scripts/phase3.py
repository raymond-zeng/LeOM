"""Phase 3 protocol definitions. No cluster submission on import or listing."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch

from leom.factorial import Arm
from leom.data import LatentBuffer
from leom.heads import OptionEnsemble
from leom.hops import CommandProposal, generate_hops
from scripts.phase2 import exclude_evaluation


@dataclass(frozen=True)
class Run:
    name: str
    arm: Arm
    cross: bool = False
    mode: str | None = None
    horizon: int = 8
    transform: str = 'raw'
    weight: float = 5.

    @property
    def rows(self):
        a = self.arm
        m = 8 if self.mode == 'mean8' else 1
        return 0 if a.width == 1 else a.width * (1 + m*(a.depth - 1))


def batch():
    def om(model, width=768, depth=5, endpoint='om'):
        return Arm(width, depth, endpoint, endpoint, model)

    single, ensemble = om('matched'), om('ens')
    runs = [
        Run('cross_flat', Arm(1,1,'flat','none','proposer'), cross=True),
        Run('cross_uniform', Arm(1,1,'uniform','none','proposer'), cross=True),
        Run('cross_geo', om('matched', endpoint='geo'), cross=True),
        Run('cross_single', single, cross=True),
        Run('cross_ensemble', ensemble, cross=True),
        Run('cross_single_cal', single, cross=True, transform='full'),
        Run('cross_ensemble_cal', ensemble, cross=True, transform='full'),
        Run('ens_96x1', om('ens',96)),
        Run('ens_96x8', om('ens',96), mode='mean8'),
        Run('ens_shuffle', ensemble, mode='shuffle'),
        Run('ens_noise', ensemble, mode='noise'),
        Run('ens_cap4', om('ens',768,1), horizon=4),
    ]
    runs += [Run(f'weight{w}',single,weight=w) for w in (15,50,150)]
    runs += [Run(t,single,transform=t) for t in ('temperature','bias')]
    runs += [Run(f'{t}_s{s}',om('matched',s,1),transform=t)
             for t in ('raw','full') for s in (8,64,768)]
    # Schedule the expensive fixed-breadth comparison separately.
    return runs + [Run('ens_768x8', ensemble, mode='mean8')]


def digest_pairs(data):
    return hashlib.sha256(json.dumps(data, separators=(',',':')).encode()).hexdigest()


def check_cross(data):
    old = json.loads(Path('phase2/cross/proposer_s1_k1_uniform_none/episodes.json').read_text())
    for vals, key in zip(data, ('episodes','starts','goal_episodes','goal_starts'), strict=True):
        if len(vals) != 1000 or vals[:500] != old[key]:
            raise ValueError(f'cross cohort drift: {key}')
    if set(data[0]) & set(data[2]):
        raise ValueError('source/goal episode overlap')


def fit_both(models, path, manifest, dev, ll, ctrl, data, hashes):
    """Single fit job shares exact simulated labels across the two models."""
    val = LatentBuffer.load(path, dev, 'val', manifest=manifest)
    pool = exclude_evaluation(val, data[0]+data[2])
    prop = CommandProposal(pool, 8, weights={**CommandProposal.DEFAULT_WEIGHTS, 'planner':0})
    gen = torch.Generator().manual_seed(913)
    torch.manual_seed(913)
    hops = generate_hops(ll, ctrl, pool, prop, 8192, 8, 10.21, gen=gen)
    h = hashlib.sha256()
    for v in (hops.z0, hops.command, hops.success):
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    result = dict(cohort=digest_pairs(data), split=manifest['split_sha256'],
                  hashes=hashes, calibration_episodes=pool.episodes().tolist(),
                  n=len(hops.success), hops_sha256=h.hexdigest())
    for name, model in models.items():
        wrapper = model if isinstance(model, OptionEnsemble) else OptionEnsemble([model]).to(dev)
        result[name] = wrapper.fit_calibration(hops.z0, hops.command, hops.success,
                                               fit_uncertainty=False)
    return result


def transform(model, kind, fit, device):
    if kind not in ('full','temperature','bias'):
        raise ValueError(kind)
    wrapper = model if isinstance(model, OptionEnsemble) else OptionEnsemble([model]).to(device)
    wrapper.logit_scale.fill_(1 if kind == 'bias' else fit['cal_scale'])
    wrapper.logit_bias.fill_(0 if kind == 'temperature' else fit['cal_bias'])
    wrapper.unc_alpha.zero_()
    return wrapper


def apply(run, model, device, data, manifest, hashes, out):
    if run.cross:
        meta = json.loads((out/'cross_fit.json').read_text())
        if meta['cohort'] != digest_pairs(data) or meta['split'] != manifest['split_sha256']:
            raise ValueError('calibration cohort mismatch')
        if set(meta['calibration_episodes']) & set(data[0]+data[2]):
            raise ValueError('cross calibration leakage')
        fit = meta[run.arm.model]
    else:
        path = Path('phase2/disjoint/nominal/cal_s768_k5_om_om/episodes.json')
        meta = json.loads(path.read_text())
        fit = meta['calibration']
        if (meta['split_sha256'] != manifest['split_sha256'] or
                data[:2] != [meta['episodes'], meta['starts']] or
                set(fit['calibration_episodes']) & set(data[0])):
            raise ValueError('nominal calibration cohort mismatch')
    if any(meta['hashes'].get(k) != v for k,v in hashes.items()):
        raise ValueError('calibration checkpoint mismatch')
    wrapper = transform(model, run.transform, fit, device)
    info = dict(scale=float(wrapper.logit_scale), bias=float(wrapper.logit_bias),
                alpha=0., calibration_episodes=meta['calibration_episodes'] if run.cross
                else fit['calibration_episodes'], hops_sha256=meta.get('hops_sha256'))
    return wrapper, info
