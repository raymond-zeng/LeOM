"""Rerank four logged commands per initial state under a common flat continuation."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from leom.common import pick_device, seed_all
from leom.lowlevel import Window, load_lewm
from leom.tasks import TASKS
from leom.train_heads import load_heads
from leom.train_option import load_option
from scripts.error_replay import fresh_cost
from scripts.phase2_report import weights
from scripts.room_report import contrast
from scripts.tworoom_pilot import PairedCEM


def spread(fresh, pred):
    variance = fresh.var(axis=0, ddof=1)
    gap = fresh.mean(axis=0) - pred
    return dict(n=len(pred), signed=float(gap.mean()), positive=float((gap > 0).mean()),
                rms_within=float(np.sqrt(variance.mean())),
                corrected_mse=float(np.mean(gap**2 - variance / len(fresh))))


def summarize(cost, fresh, run, hits, ids):
    idx = np.arange(len(ids))
    w = weights(ids)
    mean = fresh.mean(axis=0)
    choices = {name: (run + 4 * v).argmin(axis=0) for name, v in
               [('raw', cost), ('signed', mean), ('positive', np.maximum(cost, mean))]}
    out = {}
    for name, choice in choices.items():
        out[name] = dict(changed=int((choice != choices['raw']).sum()))
        for b in (75, 150, 225):
            y = ((hits > 0) & (hits <= b)).astype(float)
            out[name][b] = dict(success=float(y[choice, idx].mean()),
                                vs_raw_pp=contrast(w, y[choice, idx] - y[choices['raw'], idx]))
    return out


@torch.inference_mode()
def main(elites):
    seed_all(0)
    dev = pick_device('cuda')
    root = Path('../utility1/utility' if elites == 32 else 'study/tworoom')
    names = ['raw1','raw5','zero1','zero5']
    prefix = Path('../runs/tworoom' if elites == 32 else 'runs/tworoom')
    h = load_heads(prefix / ('heads_s0.pt' if elites == 32 else 'heads.pt'), dev)[0]['hilbert']
    om, _, cfg = load_option(str(prefix / ('option_cem_smdp_s0.pt' if elites == 32 else 'matched.pt')), dev)
    ll = load_lewm(TASKS['tworoom']['lewm'], 5, dev)
    result = dict(gpu_name=torch.cuda.get_device_name(dev), elites=elites)
    pred, run, fresh, hits = [], [], [], []
    for name in names:
        tag = 'shared_' + name
        meta = json.loads((root / f'{tag}.json').read_text())
        with np.load(root / f'{tag}_first.npz') as f:
            z, c, g = [torch.as_tensor(x, device=dev) for x in (f['z'][0], f['command'], f['goal'])]
            hits.append(f['hit'])
        if not pred:
            ids, starts, z0, goal = meta['episodes'], meta['starts'], z, g
        assert (ids, starts) == (meta['episodes'], meta['starts'])
        assert torch.equal(z, z0) and torch.equal(g, goal)
        initial = Window.single(z, ll.action_dim)
        out = om(z,c)
        pred.append(h(out['landing'],g).cpu().numpy().reshape(-1))
        short = ((z-c).norm(dim=1)<5) & ((z-g).norm(dim=1)>=5)
        run.append((out['tau'].flatten() - 5 * out['p_logit'].flatten().sigmoid().clamp_min(1e-4).log()
                    + 1e4 * short).cpu().numpy())
        draws = []
        for trial in range(4):
            ctrl = PairedCEM(ll, horizon=4, samples=32, iters=2, elites=elites)
            ctrl.block = 10000*(trial+1)
            draws.append(fresh_cost(ll, initial, c, g, h, cfg['eps'], lambda w,k: ctrl(w,c,noise=True)))
        fresh.append(np.stack(draws))
        with np.load(root / f'{tag}.npz') as hops:
            first = hops['block']==0
            np.testing.assert_array_equal(hops['lane'][first], np.arange(len(ids)))
            timeout = hops['timeout'][first]
            valid = hops['complete'][first]
            for label, mask in [('timeout',valid & timeout),('arrival',valid & ~timeout)]:
                result[tag+'_'+label] = spread(fresh[-1][:,mask],pred[-1][mask])
        print(name,result[tag+'_timeout'])
    draws = np.stack(fresh, axis=1)
    result['decision'] = summarize(np.stack(pred), draws, np.stack(run), np.stack(hits), ids)
    np.savez_compressed(f'oracle{elites}.npz', pred=pred, fresh=draws, run=run, hits=hits, episodes=ids, starts=starts)
    Path(f'oracle{elites}.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(int(sys.argv[1]))
