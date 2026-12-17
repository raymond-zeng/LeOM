"""CPU-only sensitivity analysis for the frozen M8 geometry control."""

import json
from pathlib import Path

import numpy as np
import torch

from leom.train_heads import load_heads
from scripts.phase1_check import ROOT, rows, sha
from scripts.phase1_range import stats


@torch.inference_mode()
def main():
    run = json.loads((ROOT / 'run.json').read_text())
    a = dict(np.load(ROOT.parent / 'paired.npz'))
    anchors = rows(ROOT / 'anchors.jsonl')
    assert [e['anchor_id'] for e in anchors] == a['anchor_id'].tolist()
    assert sha(run['mse_heads']) == run['hashes'][run['mse_heads']]
    h = load_heads(run['mse_heads'], 'cpu')[0]['hilbert'].eval()
    n = len(anchors)
    i = np.arange(n)
    fold = np.random.default_rng(409).permutation(n) % 5
    assert n == len(set(a['episode'])) == 200
    active = np.char.startswith(a['cell'], 'active')
    y = a['continuations'][:, :, 2].mean(-1)
    arrived = a['arrived'][:, :, 2] == 1
    arrived[:, 0] = False
    # The compact export omits raw z, c, g and endpoints. Reopen only these arrays.
    data = []
    for key in a['anchor_id']:
        p = ROOT / 'anchors' / key
        with (
            np.load(p / 'anchor.npz') as anchor,
            np.load(p / 'candidates.npz') as c,
            np.load(p / 'endpoints.npz') as ep,
        ):
            data.append(
                (
                    anchor['window_z'][-1],
                    anchor['goal_z'],
                    c['command'],
                    ep['landing'].reshape(8, 3, 4, -1)[:, 2],
                )
            )
    z, g, c, landing = map(np.stack, zip(*data))
    delta = z[:, None] - c
    d = np.linalg.norm(delta, axis=-1)
    inside = d < run['eps']
    u = delta * np.minimum(1, run['eps'] / np.maximum(d, 1e-8))[..., None]
    num = ((landing - c[:, :, None]) * u[:, :, None]).sum(-1)
    den = (u * u).sum(-1)[:, :, None]
    result = {}
    for name, groups in [
        ('boundary', inside.astype(int)),
        ('regime', np.broadcast_to(active[:, None].astype(int), d.shape)),
        ('both', 2 * active[:, None] + inside.astype(int)),
    ]:
        lam = np.zeros_like(d)
        fits = []
        for f in range(5):
            coef = []
            for j in np.unique(groups):
                mask = (groups == j) & (fold[:, None] != f)
                train = mask[:, :, None] & arrived
                denominator = np.where(train, den, 0).sum()
                assert denominator > 0
                v = np.clip(np.where(train, num, 0).sum() / denominator, 0, 1)
                lam[(groups == j) & (fold[:, None] == f)] = v
                coef.append(float(v))
            fits.append(coef)
        cost = (
            h(
                torch.tensor((c + lam[..., None] * u).reshape(n * 8, -1)),
                torch.tensor(g).repeat_interleave(8, 0),
            )
            .numpy()
            .reshape(n, 8)
        )
        score = a['matched_run'] + 4 * cost
        if name == 'boundary':
            np.testing.assert_allclose(lam, a['matched_lambda'], atol=1e-6)
            np.testing.assert_allclose(score, a['matched_geo'], atol=1e-5)
        result[name] = dict(coefficients=fits)
        for first in (0, 1):

            def pick(x):
                return y[i, first + x[:, first:].argmin(1)]

            ref = pick(score)
            table = {}
            for k in ('stale', 'adapted', 'matched', 'flow', 'ens'):
                for common in (False, True):
                    x = a[k + '_mean_cost']
                    if common:
                        x = x - a[k + '_run'] + a['matched_run']
                    diff = pick(x) - ref
                    rng = np.random.default_rng(439)
                    bs = [
                        rng.choice(v, (20000, len(v))).mean(1)
                        for cell in sorted(set(a['cell']))
                        for v in [diff[a['cell'] == cell]]
                    ]
                    table[k + ('_common' if common else '')] = dict(
                        active=stats(diff[active]),
                        free=stats(diff[~active]),
                        interaction=float(diff[active].mean() - diff[~active].mean()),
                        ci=np.quantile((bs[0] + bs[1] - bs[2] - bs[3]) / 2, [0.025, 0.975]).tolist(),
                    )
            result[name][str(first)] = dict(
                active=stats(ref[active]),
                free=stats(ref[~active]),
                vs_boundary=stats(ref - pick(a['matched_geo'])),
                effects=table,
            )
    (ROOT.parent / 'regime.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print('verified original out-of-fold coefficients and scores', flush=True)


if __name__ == '__main__':
    main()
