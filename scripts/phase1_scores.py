"""Offline K=1 selection on shared candidates. One independent episode per anchor."""

import json
import numpy as np
import torch
from scripts.phase1_check import ROOT, exports, rows, check
from leom.train_heads import load_heads


def summarize(v, ip):
    valid = np.isfinite(v)
    x = v[valid]
    if not len(x):
        return None
    w = 1 / ip[valid]
    idx = np.random.default_rng(123).integers(len(x), size=(5000, len(x)))
    return dict(
        n=len(x),
        mean=float(x.mean()),
        episode_bootstrap95=np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist(),
        weighted=float(np.average(x, weights=w)),
        weight_ess=float(w.sum() ** 2 / (w @ w)),
    )


def geometry(z, cmd, landing, arrived, eps, fold):
    delta = z[:, None] - cmd
    norm = np.linalg.norm(delta, axis=-1)
    u = delta * np.minimum(1, eps / np.maximum(norm, 1e-8))[..., None]
    inside = norm < eps
    numerator = ((landing - cmd[:, :, None]) * u[:, :, None]).sum(-1)
    denom = (u * u).sum(-1)[:, :, None]
    fitted = np.zeros_like(norm)
    for f in np.unique(fold):
        for s in (False, True):
            train = (fold[:, None] != f) & (inside == s)
            train[:, 0] = False
            mask = train[:, :, None] & arrived
            d = np.where(mask, denom, 0).sum()
            if d <= 0:
                raise ValueError('empty geometry fit')
            fitted[(fold[:, None] == f) & (inside == s)] = np.clip(
                np.where(mask, numerator, 0).sum() / d, 0, 1
            )
    return cmd + fitted[..., None] * u, fitted


@torch.inference_mode()
def main():
    models = exports(ROOT)
    check(ROOT, models)
    run = json.loads((ROOT / 'run.json').read_text())
    h = load_heads(run['mse_heads'], 'cpu')[0]['hilbert'].eval()
    entries = rows(ROOT / 'anchors.jsonl')
    paths = [ROOT / 'anchors' / e['anchor_id'] for e in entries]
    ip = np.array([e['inclusion_probability'] for e in entries])
    design = json.loads((ROOT / 'design.json').read_text())
    hip = ip * np.array(
        [design['hier_counts'][e['cell']] / design['cell_counts'][e['cell']] for e in entries]
    )

    def stack(filename, key, base=paths):
        def read(p):
            with np.load(p / filename) as data:
                return data[key]

        return np.stack([read(p) for p in base])

    def outcomes(file, key):
        data = [[r[key] for r in rows(p / file)] if (p / file).exists() else [None] * 96 for p in paths]
        return np.array(data, float).reshape(-1, 8, 3, 4)

    y = outcomes('continuations.jsonl', 'success').mean(-1)
    yh = outcomes('hier.jsonl', 'success').mean(-1)
    arrived = outcomes('branches.jsonl', 'arrived') == 1
    landing = stack('endpoints.npz', 'landing').reshape(len(paths), 8, 3, 4, -1)
    cmd = stack('candidates.npz', 'command')
    z = np.stack([np.load(p / 'anchor.npz')['window_z'][-1] for p in paths])
    g = stack('anchor.npz', 'goal_z')
    d = np.linalg.norm(z[:, None] - cmd, axis=-1)
    penalty = 1e4 * ((d < 5) & (d[:, :1] >= 5))
    actual = 'costs/hilbert/actual.npz'
    command = stack(actual, 'command')
    grid = stack(actual, 'geometric')
    fold = np.random.default_rng(409).permutation(len(paths)) % 5
    scores = {}
    valid = stack('endpoints.npz', 'valid').reshape(len(paths), 8, 3, 4)
    actual_cost = stack(actual, 'actual_endpoint').reshape(len(paths), 8, 3, 4)
    result = {'fm_landing_l2': {}, 'valid_endpoints': int(valid.sum())}
    for name in ['stale', 'adapted', *models]:
        base = paths if name not in models else [models[name][0] / p.name for p in paths]

        def pred(key):
            return stack(f'predictions/{name}.npz', key, base).reshape(len(paths), 8)

        run_cost = penalty + pred('tau_blocks') - 5 * np.log(pred('p_arrive').clip(min=1e-4))
        mu = (
            stack(f'predictions/{name}.npz', 'landing_samples', base)
            * stack(f'predictions/{name}.npz', 'weights', base)[..., None]
        ).sum(2)
        for arm in [1, 2]:
            err = np.linalg.norm(mu[:, 1:, None] - landing[:, 1:, arm], axis=-1)
            err = np.where(valid[:, 1:, arm], err, np.nan)
            result['fm_landing_l2'][f'{name}_m{1 if arm==1 else 8}'] = summarize(
                np.divide(
                    np.nansum(err, (1, 2)),
                    np.isfinite(err).sum((1, 2)),
                    out=np.full(len(err), np.nan),
                    where=np.isfinite(err).any((1, 2)),
                ),
                ip,
            )
        if name == 'ens':
            uncertainty = pred('unc_land')
        for field in (
            ['mean_cost', 'mean_endpoint', 'upper_tail_cost'] if name == 'flow' else ['mean_cost']
        ):
            scores[name + '_' + field] = run_cost + 4 * stack(f'costs/hilbert/{name}.npz', field, base)
        if name in ('adapted', 'matched'):
            scores[name + '_run'] = run_cost
    idx = np.arange(len(paths))
    for arm, name in [(1, 'adapted'), (2, 'matched')]:
        geo, lam = geometry(z, cmd, landing[:, :, arm], arrived[:, :, arm], run['eps'], fold)
        cost = (
            h(torch.tensor(geo.reshape(-1, z.shape[-1])), torch.tensor(g).repeat_interleave(8, 0))
            .numpy()
            .reshape(d.shape)
        )
        common = scores[name + '_run']
        variants = {k: v for k, v in scores.items() if not k.endswith('_run')}
        variants.update(commanded_wfail=common + 4 * command, geo=common + 4 * cost)
        for j in range(4):
            variants[f'lambda_{(j+1)/4}'] = common + 4 * grid[:, j]
        result[f'{name}_lambda'] = np.unique(lam).tolist()
        for first in [0, 1]:
            choices = {k: v[:, first:].argmin(1) + first for k, v in variants.items()}
            # Full-block comparison only, excluding any candidate set with partial hits.
            terminal = actual_cost[:, :, arm].mean(-1)
            best = terminal[:, first:].min(1)
            result[f'{name}_hilbert_regret_first{first}'] = {
                k: summarize(terminal[idx, c] - best, ip) for k, c in choices.items()
            }
            for policy, target in [('flat', y), ('hier', yh)]:
                vec = {k: target[idx, c, arm] for k, c in choices.items()}
                om = vec[name + '_mean_cost']
                for other in [
                    'stale_mean_cost',
                    'adapted_mean_cost',
                    'matched_mean_cost',
                    'flow_mean_cost',
                    'ens_mean_cost',
                ]:
                    vec['om_minus_' + other] = om - vec[other]
                vec['om_minus_geo'] = om - vec['geo']
                vec['om_minus_command'] = om - vec['commanded_wfail']
                vec['geometry_contrast'] = vec['geo'] - 0.8 * om - 0.2 * vec['commanded_wfail']
                result[f'{name}_{policy}_first{first}'] = {
                    k: summarize(x, hip if policy == 'hier' else ip) for k, x in vec.items()
                }
    gain = y[:, :, 2] - y[:, :, 1]
    result['m8_minus_m1'] = {
        k: summarize(x, ip)
        for k, x in [
            ('direct', gain[:, 0]),
            ('direct_within_radius', np.where(d[:, 0] < run['radius'], gain[:, 0], np.nan)),
            ('direct_outside_radius', np.where(d[:, 0] >= run['radius'], gain[:, 0], np.nan)),
            ('fm', gain[:, 1:].mean(1)),
            (
                'highest_unc_fm_minus_uniform',
                gain[idx, 1 + uncertainty[:, 1:].argmax(1)] - gain[:, 1:].mean(1),
            ),
        ]
    }
    (ROOT.parent / 'scores.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
