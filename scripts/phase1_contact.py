"""Paired M8 contact contrasts and fold-specific geometry coefficients."""

import json
from pathlib import Path
import numpy as np
from scripts.phase1_range import stats

ROOT = Path('results/phase1')


def main():
    a = dict(np.load(ROOT / 'paired.npz'))
    entries = list(map(json.loads, (ROOT / 'cohort/anchors.jsonl').read_text().splitlines()))
    assert [e['anchor_id'] for e in entries] == a['anchor_id'].tolist()
    y = a['continuations'][:, :, 2].mean(-1)
    i = np.arange(len(y))
    active = np.char.startswith(a['cell'], 'active')
    valid = np.isfinite(a['actual'][:, :, 2]).all((1, 2))
    adapted = y[i, a['adapted_mean_cost'].argmin(1)]
    observed = y[i, a['actual'][:, :, 2].mean(-1).argmin(1)]
    out = {
        'adapted_minus_observed': stats((adapted - observed)[valid]),
        'adapted_minus_random_complete': stats((adapted - y[:, 1:].mean(1))[valid]),
    }
    for first in [0, 1]:

        def pick(s):
            return y[i, first + s[:, first:].argmin(1)]

        for fixed in (False, True):
            base = pick(a['matched_geo'])
            for model in ['stale', 'adapted', 'matched', 'flow', 'ens']:
                score = a[model + '_mean_cost']
                if fixed:
                    score = score - a[model + '_run'] + a['matched_run']
                delta = pick(score) - base
                rng = np.random.default_rng(439)
                draws = [
                    rng.choice(v, (20000, len(v))).mean(1)
                    for cell in sorted(set(a['cell']))
                    for v in [delta[a['cell'] == cell]]
                ]
                interaction = (draws[0] + draws[1] - draws[2] - draws[3]) / 2
                out[f'{first}_{int(fixed)}_{model}'] = dict(
                    active=stats(delta[active]),
                    free=stats(delta[~active]),
                    interaction=float(delta[active].mean() - delta[~active].mean()),
                    ci=np.quantile(interaction, [0.025, 0.975]).tolist(),
                )
    (ROOT / 'contact.json').write_text(json.dumps(out, indent=2))
    fold = np.random.default_rng(409).permutation(len(y)) % 5
    inside = np.array([e['goal_distance'] < 10.21 for e in entries])
    coeff = []
    for f in range(5):
        values = np.unique(a['matched_lambda'][fold == f])
        assert len(values) == 2
        outside = np.unique(a['matched_lambda'][(fold == f) & ~inside, 0])
        assert len(outside) == 1
        (inner,) = values[values != outside[0]]
        assert np.all(a['matched_lambda'][(fold == f) & inside, 0] == inner)
        coeff.append([float(outside[0]), float(inner)])
    (ROOT / 'geometry-folds.json').write_text(
        json.dumps(
            dict(coefficients=coeff, folds=dict(zip(map(str, a['episode']), fold.tolist()))), indent=2
        )
    )


if __name__ == '__main__':
    main()
