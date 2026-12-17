"""Analyze the paired CPU export. Rates are fractions, errors are in native units."""

from pathlib import Path
from itertools import combinations
import json
import numpy as np


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return None
    rng = np.random.default_rng(449)
    bs = x[rng.integers(len(x), size=(5000, len(x)))].mean(1)
    return dict(n=len(x), mean=float(x.mean()), ci=np.quantile(bs, [0.025, 0.975]).tolist())


def average(x, axis):
    n = np.isfinite(x).sum(axis)
    return np.divide(np.nansum(x, axis), n, out=np.full(n.shape, np.nan), where=n > 0)


def split(y):
    # Average both directions of every 2+2 split. Uniform tie averaging.
    held = []
    for train in combinations(range(4), 2):
        fit = y[:, :, list(train)].mean(-1)
        test = y[:, :, [i for i in range(4) if i not in train]].mean(-1)
        ties = fit == fit.max(1, keepdims=True)
        held.append((test * ties).sum(1) / ties.sum(1))
    return np.mean(held, 0)


def audit(a, arm, name, first):
    n = len(a['cell'])
    i = np.arange(n)
    sub = a['hier_subset']
    cells = a['cell']
    raw = a['continuations'][:, :, arm]
    y = raw.mean(-1)
    yh = a['hier'][:, :, arm].mean(-1)
    cost = a['actual'][:, :, arm].mean(-1)
    complete = np.isfinite(cost[:, first:]).all(1)
    pos = a['err_pos_end'][:, :, arm].mean(-1)
    ang = a['err_angle_end'][:, :, arm].mean(-1)
    score = {m: a[m + '_mean_cost'] for m in ['stale', 'adapted', 'matched', 'flow', 'ens']}
    for m in ('flow', 'ens'):
        for field in ('mean_endpoint', 'upper_tail_cost'):
            score[m + '_' + field] = a[m + '_' + field]
    score.update(
        commanded=a[name + '_cmd'],
        commanded_wfail=a[name + '_run'] + 4 * a['command'],
        geo=a[name + '_geo'],
        observed=cost,
    )
    choices = {k: v[:, first:].argmin(1) + first for k, v in score.items()}
    choices['direct'] = np.zeros(n, int)
    table = {}
    vectors = {}
    for k, c in choices.items():
        pick = y[i, c].copy()
        if k == 'observed':
            pick[~complete] = np.nan
        vectors[k] = pick
        keep = np.isfinite(pick)
        table[k] = dict(
            flat=stats(pick),
            flat50=stats(pick[sub]),
            hier50=stats(yh[i, c][sub & keep]),
            flat_complete=stats(pick[complete]),
            hilbert50=stats(cost[i, c][sub & complete]),
            position50=stats(pos[i, c][sub & keep]),
            angle50=stats(ang[i, c][sub & keep]),
            direct=stats((c == 0)[keep]),
            k_fm=stats(a['k'][i, c][keep & (c > 0)]),
            steps=stats(a['steps'][i, c, arm].mean(1)[keep]),
            changed_vs_adapted=stats((c != choices['adapted'])[keep]),
        )
    for k, sl in [('random_fm', slice(1, None)), ('uniform_pool', slice(first, None))]:
        v = y[:, sl].mean(1)
        vectors[k] = v
        table[k] = dict(
            flat=stats(v),
            flat50=stats(v[sub]),
            hier50=stats(yh[:, sl].mean(1)[sub]),
            flat_complete=stats(v[complete]),
        )
    for k, c in choices.items():
        table[k]['minus_random'] = stats(vectors[k] - vectors['random_fm'])
        table[k]['minus_direct'] = stats(vectors[k] - vectors['direct'])
        table[k]['continuation_change'] = stats((yh[i, c] - vectors[k])[sub])
        table[k]['flat50_complete'] = stats(y[i, c][sub & complete])
        table[k]['hier50_complete'] = stats(yh[i, c][sub & complete])
    for k in ['matched', 'adapted', 'ens', 'flow']:
        table[k]['minus_split'] = stats(vectors[k] - split(raw[:, first:]))
    split_v = split(raw[:, first:])
    table['split_half'] = dict(
        flat=stats(split_v),
        flat50=stats(split_v[sub]),
        hier50=stats(split(a['hier'][sub, first:, arm])),
        flat_complete=stats(split_v[complete]),
    )
    table['in_sample_max'] = dict(flat=stats(y[:, first:].max(1)))
    diff = vectors[name] - vectors['geo']
    masks = {c: cells == c for c in np.unique(cells)}
    masks.update(
        active=np.char.startswith(cells, 'active'),
        free=np.char.startswith(cells, 'free'),
        all=np.ones(n, bool),
    )
    effects = {}
    for label, mask in masks.items():
        effects[label] = dict(
            om_geo=stats(diff[mask]),
            matched_adapted=stats((vectors['matched'] - vectors['adapted'])[mask]),
            om=stats(vectors[name][mask]),
            geo=stats(vectors['geo'][mask]),
        )
    for m in ('flow', 'ens'):
        for field in ('mean_endpoint', 'upper_tail_cost'):
            k = m + '_' + field
            table[k]['changed_vs_expected'] = stats(choices[k] != choices[m])
            table[k]['delta_vs_expected'] = stats(vectors[k] - vectors[m])
    forced = a['m8_blocks'][:, :, 2] > 0
    # Common fired draws prevent comparing outcomes on two different treated subsets.
    cm, ca = choices['matched'], choices['adapted']
    for label, mask in [
        ('both_fired', forced[i, cm] & forced[i, ca]),
        ('both_unfired', ~forced[i, cm] & ~forced[i, ca]),
    ]:
        delta = raw[i, cm] - raw[i, ca]
        effects[label] = dict(
            draws=int(mask.sum()), matched_adapted=stats(average(np.where(mask, delta, np.nan), 1))
        )
    # Preserve the original 50/50 proximity mix in each contact group.
    rng = np.random.default_rng(439)
    boots = []
    for cell in ('active_far', 'active_near', 'free_far', 'free_near'):
        v = diff[cells == cell]
        boots.append(rng.choice(v, (20000, len(v))).mean(1))
    contrast = (boots[0] + boots[1] - boots[2] - boots[3]) / 2
    effects['active_minus_free'] = dict(
        mean=float(diff[masks['active']].mean() - diff[masks['free']].mean()),
        ci=np.quantile(contrast, [0.025, 0.975]).tolist(),
    )
    hierarchical_diff = yh[i, choices[name]] - yh[i, choices['geo']]
    effects['continuation'] = dict(
        flat50=stats(diff[sub]),
        hier50=stats(hierarchical_diff[sub]),
        interaction=stats((hierarchical_diff - diff)[sub]),
    )
    return dict(
        table=table,
        effects=effects,
        split_minus_random=stats(split_v - vectors['random_fm']),
        observed_minus_random=stats(vectors['observed'] - vectors['random_fm']),
        om_minus_random=stats(vectors[name] - vectors['random_fm']),
    )


def main():
    root = Path('results/phase1')
    a = dict(np.load(root / 'paired.npz'))
    old = json.loads((root / 'scores.json').read_text())
    assert len(set(a['episode'])) == 200 and a['hier_subset'].sum() == 50
    assert np.isfinite(a['continuations']).all()
    index = [json.loads(x) for x in (root / 'cohort/anchors.jsonl').read_text().splitlines()]
    assert [x['anchor_id'] for x in index] == a['anchor_id'].tolist()
    assert np.isfinite(a['hier'][a['hier_subset']]).all()
    out = {}
    for first in [0, 1]:
        for arm, name in [(1, 'adapted'), (2, 'matched')]:
            key = f'{name}_flat_first{first}'
            r = audit(a, arm, name, first)
            out[key] = r
            for k in ['stale', 'adapted', 'matched', 'flow', 'ens', 'geo', 'commanded_wfail']:
                ref = k if k in ['geo', 'commanded_wfail'] else k + '_mean_cost'
                for col, pol in [('flat', 'flat'), ('hier50', 'hier')]:
                    np.testing.assert_allclose(
                        r['table'][k][col]['mean'], old[key.replace('flat', pol)][ref]['mean']
                    )
    gain = a['continuations'][:, :, 2] - a['continuations'][:, :, 1]
    fired = a['m8_blocks'][:, :, 2] > 0
    fm = np.broadcast_to(np.arange(8)[None, :, None] > 0, gain.shape)
    active = np.char.startswith(a['cell'], 'active')[:, None, None]
    out['routing'] = {}
    for k, mask in [
        ('all', np.ones_like(fm)),
        ('direct', ~fm),
        ('fm', fm),
        ('fm_fired', fm & fired),
        ('fm_unfired', fm & ~fired),
        ('fm_active', fm & active),
    ]:
        delta = gain[mask]
        err = a['matched_err'][:, :, 2] - a['adapted_err'][:, :, 2]
        out['routing'][k] = dict(
            draws=len(delta),
            rescues=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            net=float(delta.mean()),
            matched_minus_adapted_l2=stats(average(np.where(mask, err, np.nan), (1, 2))),
        )
    (root / 'range.json').write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
