"""Validate and summarize paired stage 1 arrays. Run on the downloaded phase1/stage1 folder."""

from pathlib import Path
import csv
import json
from dataclasses import asdict

import numpy as np

from leom.collect_branches import sha
from leom.factorial import matrix
from scripts.stage1 import audit_folds
from scripts.phase1_check import rows

ROOT = Path('results/phase1')
STAGE = ROOT / 'stage1'
LABELS = [
    'Proposer uniform',
    'Proposer k2',
    'Cmd 8',
    'Geo 8',
    'OM 8',
    'Cmd 64',
    'Geo 64',
    'OM 64',
    'Cmd 768',
    'Geo 768',
    'OM 768',
    'Cmd/Cmd',
    'Geo/Geo',
    'Cmd/OM',
    'OM/Cmd',
    'OM/OM',
    'Ensemble',
    'M8 matched',
]


def write(name, records):
    with (STAGE / name).open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def paired(arm, ref):
    assert arm['episodes'] == ref['episodes'] and arm['starts'] == ref['starts']
    assert len(arm['episode_successes']) == 1000 and set(arm['episode_successes']) <= {0, 1}


def validate(h, t, record, arm, *, rows_per_search=None):
    block, lane = np.nonzero(t['new'].T)[::-1]
    for key in ['snap', 'slot', 'contact', 'tau', 'p_fail', 'predicted', 'depth']:
        np.testing.assert_array_equal(
            t[key][block, lane], h['selected_prefix_depth' if key == 'depth' else key]
        )
    assert np.array_equal(block, h['block']) and np.array_equal(lane, h['lane'])
    assert len(np.unique(lane)) == len(record['episodes']) and len(lane) == sum(x['all']['hops'] for x in record['metrics'])
    assert np.array_equal(np.bincount(lane, weights=h['task_hit']), record['episode_successes'])
    duration = np.bincount(lane, weights=h['steps'])
    assert np.all((duration > 0) & (duration <= 300))
    assert (duration[np.array(record['episode_successes']) == 0] == 300).all()
    assert np.array_equal(np.ceil(duration / 5), t['live'].sum(0))
    assert np.array_equal(h['direct_selection'], h['slot'] == 0)
    assert np.array_equal(h['timeout'], h['real_hop_success'] == 0)
    assert np.array_equal(h['direct_timeout'], h['timeout'] & h['direct_selection'])
    assert np.array_equal(h['complete'], np.isfinite(h['real_hop_success']))
    assert np.array_equal(np.isfinite(h['realized']), h['complete'])
    assert (h['steps'][h['timeout']] == 40).all()
    searched = h['slot'] >= 0
    for k in ('tau', 'p_fail', 'predicted'):
        assert np.array_equal(searched, np.isfinite(h[k]))
    assert ((h['p_fail'][searched] >= 0) & (h['p_fail'][searched] <= 1)).all()
    assert np.array_equal(searched, ~h['snap'] & (arm.width > 1))
    rows = arm.width * arm.depth if rows_per_search is None else rows_per_search
    assert record['option_rows'] == int(searched.sum()) * rows
    assert (h['selected_prefix_depth'][searched] >= 1).all() and (
        h['selected_prefix_depth'] <= arm.depth
    ).all()


def aggregate(j, arm, h, t, scope):
    use = {'all': np.ones_like(h['contact']), 'active': h['contact'], 'free': ~h['contact']}[scope]
    obs = h['complete'] & use
    search = use & (h['slot'] >= 0)
    paired_obs = search & obs
    direct = search & h['direct_selection']

    def mean(v, mask, scale=1):
        return float(v[mask].mean()) * scale if mask.any() else None

    def pct(v, mask):
        return mean(v, mask, 100)

    return dict(
        arm=j + 1,
        label=LABELS[j],
        scope=scope,
        hops=int(use.sum()),
        complete=int(obs.sum()),
        searches=int(search.sum()),
        forced_snaps=int((use & h['snap']).sum()),
        direct_count=int(direct.sum()),
        direct_complete=int((direct & obs).sum()),
        direct_timeouts=int((use & h['direct_timeout']).sum()),
        selected_direct_pct=pct(direct, search),
        direct_or_snap_pct=pct(direct | h['snap'], use),
        direct_timeout_pct=pct(h['timeout'], direct & obs),
        real_hop_success_pct=pct(h['real_hop_success'], obs),
        searched_success_pct=pct(h['real_hop_success'], paired_obs),
        selected_prefix=mean(h['selected_prefix_depth'], search),
        deeper_pct=pct(h['selected_prefix_depth'] > 1, search),
        paired_n=int(paired_obs.sum()),
        realized_all=mean(h['realized'], obs),
        realized=mean(h['realized'], paired_obs),
        predicted=mean(h['predicted'], paired_obs),
        realized_minus_predicted=mean(h['realized_minus_predicted'], paired_obs),
        predicted_fail_pct=mean(h['p_fail'], paired_obs, 100),
        actual_fail_pct=pct(h['timeout'], paired_obs),
        mean_tau=mean(h['tau'], paired_obs),
        mean_blocks=mean(h['steps'], paired_obs, 0.2),
        task_hits=int((use & h['task_hit']).sum()),
    )


def main():
    ref = json.loads((ROOT / 'eval/flat8/pusht/episodes/pi_flat8_s0.json').read_text())
    fit = ROOT / 'geometry-folds.json'
    geometry = audit_folds(
        json.loads(fit.read_text()), rows(ROOT / 'cohort/anchors.jsonl'), ref['episodes']
    )
    _, groups = np.unique(ref['episodes'], return_inverse=True)
    counts = np.bincount(groups)
    rng = np.random.default_rng(20261217)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=10000).astype(
        float
    )
    sizes = weights @ counts

    def bootstrap(v):
        return weights @ np.bincount(groups, weights=v) / sizes

    def interval(v):
        return np.quantile(v, [0.025, 0.975]).tolist()

    metrics = []
    rates = []
    outcomes = {'flat8': np.array(ref['episode_successes'], float)}
    common = None
    checkpoint = None
    ratios = {}
    initial = {}
    first_table = []
    for j, arm in enumerate(matrix()):
        path = STAGE / arm.tag
        record = json.loads((path / 'episodes.json').read_text())
        paired(record, ref)
        assert record['arm'] == asdict(arm)
        assert record['geometry'] == geometry and record['geometry_sha256'] == sha(fit)
        assert record['split_sha256'] == ref['row']['split_sha256']
        identity = (
            record['code'],
            {p: v for p, v in record['hashes'].items() if p != record['reference']},
        )
        if common is None:
            common = identity
        assert common == identity
        if arm.model == 'adapted':
            key = record['hashes'][record['reference']]
            if checkpoint is None:
                checkpoint = key
            assert checkpoint == key
        if j in range(11, 16):
            assert (record['cfg']['w_tau'], record['cfg']['w_fail']) == (1.0, 5.0)
        t = dict(np.load(path / 'trace.npz'))
        h = dict(np.load(path / 'hops.npz'))
        validate(h, t, record, arm)
        outcomes[j] = np.array(record['episode_successes'], float)
        first = h['block'] == 0
        np.testing.assert_array_equal(h['lane'][first], np.arange(1000))
        initial[j] = {k: v[first] for k, v in h.items()}
        for key in ['snap', 'contact']:
            np.testing.assert_array_equal(initial[j][key], initial[0][key])
        for scope, mask in [
            ('all', first),
            ('active', first & h['contact']),
            ('free', first & ~h['contact']),
        ]:
            take = mask & ~h['snap']
            obs = take & h['complete']
            first_table.append(
                dict(
                    arm=j + 1,
                    label=LABELS[j],
                    scope=scope,
                    n=int(take.sum()),
                    complete=int(obs.sum()),
                    task_success_pct=100 * outcomes[j][h['lane'][take]].mean(),
                    direct_pct=100 * h['direct_selection'][take].mean() if j >= 2 else None,
                    mean_blocks=h['steps'][obs].mean() / 5,
                    predicted=h['predicted'][obs].mean() if j >= 2 else None,
                    realized=h['realized'][obs].mean(),
                    per_block=5 * h['realized'][obs].sum() / h['steps'][obs].sum(),
                    hop_success_pct=100 * h['real_hop_success'][obs].mean(),
                )
            )
        lo, hi = interval(100 * bootstrap(outcomes[j]))
        result = aggregate(j, arm, h, t, 'all')
        rates.append(
            dict(
                arm=j + 1,
                label=LABELS[j],
                width=arm.width,
                depth=arm.depth,
                successes=int(outcomes[j].sum()),
                success_pct=100 * outcomes[j].mean(),
                lo=lo,
                hi=hi,
                hops_per_start=len(h['lane']) / 1000,
                contact_pct=100 * t['contact'][t['live']].mean(),
                retreat_pct=100
                * np.mean(
                    [v['all']['retreat'] for v in record['metrics'] if v['all']['retreat'] is not None]
                ),
                predictor_rows=record['predictor_rows'],
                option_rows=record['option_rows'],
                **{
                    k: result[k]
                    for k in (
                        'selected_direct_pct',
                        'direct_timeout_pct',
                        'real_hop_success_pct',
                        'selected_prefix',
                        'realized_minus_predicted',
                    )
                },
            )
        )
        metrics.append(result)
        for scope, mask in [('active', h['contact']), ('free', ~h['contact'])]:
            metrics.append(aggregate(j, arm, h, t, scope))
            if j in (12, 15):
                for metric in ('real_hop_success', 'realized', 'realized_minus_predicted'):
                    take = mask & h['complete'] & (h['slot'] >= 0)
                    group = groups[h['lane'][take]]

                    def count(w=None):
                        return np.bincount(group, weights=w, minlength=len(counts))

                    num, den = count(h[metric][take]), count()
                    ratios[j, scope, metric] = (num.sum() / den.sum(), (weights @ num) / (weights @ den))
    write('initial.csv', first_table)
    first_contrasts = []
    for j, k in [(8, 2), (9, 3), (10, 4), (15, 12), (15, 0), (15, 10), (17, 15), (16, 17)]:
        for metric in ['task_success', 'realized', 'real_hop_success', 'steps', 'predicted']:
            if metric == 'predicted' and k == 0:
                continue
            left, right = initial[j], initial[k]
            mask = ~left['snap']
            if metric == 'task_success':
                delta = outcomes[j] - outcomes[k]
            else:
                mask = mask & left['complete'] & right['complete']
                delta = left[metric] - right[metric]
            parts = []
            for group, sel in [
                ('all', mask),
                ('active', mask & left['contact']),
                ('free', mask & ~left['contact']),
            ]:
                g = groups[sel]
                num = np.bincount(g, weights=delta[sel], minlength=len(counts))
                den = np.bincount(g, minlength=len(counts))
                vals = (weights @ num) / (weights @ den)
                avg = delta[sel].mean()
                parts.append((avg, vals))
                lo, hi = interval(vals)
                first_contrasts.append(
                    dict(
                        left=LABELS[j],
                        right=LABELS[k],
                        metric=metric,
                        scope=group,
                        n=int(sel.sum()),
                        delta=avg,
                        lo=lo,
                        hi=hi,
                    )
                )
            lo, hi = interval(parts[1][1] - parts[2][1])
            first_contrasts.append(
                dict(
                    left=LABELS[j],
                    right=LABELS[k],
                    metric=metric,
                    scope='interaction',
                    n=None,
                    delta=parts[1][0] - parts[2][0],
                    lo=lo,
                    hi=hi,
                )
            )
    write('initial-contrasts.csv', first_contrasts)
    contrasts = []

    def contrast(label, terms):
        x = sum(c * outcomes[k] for k, c in terms.items())
        lo, hi = interval(100 * bootstrap(x))
        contrasts.append(
            dict(
                contrast=label,
                pp=100 * x.mean(),
                lo=lo,
                hi=hi,
                equal_episode_pp=100 * (np.bincount(groups, weights=x) / counts).mean(),
                positive=int((x > 0).sum()),
                negative=int((x < 0).sum()),
            )
        )

    for j in range(18):
        contrast(f'{LABELS[j]} vs historical flat M8', {j: 1, 'flat8': -1})
    for j, k in [
        (0, 1),
        (15, 0),
        (16, 0),
        (17, 0),
        (12, 0),
        (11, 0),
        (10, 0),
        (15, 1),
        (15, 10),
        (15, 11),
        (15, 12),
        (15, 13),
        (15, 14),
        (13, 11),
        (14, 11),
        (17, 15),
        (16, 17),
        (16, 15),
        (4, 0),
        (4, 2),
        (4, 3),
        (7, 5),
        (7, 6),
        (10, 8),
        (10, 9),
        (8, 2),
        (9, 3),
        (10, 4),
        (12, 9),
        (11, 8),
    ]:
        contrast(f'{LABELS[j]} minus {LABELS[k]}', {j: 1, k: -1})
    contrast('width interaction OM vs Cmd', {10: 1, 8: -1, 4: -1, 2: 1})
    contrast('width interaction OM vs Geo', {10: 1, 9: -1, 4: -1, 3: 1})
    contrast('depth interaction OM vs Cmd', {15: 1, 11: -1, 10: -1, 8: 1})
    contrast('depth interaction OM vs Geo', {15: 1, 12: -1, 10: -1, 9: 1})
    contrast('terminal by transition', {15: 1, 13: -1, 14: -1, 11: 1})
    by_contact = []
    for metric in ('real_hop_success', 'realized', 'realized_minus_predicted'):
        diffs = []
        for scope in ('active', 'free'):
            delta = np.subtract(ratios[15, scope, metric][0], ratios[12, scope, metric][0])
            boot = ratios[15, scope, metric][1] - ratios[12, scope, metric][1]
            diffs.append((delta, boot))
            lo, hi = interval(boot)
            by_contact.append(dict(metric=metric, scope=scope, delta=delta, lo=lo, hi=hi))
        lo, hi = interval(diffs[0][1] - diffs[1][1])
        by_contact.append(
            dict(metric=metric, scope='active minus free', delta=diffs[0][0] - diffs[1][0], lo=lo, hi=hi)
        )
    for name, data in [
        ('rates.csv', rates),
        ('hop-diagnostics.csv', metrics),
        ('contrasts.csv', contrasts),
        ('contact-contrasts.csv', by_contact),
    ]:
        write(name, data)
    print('Validated', len(rates), 'arms on', len(groups), 'paired starts from', len(counts), 'episodes')


if __name__ == '__main__':
    main()
