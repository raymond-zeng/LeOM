"""Audit paired phase 2 outcomes and build exploratory cluster intervals."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np

from leom.factorial import matrix
from scripts.phase2 import batch
from scripts.stage1_report import STAGE, validate, aggregate

OUT = Path('results/phase2')


def weights(source, goal=None, n=10000):
    """Paired start-weighted cluster bootstrap, crossed for disjoint endpoint pools."""
    rng = np.random.default_rng(724)
    w = np.ones((n, len(source)), dtype=np.float32)
    for ids in [source] if goal is None else [source, goal]:
        _, inv = np.unique(ids, return_inverse=True)
        k = int(inv.max()) + 1
        w *= rng.multinomial(k, np.ones(k) / k, size=n)[:, inv]
    return w / w.sum(1, keepdims=True)


def audit(arms,partial=False):
    ref, models, code = None, {}, {}
    rates, scores = [], {}
    for key, group, arm in arms:
        path = (OUT / group if group else STAGE) / arm.tag
        if partial and not (path/'episodes.json').is_file():
            print('Unavailable',key)
            continue
        rec = json.loads((path / 'episodes.json').read_text())
        assert rec['arm'] == asdict(arm)
        cohort = [rec.get(k) for k in ('episodes','starts','goal_episodes','goal_starts',
                                       'split_sha256','geometry_sha256','geometry')]
        if ref is None:
            ref = cohort
        assert ref == cohort
        if group:
            assert rec['group'] == group
            if arm.model == 'cal':
                if partial and 'calibration_episodes' not in rec['calibration']:
                    key = 'cal_shared_pool'
                    cal_ids = None
                else:
                    cal_ids = rec['calibration']['calibration_episodes']
                    assert cal_ids and set(cal_ids).isdisjoint(rec['episodes'])
                for k,v in rec['code'].items():
                    if not k.startswith('scripts/'):
                        assert code['phase2'][k] == v
            else:
                assert code.setdefault('phase2',rec['code']) == rec['code']
        for name, digest in rec['hashes'].items():
            assert models.setdefault(name, digest) == digest
        y = np.array(rec['episode_successes'])
        assert len(y) == (500 if ref[2] else 1000) and set(y) <= {0,1}
        scores[key] = y
        with np.load(path / 'trace.npz') as f, np.load(path / 'hops.npz') as g:
            t, h = dict(f), dict(g)
        assert t['episodes'].tolist() == ref[0] and t['starts'].tolist() == ref[1]
        validate(h, t, rec, arm)
        r = aggregate(0, arm, h, t, 'all')
        first = (h['block']==0) & ~h['snap'] & h['complete']
        r.update(first_n=int(first.sum()), first_timeout_pct=100*h['timeout'][first].mean(),
                 first_blocks=h['steps'][first].mean()/5, first_progress=h['realized'][first].mean(),
                 first_failure_score_pct=100*h['p_fail'][first].mean() if arm.width>1 else None)
        rates.append(dict(name=key, success=100*y.mean(), predictor=rec['predictor_rows'],
                          queries=rec['option_rows'], **{k:v for k,v in r.items()
                          if k not in ('label','scope','arm')}))
    if ref[2]:
        assert set(ref[0]).isdisjoint(ref[2])
    print(len(set(ref[0])), 'source episodes,', len(set(ref[2] or [])), 'goal episodes')
    return scores, weights(ref[0], ref[2]), rates


def save(name, data):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    partial = parser.parse_args().partial
    arms = batch()
    base = [('uniform',0), ('fixed2',1), ('adapted8',4), ('adapted64',7), ('adapted768',10),
            ('adapted5',15), ('ensemble5',16), ('matched5',17)]
    names = ['fixed4','fixed6','fixed8','ensemble8','ensemble64','ensemble768',
             'ens_land','ens_cost','cal','lcb']
    methods = ['fixed2','uniform','geo','matched','ensemble']
    xnames = ['flat','retrieve'] + [p+m for p in ('offline_', 'stitched_') for m in methods]
    y, w, rates = audit([(k,'',matrix()[i]) for k,i in base]+
                         [(k,*arm) for k,arm in zip(names,arms[:10],strict=True)], partial)
    contrasts = []
    def add(a,b,c=None,d=None):
        if partial and any(k is not None and k not in y for k in (a,b,c,d)):
            return
        delta = y[a]-y[b]
        label = f'{a} - {b}'
        if c:
            delta -= y[c]-y[d]
            label += f' - ({c} - {d})'
        lo,hi = np.quantile(w@delta.astype(np.float32),[.025,.975])
        contrasts.append(dict(contrast=label, pp=100*delta.mean(),lo=100*lo,hi=100*hi))
    for k in names[:6]:
        add(k,'uniform')
    for k in ['ens_land','ens_cost','cal','ensemble5']:
        add(k,'matched5')
        if k!='ensemble5':
            add('ensemble5',k)
    add('lcb','ensemble5')
    add('cal','uniform')
    if 'cal_shared_pool' in y:
        add('cal_shared_pool','matched5')
    add('ensemble5','uniform')
    add('ensemble5','ens_land','ens_cost','matched5')
    add('ensemble768','ensemble8')
    add('ensemble5','ensemble768')
    add('ensemble768','ensemble8','adapted768','adapted8')
    y, w, cross = audit([(k,*arm) for k,arm in zip(xnames,arms[10:],strict=True)], partial)
    add('stitched_ensemble','offline_uniform')
    for p in ['offline_', 'stitched_']:
        for k in methods:
            add(p+k,'flat')
            if k!='uniform':
                add(p+k,p+'uniform')
        add(p+'ensemble',p+'geo')
        add(p+'ensemble',p+'matched')
        add(p+'uniform','retrieve')
    for k in methods:
        add('stitched_'+k,'offline_'+k)
    add('stitched_ensemble','stitched_uniform','offline_ensemble','offline_uniform')
    save('rates.csv',rates+cross)
    save('contrasts.csv',contrasts)


if __name__ == '__main__':
    main()
