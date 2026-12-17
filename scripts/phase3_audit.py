"""Audit paired PushT search experiments and the archived first decisions."""
import csv
import json
from pathlib import Path

import numpy as np

from scripts.phase2_report import STAGE, OUT, weights

DEST = Path("results/phase3")


def first(directory):
    with np.load(directory / "hops.npz") as h:
        start = h["block"] == 0
        np.testing.assert_array_equal(h["lane"][start], np.arange(1000))
        use = start & ~h["snap"]
        assert use.sum() == 996 and h["complete"][use].all()
        assert (h["slot"][use] >= 0).all()
        idx = h["lane"][use]
        obs = dict(blocks=h["steps"][use] / 5, predicted_failure_pct=100*h["p_fail"][use],
                   timeout_pct=100*h["timeout"][use], progress=h["realized"][use],
                   progress_error=h["realized_minus_predicted"][use],
                   direct_pct=100*h["direct_selection"][use])
    return json.loads((directory/"episodes.json").read_text()), idx, obs



def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return dict(n=len(values), mean=float(values.mean()),
                quantiles=np.quantile(values, [.1, .5, .9]).tolist())


def continuation_summary(t, mask):
    """Keep decision-level distributions. Zero noise has no finite signal/noise ratio."""
    from leom.factorial import Continuations
    r = {k: distribution(t[k][mask]) for k in Continuations.fields}
    mc = t['mc_var'][mask]
    if np.isfinite(mc).any():
        r['sigma_mc'] = distribution(np.sqrt(mc))
        good = mc > 0
        r['zero_mc'] = int((mc == 0).sum())
        for key in ('mean_b_var', 'mean_d_var'):
            ratios = t[key][mask][good] / mc[good]
            r[key + '_over_mc'] = distribution(ratios)
            # Approximate finite-M bias for independent suffixes and population Var_i.
            n = t['valid_roots'][mask][good]
            r[key + '_corrected_over_mc'] = distribution(ratios - (1 - 1/n)/8)
    return r


def arm_audit(directory, record, run, first_indices=None):
    with np.load(directory/'hops.npz') as h, np.load(directory/'trace.npz') as t:
        from scripts.stage1_report import validate
        h, t = dict(h), dict(t)
        validate(h, t, record, run.arm, rows_per_search=run.rows)
        for key in ('episodes','starts'):
            np.testing.assert_array_equal(t[key],record[key])
        use = h['block'] == 0
        np.testing.assert_array_equal(h['lane'][use], np.arange(1000))
        use &= ~h['snap']
        if first_indices is not None:
            np.testing.assert_array_equal(h['lane'][use], first_indices)
        valid = use & h['complete']
        searched = t['slot'] >= 0
        assert int(searched.sum()) * run.rows == record['option_rows']
        np.testing.assert_array_equal(np.bincount(h['lane'],weights=h['task_hit']),
                                      record['episode_successes'])
        result = dict(success_pct=100*np.mean(record['episode_successes']),
                      first_n=int(use.sum()), complete=int(valid.sum()),
                      first_hist=np.bincount((h['steps'][valid]//5).astype(int),minlength=9)[1:].tolist(),
                      first_blocks=float(h['steps'][valid].mean()/5),
                      timeout_pct=float(100*h['timeout'][valid].mean()),
                      progress=float(h['realized'][valid].mean()))
        result.update(hops=len(h['lane']), observed=int(h['complete'].sum()),
                      option_rows=record['option_rows'], predictor_rows=record['predictor_rows'])
        if run.cross:
            y = np.array(record['episode_successes'])
            result.update(old_pct=100*y[:500].mean(),added_pct=100*y[500:].mean())
        if run.arm.width > 1:
            obs = h['complete'] & (h['slot']>=0)
            result.update(all_searched_failure_pct=float(100*h['p_fail'][obs].mean()),
                          all_searched_timeout_pct=float(100*h['timeout'][obs].mean()))
            result.update(failure_pct=float(100*h['p_fail'][valid].mean()),
                          progress_error=float(h['realized_minus_predicted'][valid].mean()),
                          first_stats=continuation_summary(t, (0, searched[0])),
                          all_stats=continuation_summary(t, searched))
    return result


def compare_campaign(root, nominal, indices, k5):
    from scripts.phase3 import batch, digest_pairs
    from dataclasses import asdict
    report = dict(arms={}, contrasts={}, missing=[])
    pool = json.loads((root/'pool.json').read_text())
    calibration = json.loads((root/'cross_fit.json').read_text())
    if set(pool['calibration_episodes']) != set(calibration['calibration_episodes']):
        raise ValueError('different calibration pools')
    reference = np.asarray(k5['episode_successes'])
    scores = {'k5':reference}
    for name,path in [('uniform',STAGE/'proposer_s1_k1_uniform_none'),
                      ('matched',STAGE/'matched_s768_k5_om_om')]:
        row = json.loads((path/'episodes.json').read_text())
        assert [row['episodes'],row['starts']]==nominal
        scores[name] = np.asarray(row['episode_successes'])
    cross = {}
    code = {}
    assert pool['nominal']==digest_pairs(nominal)
    assert set(pool['calibration_episodes']).isdisjoint(nominal[0])
    for prior in (k5,row):
        assert all(calibration['hashes'][k]==v for k,v in prior['hashes'].items())
    for run in batch():
        path = root/('cross' if run.cross else 'nominal')/run.name
        if not (path/'episodes.json').exists():
            report['missing'].append(run.name)
            continue
        row = json.loads((path/'episodes.json').read_text())
        assert row['run']==asdict(run) and row['split_sha256']==pool['split']
        assert len(row['episode_successes']) == 1000
        cfg = row['cfg']
        assert cfg['w_fail'] == run.weight and cfg['n_hops'] == run.arm.depth
        assert cfg['samples'] == run.arm.width and cfg['iters'] == 1
        assert cfg['goal_snap'] and cfg['w_dist']==4 and cfg['w_tau']==1 and cfg['eps']==10.21
        assert code.setdefault('digest',row['code']) == row['code']
        assert all(calibration['hashes'][k]==v for k,v in row['hashes'].items())
        data = [row[k] for k in ('episodes','starts','goal_episodes','goal_starts')]
        if run.transform != 'raw':
            fit = calibration[run.arm.model]
            assert row['calibration']['alpha']==0.
            assert row['calibration']['bias']==(0 if run.transform=='temperature' else fit['cal_bias'])
            assert row['calibration']['scale']==(1 if run.transform=='bias' else fit['cal_scale'])
            assert row['calibration']['hops_sha256']==calibration['hops_sha256']
        if run.cross:
            assert digest_pairs(data)==pool['cohort']
            assert set(data[0]).isdisjoint(data[2])
            assert set(data[0]+data[2]).isdisjoint(pool['calibration_episodes'])
            cross[run.name] = np.asarray(row['episode_successes'])
            src, dst = data[0], data[2]
        else:
            assert data[:2]==nominal
            scores[run.name] = np.asarray(row['episode_successes'])
        result = arm_audit(path,row,run,None if run.cross else indices)
        report['arms'][run.name] = result

    def compare(label,d,w):
        report['contrasts'][label] = dict(delta_pp=100*d.mean(),
            ci_pp=(100*np.quantile(w@d.astype(np.float32),[.025,.975])).tolist())

    w = weights(nominal[0])
    for name in sorted(scores.keys() - {'uniform','k5','matched'}):
        for ref in ['k5','uniform','matched']:
            compare(name+' - '+ref,scores[name]-scores[ref],w)
    for a,b in [('ens_96x8','ens_96x1'),('full_s768','full_s8'),('raw_s768','raw_s8'),
                ('ens_shuffle_k','ens_shuffle')]+[(f'full_s{s}',f'raw_s{s}') for s in (8,64,768)]:
        if a in scores and b in scores:
            compare(a+' - '+b,scores[a]-scores[b],w)
    if {'full_s768','raw_s768','full_k5'} <= scores.keys():
        compare('calibration x depth',scores['full_k5']-scores['matched']
                -scores['full_s768']+scores['raw_s768'],w)
        compare('full_k5 - full_s768',scores['full_k5']-scores['full_s768'],w)
        for name in ['temperature','bias','weight15','weight50','weight150']:
            if name in scores:
                compare('full_k5 - '+name,scores['full_k5']-scores[name],w)
    if {'full_s768','full_s8','raw_s768','raw_s8'} <= scores.keys():
        compare('calibration x width',scores['full_s768']-scores['full_s8']
                -scores['raw_s768']+scores['raw_s8'],w)
    if {'ens_96x8','ens_96x1','ens_768x8'} <= scores.keys():
        compare('averaging x width',scores['ens_768x8']-reference
                -scores['ens_96x8']+scores['ens_96x1'],w)
    for name in ('ens_shuffle','ens_shuffle_k','ens_mc_noise'):
        if name not in scores:
            continue
        low = lambda ref: report['contrasts'][name+' - '+ref]['ci_pp'][0]
        rank = report['arms'][name]['first_stats']['root_percentile']['mean']
        report['arms'][name]['recovery_gate'] = dict(
            clears_uniform=bool(low('uniform')>0),
            within_two_pp=bool(low('k5')>-2), retains_selection=bool(rank<.40))
    if 'ens_cap4' in scores:
        with np.load(STAGE/'ens_s768_k5_om_om/trace.npz') as t:
            far = t['value'][0,indices] >= np.median(t['value'][0,indices])
        _,_,obs = first(STAGE/'ens_s768_k5_om_om')
        baseline = np.bincount(obs['blocks'].astype(int),minlength=9)[1:]
        cap = np.array(report['arms']['ens_cap4']['first_hist'])
        report['cap_tv'] = float(abs(cap/cap.sum() - baseline/baseline.sum()).sum()/2)
        for label,subset in [('all8',obs['blocks']==8), ('far8',far & (obs['blocks']==8))]:
            idx = indices[subset]
            d = scores['ens_cap4'][idx]-reference[idx]
            report[label] = dict(n=len(idx),wins=int((d>0).sum()),losses=int((d<0).sum()))
    if cross:
        for label,sub in [('pooled',slice(None)),('old',slice(500)),('added',slice(500,None))]:
            w = weights(src[sub],dst[sub])
            for a in ('cross_single_cal','cross_ensemble_cal','cross_ensemble','cross_single'):
                for b in cross:
                    if a in cross and b!=a:
                        compare(label+' '+a+' - '+b,(cross[a]-cross[b])[sub],w)
    if not report['missing']:
        for left,right in [('ens_768x8','ens_mc_noise'),('ens_shuffle','ens_shuffle_k')]:
            with np.load(root/'nominal'/left/'trace.npz') as l, np.load(root/'nominal'/right/'trace.npz') as r:
                for key in ['suffix_sd','root_sd','mc_var','corr_a_d']:
                    np.testing.assert_allclose(l[key][0],r[key][0],rtol=1e-5,atol=1e-8)
        tables = []
        for name,item in report['arms'].items():
            data = {k:v for k,v in item.items() if np.isscalar(v)}
            for i,n in enumerate(item['first_hist'],1):
                data[f'blocks_{i}'] = n
            for k,v in item.get('first_stats',{}).items():
                if isinstance(v,dict):
                    data['first_mean_'+k] = v['mean']
            tables.append(dict(arm=name,**data))
        for filename, rows in [('rates.csv',tables),('contrasts.csv',
                [dict(contrast=k,pp=v['delta_pp'],lo=v['ci_pp'][0],hi=v['ci_pp'][1])
                 for k,v in report['contrasts'].items()])]:
            with (root/filename).open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                        lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
    (root/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(len(report['arms']), 'completed Phase 3 arms, missing', report['missing'])

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign',type=Path)
    args = parser.parse_args()
    a, i, x = first(OUT / "nominal/ens_s768_k1_om_om")
    b, j, y = first(STAGE / "ens_s768_k5_om_om")
    np.testing.assert_array_equal(i, j)
    for k in ("episodes", "starts", "split_sha256", "hashes"):
        assert a[k] == b[k]
    assert {k:v for k,v in a["cfg"].items() if k!="n_hops"} == {
        k:v for k,v in b["cfg"].items() if k!="n_hops"}
    episodes = np.array(a["episodes"])[i]
    w = weights(episodes)
    report = dict(n=len(i), clusters=len(set(episodes)))
    for k in x:
        d = y[k].astype(float) - x[k]
        report[k] = dict(k1=float(x[k].mean()), k5=float(y[k].mean()),
                         delta=float(d.mean()), ci=np.quantile(w@d, [.025,.975]).tolist())
    report['timeouts_only_k1'] = int(((x['timeout_pct']>0)&(y['timeout_pct']==0)).sum())
    report['timeouts_only_k5'] = int(((y['timeout_pct']>0)&(x['timeout_pct']==0)).sum())
    for name, obs in [('k1',x),('k5',y)]:
        report[name+'_progress_per_block'] = float(obs['progress'].sum()/obs['blocks'].sum())
        report[name+'_block_counts'] = np.bincount(obs['blocks'].astype(int), minlength=9)[1:].tolist()
    result = json.dumps(report, indent=2)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'first.json').write_text(result+'\n')
    print(result)
    if args.campaign:
        compare_campaign(args.campaign,[a["episodes"],a["starts"]],i,b)


if __name__ == '__main__':
    main()
