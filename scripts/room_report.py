"""Paired task contrasts and post-selection calibration on completed non-snap hops."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scripts.phase2_report import weights

P = Path('results/phase3')
R = Path('results/tworoom_pilot')


def load(path):
    return json.loads(path.read_text())


def metrics(path, success):
    with np.load(path) as f:
        h = dict(f)
    lane = h['lane']
    np.testing.assert_array_equal(np.bincount(lane, weights=h['task_hit']), success)
    valid = ~h['snap'] & h['complete']
    if not valid.any():
        raise ValueError('no resolved commands')

    def summary(m):
        predicted = h['p_fail'][m]
        return dict(n=int(m.sum()), steps=float(h['steps'][m].mean()),
                    failure_pct=float(predicted.mean()*100) if np.isfinite(predicted).all() else None,
                    timeout_pct=float(h['timeout'][m].mean()*100))

    return dict(success_pct=100*success.mean(), censored=int((~h['snap'] & ~h['complete']).sum()),
                completed=summary(valid), first=summary(valid & (h['block'] == 0)))


def contrast(w, x):
    bounds = np.percentile(w @ x, [2.5, 97.5])
    return (np.r_[x.mean(), bounds]*100).round(3).tolist()


def compare_first(stage1, phase3):
    pairs, outcomes, slots = [], [], []
    for folder in (Path('results/phase1/stage1')/stage1, P/'nominal'/phase3):
        d = load(folder/'episodes.json')
        pairs.append((d['episodes'], d['starts']))
        outcomes.append(np.array(d['episode_successes'], bool))
        with np.load(folder/'hops.npz') as h:
            m = (h['block'] == 0) & ~h['snap']
            slots.append(dict(zip(h['lane'][m], h['slot'][m])))
    assert pairs[0] == pairs[1] and slots[0].keys() == slots[1].keys()
    a, b = outcomes
    changed = [i for i in slots[0] if slots[0][i] != slots[1][i]]
    return dict(non_snap=len(slots[0]), changed_slot=len(changed),
                wins=int((b & ~a).sum()), losses=int((a & ~b).sum()),
                net_wins_changed_slot=int(b[changed].sum()-a[changed].sum()))


def cross():
    fit = load(P/'cross_fit.json')
    bias = load(P/'nominal/bias/episodes.json')['calibration']
    assert bias['scale'] == 1 and np.isclose(bias['bias'], fit['matched']['cal_bias'])
    out = dict(bias=bias['bias'], tail_weight=5*np.exp(-bias['bias']))
    out['bias_vs_raw'] = compare_first('matched_s768_k5_om_om', 'bias')
    out['mean8_vs_one'] = compare_first('ens_s768_k5_om_om', 'ens_768x8')
    pairs = None
    for name in ['single','single_cal','ensemble','ensemble_cal','geo','uniform']:
        folder = P/'cross'/('cross_'+name)
        d = load(folder/'episodes.json')
        current = [d[k] for k in ('episodes','starts','goal_episodes','goal_starts')]
        if pairs is not None:
            assert pairs == current
        pairs = current
        out[name] = metrics(folder/'hops.npz', np.array(d['episode_successes'], float))
    return out


def room():
    fit = load(R/'fit.json')
    digest = hashlib.sha256((R/'fit.json').read_bytes()).hexdigest()
    ref = load(R/'uniform.json')
    assert len(ref['episodes']) == 500 and fit['n'] == 8192
    assert set(fit['provenance']['calibration_ids']).isdisjoint(ref['episodes'])
    w = weights(ref['episodes'])
    y, out, effects, timeout = {}, {}, {}, {}
    for arm in ['uniform','raw1','raw5','cal1','cal5']:
        d = load(R/f'{arm}.json')
        assert d['name'] == arm and d['provenance'] == fit['provenance']
        assert d['episodes'] == ref['episodes'] and d['starts'] == ref['starts']
        assert d['fit'] == (digest if arm.startswith('cal') else None)
        y[arm] = np.array(d['success'], float)
        out[arm] = dict(metrics(R/f'{arm}.npz', y[arm]), rows=d['rows'])
        with np.load(R/f'{arm}.npz') as h:
            m = h['block'] == 0
            np.testing.assert_array_equal(h['lane'][m], np.arange(500))
            assert not h['snap'][m].any() and (h['complete'][m] | h['task_hit'][m]).all()
            timeout[arm] = h['timeout'][m].astype(float)
            out[arm]['first_timeouts_per_500'] = int(timeout[arm].sum())
            out[arm]['first_censored_successes'] = int((~h['complete'][m]).sum())
            out[arm]['first_direct'] = int(h['direct_selection'][m].sum())
        if arm != 'uniform':
            effects[arm+'-uniform'] = contrast(w, y[arm]-y['uniform'])
    for k in '15':
        effects['cal-raw_k'+k] = contrast(w, y['cal'+k]-y['raw'+k])
    for name in ['raw','cal']:
        effects[name+'_first_timeout_depth'] = contrast(w, timeout[name+'5']-timeout[name+'1'])
        effects[name+'_depth'] = contrast(w, y[name+'5']-y[name+'1'])
    effects['interaction'] = contrast(w, y['cal5']-y['raw5']-y['cal1']+y['raw1'])
    return dict(arms=out, paired_pp=effects, clusters=len(set(ref['episodes'])))


if __name__ == '__main__':
    for name, fn in [('cross', cross), ('room', room)]:
        result = json.dumps(fn(), indent=2, allow_nan=False)
        print(result)
        (R/f'{name}_audit.json').write_text(result+'\n')
