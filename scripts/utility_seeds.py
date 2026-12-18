"""Fixed-L40S comparisons. Resample episodes after averaging seeds per start."""
import json
from pathlib import Path
import numpy as np

from scripts.phase2_report import weights
from scripts.room_report import contrast, load

ROOT = Path('results/utility')
NOMINAL = Path('results/phase3/nominal')


def report():
    ref = load(NOMINAL/'full_k5/episodes.json')
    w = weights(ref['episodes'])

    def y(path, seed, depth, cal):
        d = load(path/'episodes.json')
        for field in ('episodes','starts','hashes','split_sha256','reference'):
            assert ref[field] == d[field], field
        assert d.get('plan_seed',0) == seed
        assert 'L40S' in d.get('gpu','L40S')
        assert d['arm']['depth'] == depth and d['arm']['width'] == 768
        assert d['cfg']['w_fail']==5 and d['calibration']==(ref['calibration'] if cal else {})
        return np.array(d['episode_successes'],float)
    one = y(ROOT/'seed0/nominal/raw_s768',0,1,False)
    one_cal = y(NOMINAL/'full_s768',0,1,True)
    raw,cal = [],[]
    rows = {}
    for seed in range(3):
        base = ROOT/f'seed{seed}/nominal'
        r = y(base/'raw_k5',seed,5,False)
        c = y((base if seed else NOMINAL)/'full_k5',seed,5,True)
        rows[seed] = dict(raw_pct=round(r.mean()*100,2),cal_pct=round(c.mean()*100,2),
                          paired=contrast(w,c-r),wins=int((c>r).sum()),losses=int((c<r).sum()))
        raw.append(r)
        cal.append(c)
    return dict(k5=rows,mean_calibration=contrast(w,np.mean(cal,0)-np.mean(raw,0)),
                k1_raw_pct=100*one.mean(), k1_cal_pct=100*one_cal.mean(),
                seed0_k1=contrast(w,one_cal-one),seed0_interaction=contrast(w,cal[0]-raw[0]-one_cal+one))


if __name__=='__main__':
    print(json.dumps(report(),indent=2))
