"""Use signed progress per primitive action. Keep partial successes separate."""
import json
from scipy.stats import spearmanr
from pathlib import Path
import numpy as np

ROOT = Path('results/utility')


def audit():
    a = dict(np.load('results/phase1/paired.npz'))
    info = json.loads((ROOT/'start.json').read_text())
    h, pos = np.array([info[k] for k in a['anchor_id']]).T[:, :, None, None, None]
    steps = a['steps']
    arrived = a['arrived']
    assert len(set(a['episode'])) == 200 and arrived.shape == (200,8,3,4)
    early = (arrived == 0) & np.isfinite(a['first_hit_step'])
    assert np.all(steps[(arrived == 0) & ~early] == 40)
    assert np.all(np.isfinite(a['first_hit_step'][np.isnan(arrived)]))
    values = dict(hilbert=(h-a['actual'])/steps, position=(pos-a['err_pos_end'])/steps,
                  flow_success=a['continuations'], hier_success=a['hier'])
    for model in ['stale','adapted','matched','flow','ens']:
        pred = (a[model+'_mean_endpoint'] - a[model+'_run'])/4
        values[model+'_error'] = a[model+'_err']
        values[model+'_optimism'] = a['actual'] - pred[:,:,None,None]
    out = {}
    for ctrl, idx in zip(['all','mse','m1','m8'], [slice(None),0,1,2]):
        for group, sl in [('all',slice(None)), ('direct',0), ('fm',slice(1,None))]:
            sub = np.s_[:,sl,idx,:]
            v = arrived[sub]
            for label, mask in [('timeout',(v==0) & ~early[sub]),('early_hit',early[sub]),('arrival',v==1),('partial',np.isnan(v))]:
                row = dict(n=int(mask.sum()), anchors=int(mask.reshape(200,-1).any(1).sum()))
                for k,x in values.items():
                    y = x[sub][mask]
                    y = y[np.isfinite(y)]
                    if len(y):
                        row[k] = float(y.mean())
                        if k in ('hilbert','position'):
                            row[k+'_positive'] = float((y>0).mean())
                        if k == 'hier_success':
                            row['hier_n'] = len(y)
                out[f'{ctrl}_{group}_{label}'] = row
    # Compare stochastic outcomes for the identical M8 command, avoiding
    # direct-goal and horizon composition differences. This is descriptive.
    sub = np.s_[:,1:,2,:]
    t = (arrived[sub]==0) & ~early[sub]
    r = arrived[sub]==1
    valid = t.any(-1) & r.any(-1)
    mixed = dict(commands=int(valid.sum()), anchors=int(valid.any(-1).sum()))
    for k,x in values.items():
        y = x[sub][valid]
        def avg(mask):
            m = mask[valid]
            return np.where(m,y,0).sum(-1) / m.sum(-1)
        diff = avg(t) - avg(r)
        if np.isfinite(diff).any():
            mixed[k] = float(np.nanmean(diff))
    out['m8_fm_within_command_timeout_minus_arrival'] = mixed
    # The frozen selector export includes the same minimum-distance term
    # and duration in both scores. Subtract to recover clipped risk in nats.
    risk = (a['matched_run'] - (a['matched_cmd'] - 4*a['command']))/5
    risk = np.broadcast_to(risk[:,1:,None],t.shape)
    out['risk_vs_error_m8_fm'] = {}
    for label, mask in [('resolved',t|r), ('timeout',t), ('arrival',r)]:
        err = values['matched_error'][sub][mask]
        out['risk_vs_error_m8_fm'][label] = dict(
            spearman=float(spearmanr(risk[mask],err).statistic),
            predicted_failure=float((-np.expm1(-risk[mask])).mean()))
    return out


if __name__ == '__main__':
    (ROOT/'pusht.json').write_text(json.dumps(audit(),indent=2,allow_nan=False)+'\n')
