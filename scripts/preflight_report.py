"""Summarize paired value discrepancies and check the historical GPU bridge."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr

ROOT = Path('results/preflight')
STAGE = Path('results/phase1/stage1')


def load(path):
    return json.loads(Path(path).read_text())


def interval(x, clusters, draws=5000):
    # Keep branch weighting. Sample each episode with all of its commands.
    _,i = np.unique(clusters,return_inverse=True)
    sums,n = np.bincount(i,weights=x),np.bincount(i)
    rng = np.random.default_rng(647)
    w = rng.multinomial(len(n),np.ones(len(n))/len(n),draws)
    return [float(np.mean(x)),*np.quantile((w@sums)/(w@n),[.025,.975]).tolist()]


def decompose(real, imag, pred):
    a,b = real-imag, imag-pred
    total = real-pred
    np.testing.assert_allclose(a+b,total,atol=1e-6)
    return dict(env=float(a.mean()),om=float(b.mean()),env_mae=float(abs(a).mean()),
                om_mae=float(abs(b).mean()),env_mse=float((a*a).mean()),om_mse=float((b*b).mean()),
                twice_product=float(2*(a*b).mean()),opposite=float((a*b<0).mean()))


def summarize(d, take, ep):
    a = {k:v[take].astype(float) for k,v in d.items()}
    y, p = a['real'], a['pred']
    t = y-p
    out = dict(n=len(t),clusters=len(np.unique(ep[take])),total=t.mean(),mae=abs(t).mean(),
               mse=(t*t).mean(),l2=a['error'].mean(),earlier=(a['imag_blocks']<a['blocks']).mean())
    for path in ['fixed','closed','clock']:
        out[path] = dict(decompose(y,a[path],p),env_l2=a[path+'_gap'].mean(),om_l2=a[path+'_om'].mean())
    world = y-a['closed']
    option = a['closed']-p
    out['closed'].update(env_interval=interval(world,ep[take]),om_interval=interval(option,ep[take]),
                         env_minus_om=interval(world-option,ep[take]))
    fresh = np.mean([a['fresh'+str(i)] for i in range(4)],axis=0)
    correction = fresh-p
    out['fresh'] = dict(decompose(y,fresh,p),rho=spearmanr(t,correction).statistic,
                        mae_change=interval(abs(y-fresh)-abs(t),ep[take]),
                        mse_change=interval((y-fresh)**2-t*t,ep[take]),
                        positive_mae_change=interval(abs(y-np.maximum(p,fresh))-abs(t),ep[take]))
    return out


def audit(task):
    with np.load(ROOT/f'{task}.npz') as f:
        a = dict(f)
    meta = load(ROOT/f'{task}.json')
    assert 'L40S' in meta['gpu']
    idx = a['idx']
    out = {}
    both = np.ones(len(idx),bool)
    if task=='pusht':
        with np.load(ROOT/'references.npz') as f:
            orig = dict(f)
        np.testing.assert_array_equal(meta['anchors'],orig['anchor_id'])
        arr = orig['arrived'].ravel()
        timeouts = (arr==0)&np.isnan(orig['first_hit_step'].ravel())
        np.testing.assert_array_equal(np.sort(idx),np.flatnonzero(timeouts|(arr==1)))
        np.testing.assert_array_equal(timeouts[idx],a['timeout'])
        assert a['timeout'].sum()==3448
        ep = orig['episode'][idx//96]
        ctrl = idx//4%3
        out['checks'] = dict(first_action_q=np.quantile(a['action_diff'],[.5,.95,.99,1]).tolist(),
                             first_action_over_01=int((a['action_diff']>.1).sum()))
        for pref in ['matched','own']:
            for key in ('real','pred','error'):
                vals = np.empty(len(idx))
                for j,name in enumerate(['stale','adapted','matched']):
                    model = name if pref=='own' else 'matched'
                    archive = {'real':orig['actual'],'error':orig[model+'_err'],
                               'pred':np.broadcast_to(((orig[model+'_mean_endpoint']-orig[model+'_run'])/4)[:,:,None,None],orig['actual'].shape)}
                    vals[ctrl==j] = archive[key].ravel()[idx[ctrl==j]]
                field = pref+'_'+key
                out['checks'][field+'_max_diff'] = float(abs(vals-a[field]).max())
                # Keep the exact archived costs (including original batching).
                a[field] = vals
        groups = [('pooled','matched_',both),('controller_matched','own_',both),
                  ('mse','own_',ctrl==0),('m1','own_',ctrl==1),('m8','own_',ctrl==2),
                  ('m8_fm','own_',(ctrl==2)&(idx//12%8!=0))]
        # Test fresh imaginary terminal costs on identical complete eight-slot pools.
        # Use the same running cost in every score and no outcome flags at selection.
        include = np.isfinite(orig['actual'][:,:,2]).all((1,2))
        fresh = np.full(19200,np.nan)
        fresh[idx] = np.stack([a[f'fresh{i}'] for i in range(4)]).mean(0)
        imag = fresh.reshape(200,8,3,4)[include,:,2].mean(-1)
        assert np.isfinite(imag).all()
        run = orig['matched_run'][include]
        score = orig['matched_mean_endpoint'][include]
        value = orig['actual'][include,:,2].mean(-1)
        success = orig['continuations'][include,:,2].mean(-1)
        ii = np.arange(len(run))
        ref = score.argmin(1)
        out['selector'] = {}
        for name,s in [('raw',score),('signed',run+4*imag),('positive',np.maximum(score,run+4*imag))]:
            pick = s.argmin(1)
            out['selector'][name] = dict(n=len(run),changed=int((ref!=pick).sum()),
                regret=float((value[ii,pick]-value.min(1)).mean()),
                success=float(success[ii,pick].mean()),
                change_pp=interval(100*(success[ii,pick]-success[ii,ref]),orig['episode'][include]))
    else:
        with np.load(ROOT/'references.npz') as h:
            use = (h['block']==0)&h['complete']
            np.testing.assert_array_equal(idx,h['lane'][use])
            np.testing.assert_array_equal(a['timeout'],h['timeout'][use])
        assert a['timeout'].sum()==285 and meta['max_position_error']<1e-5
        ep = np.array(meta['episodes'])[idx]
        groups = [('raw1','',both)]
    for name,prefix,mask in groups:
        d = {k.removeprefix(prefix):v for k,v in a.items() if k.startswith(prefix) or k.startswith('fresh')}
        out[name] = {label:summarize(d,mask & take,ep) for label,take in
                     [('timeouts',a['timeout']),('arrivals',~a['timeout']),('resolved',both)]}
    return out


def ensemble():
    compact = ROOT/'paired_runs.json'
    records = load(compact) if compact.exists() else {}
    def file(p):
        key = str(p)
        if (p/'episodes.json').is_file():
            record = load(p/'episodes.json')
            records[key] = {k:v for k,v in record.items() if k not in ('metrics','geometry')}
        return records[key]
    def score(d):
        return np.asarray(d['episode_successes'],float)
    single = 'matched_s768_k5_om_om'
    ens = 'ens_s768_k5_om_om'
    old = file(STAGE/single)
    old_e = file(STAGE/ens)
    bridge = file(ROOT/'historical'/single)
    assert bridge['code']==old['code']==old_e['code']
    assert bridge['hashes']==old['hashes']
    raw,models,cal = [],[],[]
    out = {}
    episodes = old['episodes']
    for i in range(3):
        r = file(Path('results/utility')/f'seed{i}/nominal/raw_k5')
        e = file(ROOT/f'seed{i}'/ens)
        assert r['code']==e['code'] and r['plan_seed']==e['plan_seed']==i
        assert r['hashes']==old['hashes'] and e['hashes']==old_e['hashes']
        assert r['gpu']==e['gpu'] and 'L40S' in e['gpu']
        assert r['cfg']==e['cfg']
        for row in (r,e,bridge,old_e):
            for k in ['starts','episodes','split_sha256']:
                assert row[k]==old[k]
        calibrated = file((Path('results/utility')/f'seed{i}/nominal' if i else Path('results/phase3/nominal'))/'full_k5')
        assert calibrated['hashes']==r['hashes'] and calibrated['starts']==r['starts']
        assert calibrated['episodes']==episodes and calibrated.get('plan_seed',0)==i
        cal.append(score(calibrated))
        raw.append(score(r))
        models.append(score(e))
        delta = models[i]-raw[i]
        out[i] = dict(single=raw[i].mean(),ensemble=models[i].mean(),
                      wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                      pp=interval(100*delta,episodes))
    check = file(ROOT/'seed0'/single)
    assert check['code']==e['code']
    assert check['starts']==old['starts'] and check['episodes']==episodes
    np.testing.assert_array_equal(score(check),raw[0])
    for key,x,y in [('historical',score(old_e),score(old)),('hardware',score(bridge),score(old)),
                    ('runner',raw[0],score(bridge)),('ensemble_runner',models[0],score(old_e)),
                    ('old_runner_matched_gpu',score(old_e),score(bridge)),
                    ('versus_calibrated',np.mean(models,0),np.mean(cal,0)),
                    ('mean',np.mean(models,0),np.mean(raw,0))]:
        out[key] = dict(a=x.mean(),b=y.mean(),pp=interval(100*(x-y),episodes),discordant=int((x!=y).sum()))
    compact.write_text(json.dumps(records,sort_keys=True)+'\n')
    return out


if __name__=='__main__':
    for name in ['pusht','room','ensemble']:
        data = ensemble() if name=='ensemble' else audit(name)
        (ROOT/f'{name}_audit.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
