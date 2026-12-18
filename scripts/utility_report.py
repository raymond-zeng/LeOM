"""Compare fixed-policy deadline prefixes, and first commands under shared CEM."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from scripts.phase2_report import weights
from scripts.room_report import contrast, load
from scripts.tworoom_pilot import UTILITY

ROOT = Path('results/utility')
ROOM = ROOT/'room'
BUDGETS = (75, 150, 225)


@lru_cache(maxsize=8)
def room_graph(params):
    """Four-neighbor unit grid on feasible centers from TwoRoomEnv._apply_collisions."""
    size, border, center, axis, thickness, radius, n, *doors = params
    size, n = int(size), int(n)
    x, y = np.indices((size, size))
    normal, parallel = (x, y) if axis == 1 else (y, x)
    margin = border + radius
    inside = (np.minimum(x,y) >= margin) & (np.maximum(x,y) <= size-margin)
    opening = np.zeros_like(inside)
    for pos, half in zip(doors[:n], doors[n:]):
        opening |= abs(parallel-pos) <= half + 1.75
    free = inside & (opening | (abs(normal-center) >= thickness//2 + radius))
    ids = np.arange(size**2).reshape(size, size)
    u, v = [], []
    for a in (0,1):
        mask = free & np.roll(free,1,a)
        u.append(ids[mask])
        v.append(np.roll(ids,1,a)[mask])
    i,j = np.concatenate(u), np.concatenate(v)
    graph = csr_matrix((np.ones(len(i)), (i,j)), shape=(size**2,)*2)
    nearest = distance_transform_edt(~free, return_distances=False, return_indices=True)
    return graph, ids[tuple(nearest)]


def physical(xy, goal, params, steps):
    """Exact unweighted shortest paths on the grid, a proxy for continuous travel."""
    p = np.concatenate((xy[0:1], xy[steps,np.arange(len(goal))][None], goal[None]))
    d = np.empty((2,len(goal)))
    projected = 0
    for geom in np.unique(params, axis=0):
        idx = np.flatnonzero((params == geom).all(1))
        graph, ids = room_graph(tuple(geom))
        x,y = np.rint(p[:,idx]).astype(int).clip(0,len(ids)-1).transpose(2,0,1)
        a,b,g = ids[x,y]
        projected += int((ids[x,y] != x*len(ids)+y).sum())
        unique, inv = np.unique(g,return_inverse=True)
        for start in range(0,len(unique),32):
            ds = shortest_path(graph, method='D', indices=unique[start:start+32],
                               directed=False, unweighted=True)
            take = (inv >= start) & (inv < start+len(ds))
            d[:,idx[take]] = ds[inv[take]-start, np.stack([a,b])[:,take]]
    assert np.isfinite(d).all()
    coords = np.arange(len(goal)), 1-params[:,3].astype(int)
    side = xy[:,coords[0],coords[1]] >= params[:,2]
    crossed = ((side != side[0]) & (np.arange(len(xy))[:,None] <= steps)).any(0)
    return d[0]-d[1], crossed, projected


def summarize():
    fit = load(Path('results/tworoom_pilot/fit.json'))
    ref = load(ROOM/'uniform.json')
    w = weights(ref['episodes'])
    arms, scores, saved, branches = {}, {}, {}, {}
    for name in UTILITY:
        run = load(ROOM/f'{name}.json')
        assert run['provenance'] == fit['provenance']
        assert run['episodes'] == ref['episodes'] and run['starts'] == ref['starts']
        with np.load(ROOM/f'{name}_first.npz') as f:
            t = dict(f)
        with np.load(ROOM/f'{name}.npz') as f:
            h = dict(f)
        hit = t['hit']
        assert np.array_equal(hit>0,run['success'])
        m = h['block']==0
        np.testing.assert_array_equal(h['lane'][m], np.arange(500))
        duration = h['steps'][m]
        timeout = h['timeout'][m]
        complete = h['complete'][m]
        assert not h['snap'][m].any() and (complete | h['task_hit'][m]).all()
        row = dict(first_timeout=int(timeout.sum()), rows=run['rows'])
        if name == 'uniform':
            common = {k:t[k] for k in ('geometry','targets','goal')}
            initial = t['xy'][0], t['z'][0]
        for k in common:
            np.testing.assert_array_equal(t[k], common[k])
        np.testing.assert_array_equal(t['xy'][0], initial[0])
        np.testing.assert_allclose(t['z'][0], initial[1], atol=1e-5)
        if name.startswith('shared_'):
            base = name[7:]
            cmd, xy, stop = saved[base]
            np.testing.assert_array_equal(duration,stop)
            np.testing.assert_array_equal(t['command'],cmd)
            prefix = np.arange(41)[:,None] <= duration
            np.testing.assert_array_equal(t['xy'][prefix], xy[prefix])
            progress, crossing, projected = physical(t['xy'],t['targets'],t['geometry'],duration)
            error = np.linalg.norm(t['z'][duration//5,np.arange(500)]-t['pred'],axis=1)
            row['projected_of_1500'] = projected
            branches[name] = dict(progress=progress, crossed=crossing.astype(float),
                                  steps=duration.astype(float), timeout=timeout.astype(float))
            axis = 1-t['geometry'][:,3].astype(int)
            side = t['xy'][:,np.arange(500),axis] >= t['geometry'][:,2]
            goal_side = t['targets'][np.arange(500),axis] >= t['geometry'][:,2]
            sustained = (side[0] != goal_side) & (side[duration,np.arange(500)] == goal_side)
            row['timeout_cross_lanes'] = np.flatnonzero(timeout & sustained & (progress>0)).tolist()
            for label,mask in [('timeout',timeout),('arrival',complete & ~timeout),('all',np.ones(500,bool))]:
                row[label] = dict(n=int(mask.sum()), crossing=int(crossing[mask].sum()),
                                  goal_side_crossings=int(sustained[mask].sum()),
                                  bfs_gain=float(progress[mask].mean()),
                                  bfs_per_step=float((progress[mask]/duration[mask]).mean()),
                                  positive=int((progress[mask]>0).sum()),
                                  error=float(error[mask & complete].mean()),
                                  success=[int(((hit[mask]>0)&(hit[mask]<=b)).sum()) for b in BUDGETS])
        elif name in ('raw1','raw5','zero1','zero5'):
            saved[name] = t['command'],t['xy'],duration
        scores[name] = np.array([((hit>0)&(hit<=b)).astype(float) for b in BUDGETS])
        row['success_pct'] = (100*scores[name].mean(1)).round(3).tolist()
        if name in ('uniform','raw1','raw5','cal1','cal5'):
            prior = load(Path('results/tworoom_pilot')/f'{name}.json')
            row['pilot_discordant'] = int((scores[name][0]!=prior['success']).sum())
        arms[name] = row
    effects = {}
    for a,b in [('raw5','raw1'),('cal5','cal1'),('zero5','zero1'),('elite8_raw5','elite8_raw1'),
                ('shared_raw5','shared_raw1'),('shared_zero5','shared_zero1'),
                *[(f'{pre}zero{k}',f'{pre}raw{k}') for pre in ('','shared_') for k in (1,5)],
                *[(f'zero{k}',f'cal{k}') for k in (1,5)],
                *[(a,'uniform') for a in UTILITY[1:7]],
                *[('elite8_'+a,'elite8_'+b) for a,b in [('raw5','uniform'),('raw1','uniform'),
                       ('zero5','zero1'),('zero1','raw1'),('zero5','raw5')]]]:

        delta = scores[a]-scores[b]
        effects[a+'-'+b] = [contrast(w,x) for x in (*delta,delta[-1]-delta[0])]
    branch_effects = {}
    for a,b in [('raw5','raw1'),('zero5','zero1'),('zero1','raw1'),('zero5','raw5')]:
        x,y = branches['shared_'+a],branches['shared_'+b]
        # Binary contrasts in percentage points, continuous ones in native units.
        branch_effects[a+'-'+b] = {k: contrast(w,(x[k]-y[k]) / (100 if k in ('progress','steps') else 1))
                                    for k in x}
    return dict(arms=arms, paired_75_150_225_change=effects, branch_effects=branch_effects)


def cross():
    names = ['zero','single','single_cal','uniform']
    paths = [ROOT/'cross_zero'] + [Path('results/phase3/cross/cross_'+k) for k in names[1:]]
    data = [load(p/'episodes.json') for p in paths]
    for d in data:
        assert all(d[k] == data[0][k] for k in ('episodes','starts','goal_episodes','goal_starts','split_sha256'))
    assert data[0]['cfg']['w_fail']==0 and data[0]['hashes']==data[1]['hashes']
    w = weights(data[0]['episodes'],data[0]['goal_episodes'])
    y = np.asarray([d['episode_successes'] for d in data],float)
    out = {}
    for i,name in enumerate(names):
        with np.load(paths[i]/'hops.npz') as h:
            m = h['complete'] & ~h['snap']
            out[name] = dict(success_pct=100*y[i].mean(), timeout_pct=100*h['timeout'][m].mean(),
                             steps=h['steps'][m].mean(), zero_minus=contrast(w,y[0]-y[i]))
    return out


if __name__ == '__main__':
    for file,fn in [('room_summary',summarize),('cross_summary',cross)]:
        (ROOT/f'{file}.json').write_text(json.dumps(fn(),indent=2,allow_nan=False)+'\n')
