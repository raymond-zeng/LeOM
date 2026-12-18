"""Paired environment, fixed-action, and feedback LeWM rollouts. No fitting."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from leom.branch_replay import seed
from leom.collect_branches import sha
from leom.common import pick_device, seed_all
from leom.controller import HeadController
from leom.lowlevel import Window, load_lewm, resolve_checkpoint
from leom.tasks import TASKS
from leom.train_heads import load_heads
from leom.train_option import load_option

ROOT = Path('phase1/cohort')


def noise(seeds, k, device, count):
    out = []
    for rng in seeds:
        gen = torch.Generator().manual_seed(seed(int(rng), k))
        first = torch.randn((1,10), generator=gen)
        if count > 1:
            first = torch.cat([first, torch.randn((count-1,10), generator=gen)])
        out.append(first)
    return torch.stack(out).to(device)


def stop_index(path, command, eps):
    reached = (path-command[:,None]).norm(dim=-1) < eps
    return torch.where(reached.any(1), reached.long().argmax(1), path.size(1)-1)


def rollout(ll, w, act):
    zs = []
    for k in range(8):
        w = ll.step(w, act(w,k))
        zs.append(w.last)
    return torch.stack(zs,1)


def metrics(h, real, goal, pred, command, duration, fixed, feedback, eps):
    """Feedback stops on imagined arrival. Fixed path stops at observed duration."""
    i = torch.arange(len(real),device=real.device)
    index = stop_index(feedback,command,eps)
    result = dict(real=h(real,goal), pred=h(pred,goal), error=(real-pred).norm(dim=1),
                  imag_blocks=index+1, blocks=duration)
    for key, z in [('fixed',fixed[i,duration-1]),('closed',feedback[i,index]),
                   ('clock',feedback[i,duration-1])]:
        result[key] = h(z,goal)
        result[key+'_gap'] = (real-z).norm(dim=1)
        result[key+'_om'] = (z-pred).norm(dim=1)
    return {k:v.cpu().numpy().reshape(-1) for k,v in result.items()}


def fresh_cost(ll, w, c, goal, h, eps, make_action):
    """Full imagined cost target, without conditioning on observed outcomes."""
    path = rollout(ll,w,make_action)
    stop = stop_index(path,c,eps)
    return h(path[torch.arange(len(c),device=c.device),stop],goal).cpu().numpy().reshape(-1)


def dump(file, parts, meta):
    data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert all(np.isfinite(x).all() for x in data.values())
    np.savez_compressed(file+'.npz',**data)
    Path(file+'.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(file,len(data['idx']),meta,flush=True)


def pusht(dev):
    run = json.loads((ROOT/'run.json').read_text())
    ll = load_lewm(run['lewm'],5,dev)
    mse = load_heads(run['mse_heads'],dev)[0]
    flow = load_heads(run['flow_heads'],dev)[0]['controller']
    ctrls = [HeadController(mse['controller']), HeadController(flow), HeadController(flow,ll,8,run['radius'])]
    refs = [run['options']['stale'],run['options']['adapted'],'phase1/models/matched.pt']
    models = [load_option(path,dev)[0] for path in refs]
    h = mse['hilbert']
    hashes = {str(p):sha(p) for p in [*refs,run['flow_heads'],run['mse_heads'],resolve_checkpoint(run['lewm'])]}
    for key,value in run['hashes'].items():
        if key in hashes:
            assert hashes[key]==value
    assert run['hashes'][next(k for k in run['hashes'] if k.endswith('weights.pt'))]==hashes[str(resolve_checkpoint(run['lewm']))]
    groups = {}
    entries = [json.loads(x) for x in (ROOT/'anchors.jsonl').read_text().splitlines()]
    for j,e in enumerate(entries):
        p = ROOT/'anchors'/e['anchor_id']
        rows = [json.loads(x) for x in (p/'branches.jsonl').read_text().splitlines()]
        with np.load(p/'anchor.npz') as a, np.load(p/'candidates.npz') as c, np.load(p/'endpoints.npz') as ep:
            z,act,g = a['window_z'],a['window_a'],a['goal_z']
            cmds = c['command']
            land,actions = ep['landing'],ep['normalized_blocks']
            for i,r in enumerate(rows):
                if not (r['timeout'] or r['arrived']):
                    continue
                arm = i//4%3
                assert r['row']==i and r['controller']==('mse','m1','m8')[arm] and r['candidate']==i//12
                groups.setdefault((arm,len(z)),[]).append((j*96+i,z,act,g,cmds[i//12],land[i],
                    actions[i],r['full_blocks'],r['execution_seed'],r['timeout']))
        if j%25==0:
            print('anchors',j,flush=True)
    results = []
    for (arm,_), rows in groups.items():
        for start in range(0,len(rows),512):
            ids,z,act,g,c,real,actions,n,seeds,timeout = zip(*rows[start:start+512])
            z,act,g,c,real,actions,n = [torch.as_tensor(np.stack(v),device=dev) for v in (z,act,g,c,real,actions,n)]
            w = Window(z,act)
            fixed = rollout(ll,w,lambda _,k: actions[:,k])
            def controller(win,k):
                draws = None if arm==0 else noise(seeds,k,dev,ctrls[arm].n_samples)
                return ctrls[arm](win,c,noise=draws)
            first = (controller(w,0)-actions[:,0]).abs().amax(1)
            closed = rollout(ll,w,controller)
            out = dict(idx=np.asarray(ids),timeout=np.asarray(timeout),action_diff=first.cpu().numpy())
            for name,model in [('matched',models[2]),('own',models[arm])]:
                vals = metrics(h,real,g,model(z[:,-1],c)['landing'],c,n,fixed,closed,run['eps'])
                out.update({name+'_'+key:val for key,val in vals.items()})
            if arm:
                for trial in range(4):
                    def independent(win,k):
                        return ctrls[arm](win,c,noise=torch.randn(len(c),ctrls[arm].n_samples,10,device=dev))
                    out['fresh'+str(trial)] = fresh_cost(ll,w,c,g,h,run['eps'],independent)
            else:
                for trial in range(4):
                    out['fresh'+str(trial)] = out['matched_closed']
            results.append(out)
    dump('pusht',results,dict(gpu=torch.cuda.get_device_name(),hashes=hashes,run_id=run['run_id'],
                              anchors=[e['anchor_id'] for e in entries]))


def room(dev):
    from scripts.tworoom_pilot import PairedCEM, HEADS, CACHE, OM
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    ref = json.loads(Path('room/raw1.json').read_text())
    with np.load('room/raw1_first.npz') as f:
        t = dict(f)
    with np.load('room/raw1.npz') as h:
        m = h['block']==0
        valid = h['complete'][m]
        steps = h['steps'][m]
        timeout = h['timeout'][m]
    assert timeout.sum()==285
    hashes = {p:sha(p) for p in [HEADS,CACHE,OM]}
    assert all(val==ref['provenance']['hashes'][p] for p,val in hashes.items())
    task = TASKS['tworoom']
    hashes['lewm'] = sha(resolve_checkpoint(task['lewm']))
    ll = load_lewm(task['lewm'],5,dev)
    cost = load_heads(HEADS,dev)[0]['hilbert']
    cache = torch.load(CACHE,map_location='cpu',weights_only=False)
    mean,std = [cache['action_'+k].numpy() for k in ('mean','std')]
    z,c,g,pred = [torch.as_tensor(t[k],device=dev) for k in ('z','command','goal','pred')]
    initial = Window.single(z[0],ll.action_dim)
    def controller():
        return PairedCEM(ll,horizon=4,samples=32,iters=2,elites=32)
    # Reconstruct recorded actions on real observations using exactly the
    # original full batch and control seeds. Retain only each first option.
    ctrl = controller()
    w,acts = initial,[]
    for k in range(8):
        a = ctrl(w,c,noise=True)
        acts.append(a)
        w = w.push(a,z[k+1],3)
    env = gym.make(task['env_name'])
    u = env.unwrapped
    env.reset(seed=0)
    speed = float(u.variation_space['agent']['speed'].value.item())
    raw = torch.stack(acts,1).view(len(c),40,2).cpu().numpy()*std+mean
    err = np.zeros(len(c))
    for i in np.flatnonzero(valid):
        pos = torch.tensor(t['xy'][0,i])
        for k in range(steps[i]):
            delta = torch.tensor(raw[i,k]).clamp(-1,1)*speed
            pos = u._apply_collisions(pos,pos+delta)
            err[i] = max(err[i],float(abs(pos.numpy()-t['xy'][k+1,i]).max()))
    env.close()
    print('max position error',err.max(),flush=True)
    assert err.max() < 1e-5
    fixed = rollout(ll,initial,lambda _,k: acts[k])
    ctrl = controller()
    feedback = rollout(ll,initial,lambda w,k: ctrl(w,c,noise=True))
    ids = np.flatnonzero(valid)
    n = torch.as_tensor(steps[valid]//5,device=dev)
    real = z[n,ids]
    out = metrics(cost,real,g[ids],pred[ids],c[ids],n,fixed[ids],feedback[ids],ref['provenance']['eps'])
    for trial in range(4):
        ctrl = controller()
        ctrl.block = 10000*(trial+1)
        out['fresh'+str(trial)] = fresh_cost(ll,initial,c,g,cost,ref['provenance']['eps'],
                                               lambda w,k: ctrl(w,c,noise=True))[ids]
    dump('room',[dict(out,idx=ids,timeout=timeout[ids])],dict(gpu=torch.cuda.get_device_name(),
         hashes=hashes,max_position_error=err.max(),episodes=ref['episodes']))


if __name__=='__main__':
    seed_all(0)
    with torch.inference_mode():
        (pusht if sys.argv[1]=='5' else room)(pick_device('cuda'))
