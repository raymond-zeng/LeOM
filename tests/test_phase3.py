import pytest
import torch
from leom.factorial import Continuations, proposal_stream
from leom.heads import OptionEnsemble
from leom.planner import CommandPlanner, PlannerConfig
from scripts.phase3 import batch, transform


class Toy(torch.nn.Module):
    latent_dim = 1
    n_modes = 1

    def forward(self, z, c):
        return dict(landing=c, tau=torch.ones(len(z)), p_logit=z[:,0],
                    landings=c[:,None], mode_logits=torch.ones_like(z))

    def sample(self, z, g, k, noise):
        return z + k[:,None].float() + .01*noise


def test_runs_and_control_cost():
    runs = batch()
    assert len(set(r.name for r in runs)) == len(runs) == 26
    assert [r.rows for r in runs if r.mode == 'mean8'] == [3168, 25344]
    assert len([r for r in runs if r.cross]) == 7
    assert runs[19].arm == runs[22].arm


def test_disjoint_suffix_and_shared_root():
    toy = Toy()
    ctrl = Continuations(toy, [(1,), (2,)], 0., 'mean8')
    z = torch.zeros(2, 12, 1)
    g = z + 40
    draws = torch.stack([ctrl.stream(m)(z,g,1) for m in range(8)])
    assert torch.unique(draws[:,:,1:], dim=0).size(0)==8
    torch.testing.assert_close(draws[:,:,0], torch.full_like(draws[:,:,0],40))
    torch.testing.assert_close(draws[0], proposal_stream(toy,ctrl.keys,minimum=0)(z,g,1))
    planner = CommandPlanner(toy, lambda a,b:(a-b).norm(dim=1), None,
                             PlannerConfig(n_hops=5,samples=12,iters=1))
    planner.plan_factorial(z[:,0],g[:,0],'om','om',torch.zeros(2,2),ctrl.stream(0),control=ctrl)
    assert planner.om_rows == 2*12*33


def test_average_prefix_minima_before_argmin():
    base = torch.tensor([[8.,8.]])
    scores = [torch.tensor([[0.,3.]]),torch.tensor([[8.,3.]])]*4
    depths = [torch.tensor([[5,3]]),torch.tensor([[1,4]])]*4
    ctrl = Continuations(None, [1], 0., 'mean8')
    cost, _ = ctrl.reduce(base,scores,depths)
    torch.testing.assert_close(cost,torch.tensor([[4.,3.]]))
    assert ctrl.stats['mean_prefix'].item()==3.5


@pytest.mark.parametrize('mode', ['shuffle','noise'])
def test_score_controls(mode):
    base = torch.arange(20.).view(2,10)
    delta = -base.square()
    delta[1] = 0
    ctrl = Continuations(None, [1,2], 0., mode)
    def run():
        return ctrl.reduce(base,[base+delta],[torch.ones_like(base)])[0]-base
    x = run()
    torch.testing.assert_close(x,run())
    torch.testing.assert_close(x.std(1),delta.std(1))
    assert (x[1]==0).all()
    if mode=='noise':
        assert abs(float(x[0].mean()))<1e-5
    else:
        torch.testing.assert_close(x.sort().values,delta.sort().values)
        assert not torch.equal(x,delta)


def test_calibration_is_two_scalars():
    model = OptionEnsemble([Toy(),Toy()])
    z = torch.arange(-2.,3.)[:,None]
    fit = model.fit_calibration(z,z,z[:,0]>0,steps=2,fit_uncertainty=False)
    assert fit['cal_alpha']==0
    for mode,s,b in [('temperature',fit['cal_scale'],0),('bias',1,fit['cal_bias']),
                     ('full',fit['cal_scale'],fit['cal_bias'])]:
        out = transform(model,mode,fit,'cpu')(z,z)
        torch.testing.assert_close(out['p_logit'],z[:,0]*s+b)
        torch.testing.assert_close(out['landing'],z)


def test_horizon_shuffle_after_retries():
    class Retry(Toy):
        def sample(self,z,g,k,noise):
            return z + k[:,None]
    stream = proposal_stream(Retry(), [(8,), (5,)], minimum=4)
    z = torch.zeros(2,64,1)
    c = stream(z,z+30,0)
    h = stream.horizons
    torch.testing.assert_close(h[:,1:].float(),c[:,1:,0])
    assert (h[:,0]==0).all()
    controller = Continuations(None,[(8,), (5,)],4,'shuffle_k')
    controller.horizons = h
    controller.eligible = c[:,:,0]>=4
    base = torch.full_like(h,100.).float()
    d = -torch.arange(64.).expand_as(base)
    total,_ = controller.reduce(base,[base+d],[base])
    assert not torch.equal(total,base+d)
    for i in range(2):
        for k in range(9):
            select = h[i]==k
            torch.testing.assert_close((total-base)[i,select].sort().values,d[i,select].sort().values)


def test_mc_uses_within_root_variance():
    ctrl = Continuations(None,[1],0,'mc_noise')
    root = torch.tensor([[22.,24.,34.,38.]])
    fixed = torch.tensor([[5.,7.,2.,5.]])
    total,_ = ctrl.reduce(root,[fixed]*8,[root]*8)
    torch.testing.assert_close(total,root)
    assert ctrl.stats['suffix_sd'].item()>0
    draws = [fixed+i for i in range(8)]
    total,_ = ctrl.reduce(root,draws,[root]*8)
    torch.testing.assert_close((total-root).var(1,unbiased=False),torch.arange(8.).var()[None])
    assert ctrl.stats['mean_min_agree'].item()
    assert ctrl.stats['single_rank'].item()==3


def test_shared_pool_excludes_both_tasks(tmp_path,monkeypatch):
    import json
    from scripts.phase3_pool import pool_report
    from scripts.phase3 import checked_pool
    m = dict(val_ids=list(range(6)),train_ids=[10],split_sha256='test')
    nominal, cross = [[0,1],[0,1]], [[2],[0],[3],[1]]
    meta = pool_report(m,nominal,cross)
    assert meta['calibration_episodes']==[4,5]
    monkeypatch.chdir(tmp_path)
    p = tmp_path/'phase3'
    p.mkdir()
    for bad_id in [None,1,3,10]:
        if bad_id is not None:
            meta['calibration_episodes']=[bad_id]
        (p/'pool.json').write_text(json.dumps(meta))
        if bad_id is None:
            checked_pool(cross,m,True)
            checked_pool(nominal+[None,None],m,False)
        else:
            with pytest.raises(ValueError):
                checked_pool(cross if bad_id!=1 else nominal+[None,None],m,bad_id!=1)


def test_all_phase3_trace_shapes_and_counts():
    import numpy as np
    from leom.factorial import FactorialAgent
    from leom.lowlevel import Window
    from scripts.phase3_audit import continuation_summary
    z = torch.zeros(3,1)
    g = torch.tensor([[1.],[16.],[25.]])
    for run in batch():
        arm = run.arm
        cfg = PlannerConfig(n_hops=arm.depth,samples=arm.width,iters=1,min_hop_dist=5,eps=10.21)
        p = CommandPlanner(Toy(),lambda z,g:(z-g).norm(dim=-1),None,cfg,proposer=Toy())
        mode = (run.mode or 'observe') if arm.width>1 else None
        agent = FactorialAgent(arm,p,lambda w,c,noise:c,[(1,),(2,),(3,)],
                               torch.full((3,2),0.5),mode=mode,horizon=run.horizon)
        agent.reset(3,'cpu')
        action = agent.act(Window.single(z,10),g,np.zeros(3,bool))
        assert torch.isfinite(action).all()
        assert p.om_rows==2*run.rows
        if mode:
            stats = {k:v.numpy()[None] for k,v in agent.record.items()}
            summary = continuation_summary(stats,(0,stats['slot'][0]>=0))
            assert summary['root_rank']['n']==2
            assert ('sigma_mc' in summary)==(mode in ('mean8','mc_noise'))
