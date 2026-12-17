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
    assert len(set(r.name for r in runs)) == len(runs) == 24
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
