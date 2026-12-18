import numpy as np
import torch

from leom.branch_replay import seed
from leom.lowlevel import Window
from scripts.error_replay import metrics, noise, rollout
from scripts.preflight_report import decompose, interval


def test_controller_draws_are_identical_to_serial_protocol():
    pair = [33,44]
    m8 = noise(pair,5,'cpu',8)
    torch.testing.assert_close(m8[:,:1],noise(pair,5,'cpu',1))
    for row,rng in enumerate(pair):
        gen = torch.Generator().manual_seed(seed(rng,5))
        assert torch.equal(m8[row],torch.cat([torch.randn(1,10,generator=gen),
                                              torch.randn(7,10,generator=gen)]))


def test_horizons_and_signed_error():
    class Step:
        def step(self,w,a):
            return w.push(a,w.last+a,3)
    z = torch.zeros(2,1)
    path = rollout(Step(),Window.single(z,1),lambda w,k: torch.ones_like(z))
    results = metrics(lambda a,b: (a-b).norm(dim=-1),z,z,z,torch.tensor([[2.],[10.]]),
                      torch.tensor([5,7]),path,path,.5)
    np.testing.assert_array_equal(results['closed'],[2,8])
    np.testing.assert_array_equal(results['fixed'],[5,7])
    np.testing.assert_array_equal(results['clock'],[5,7])
    stats = decompose(np.array([2.,3.]),np.array([5.,1.]),np.array([1.,1.]))
    assert stats['env_mse']+stats['om_mse']+stats['twice_product']==2.5
    assert stats['env']+stats['om']==1.5


def test_cluster_bootstrap_keeps_all_rows():
    assert interval(np.array([1.,3.,8.]), [1,1,2])[0] == 4
