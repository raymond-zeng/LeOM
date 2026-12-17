from types import SimpleNamespace

import numpy as np
import torch

from leom.controller import ModelCEMController
from scripts.room_report import metrics
from scripts.tworoom_pilot import PairedCEM


def test_cem_pairs_by_block_and_preserves_global_rng(monkeypatch):
    def sample(self, window, command):
        return torch.randn_like(command)
    monkeypatch.setattr(ModelCEMController, '__call__', sample)
    a, b = PairedCEM(None), PairedCEM(None)
    cmd = torch.zeros(4, 10)
    window = SimpleNamespace(z=cmd)
    before = torch.random.get_rng_state()
    first = a(window, cmd, noise=cmd)
    second = a(window, cmd, noise=cmd)
    assert torch.equal(before, torch.random.get_rng_state())
    assert not torch.equal(first, second)
    torch.randn(20)
    assert torch.equal(first, b(window, cmd, noise=cmd))
    assert torch.equal(second, b(window, cmd, noise=cmd))


def test_room_metrics_exclude_censored_and_snaps(tmp_path):
    path = tmp_path/'hops.npz'
    np.savez(path, lane=[0,0,1], block=[0,1,0], task_hit=[False,True,False],
             snap=[False,True,False], complete=[True,True,False], steps=[5,5,2],
             p_fail=[.1, np.nan, .9], timeout=[False,False,False])
    m = metrics(path, np.array([1,0]))
    assert m['censored'] == 1
    assert m['completed'] == m['first'] == dict(n=1, steps=5, failure_pct=10, timeout_pct=0)
