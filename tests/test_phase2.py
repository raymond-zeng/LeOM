import numpy as np
import torch
from scripts import phase2
from leom.factorial import proposal_stream


def test_phase2_schedule_and_draws():
    arms = phase2.batch()
    assert len(set(arms)) == len(arms) == 22
    class Spy:
        def sample(self, z, g, k, noise):
            self.k = k
            return noise
    spy = Spy()
    z = torch.zeros(4, 1, 2)
    def draw(k):
        return proposal_stream(spy, list(range(4)), fixed=k)(z, z, 0)
    ref = draw(False)
    for k in [2, 4, 6, 8]:
        torch.testing.assert_close(draw(k), ref)
        assert (spy.k == k).all()


def test_swap_fields():
    def model(n):
        return lambda z, c: dict(landing=z+n, p_logit=c*n, tau=c+n)
    z = torch.ones(1)
    for a, b in [(1,2),(2,1)]:
        out = phase2.Swap(model(a), model(b))(z, z)
        assert out['landing'] == a+1 and out['tau'] == b+1 and out['p_logit'] == b


def test_endpoint_pools(monkeypatch):
    rng = np.random.default_rng(0)
    pairs = [rng.integers(100, size=5000).tolist() for _ in range(4)]
    monkeypatch.setattr(phase2, 'cross_episode_pairs', lambda *a, **kw: pairs)
    monkeypatch.setattr(phase2, 'CrossEpisodeDataset', lambda *a, **kw: None)
    def sample():
        return phase2.cross_data(None, dict(val_ids=list(range(100))), dict(folds={'1':0}))[1]
    e, s, g, t = sample()
    assert sample() == [e,s,g,t] and len(e) == 500
    assert not set(e).intersection(g) and 1 not in g


def test_calibration_filter():
    ep = torch.tensor([1, 1, 2, 2, 3, 3, 3])
    v = phase2.LatentBuffer(torch.randn(7, 3), torch.randn(7, 2), ep, 1, 2,
                            torch.tensor([0.2, 0.5]), torch.tensor([0.5, 2.0]))
    sub = phase2.exclude_evaluation(v, [1, 1, 2])
    assert sub.episodes().tolist() == [3]
    assert sub.ep_end.tolist() == [3]*3
    torch.testing.assert_close(sub.action, v.action[-3:])
