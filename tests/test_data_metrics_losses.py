import pytest
import torch

from leom.data import LatentBuffer, episode_split
from leom.losses import LossRegistry
from leom.metrics import per_anchor_spearman, reliability, spearman
from leom.train_lowlevel import ARMS, registry


def make_buffer(lengths=(12, 7, 20), D=3, a=2, fs=2, h=3):
    eps = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)])
    step = torch.cat([torch.arange(n) for n in lengths]).float()
    z = torch.stack([eps.float(), step, torch.zeros_like(step)], 1)
    action = torch.stack([eps.float(), step], 1)
    return LatentBuffer(z, action, eps, fs, h, torch.zeros(a), torch.ones(a))


def test_windows_and_blocks_stay_in_episode():
    buf = make_buffer()
    rows = buf.valid_rows(n_frames=3, n_blocks=3)
    z, a, idx = buf.seq(rows, 3)
    assert (z[..., 0] == z[:, :1, 0]).all()  # one episode per window
    assert (z[:, 1:, 1] - z[:, :-1, 1] == buf.frameskip).all()
    # block k = actions at frames k*fs .. k*fs + fs - 1, flattened
    assert torch.equal(a[:, 0, 1], z[:, 0, 1])
    assert torch.equal(a[:, 0, 3], z[:, 0, 1] + 1)
    w, start = buf.window(rows)
    assert w.z.size(1) == 3 and w.a.size(1) == 2
    fut = buf.future(start, torch.full_like(start, 100))
    assert (buf.episode[fut] == buf.episode[start]).all()


def test_episode_split_fraction():
    eps = torch.arange(100).repeat_interleave(5).numpy()
    sp = episode_split(eps, frac=0.1, val_frac=0.1, seed=0)
    assert len(sp.val) == 10 and len(sp.train) == 9
    assert not set(sp.val) & set(sp.train)


def test_reliability_and_spearman():
    torch.manual_seed(0)
    p = torch.rand(200_000)
    y = torch.rand(200_000) < p
    assert reliability(p, y)[0] < 0.01
    assert reliability(torch.ones(1000), torch.zeros(1000, dtype=torch.bool))[0] > 0.99
    x = torch.randn(50)
    assert spearman(x, 2 * x + 1) == pytest.approx(1.0)
    assert per_anchor_spearman(torch.stack([x, -x]), torch.stack([x, x])) == pytest.approx(0.0)


def test_loss_cap():
    reg = LossRegistry().add('pred', 1.0, True, tunable=False)
    for k in 'abcd':
        reg.add(k, 0.1, True)
    reg.add('detached', 1.0, False).check_cap()
    reg.add('e', 0.1, True)
    with pytest.raises(ValueError):
        reg.check_cap()


@pytest.mark.parametrize('arm', sorted(ARMS))
def test_every_grounding_arm_within_cap(arm):
    reg = registry(arm, 0.09, 0.1, 0.01, 1.0, rollout_steps=5)
    assert reg.n_tunable_encoder() <= 4


def test_qrl_loss_lower_bound():
    from leom.losses import QRLDual, qrl_loss
    dual = QRLDual()
    # Upper bound: d_local <= 2.0 (satisfied)
    d_local = torch.tensor([1.5, 2.0])
    cost = torch.tensor([2.0, 2.0])
    d_far = torch.tensor([10.0, 10.0])
    
    # Lower bound: d_lower >= 8.0, but d_lower is 4.0 (violates lower bound by 4.0)
    d_lower = torch.tensor([4.0])
    cost_lower = torch.tensor([8.0])
    
    loss, dual_loss, stats = qrl_loss(d_local, cost, d_far, dual,
                                      d_lower=d_lower, cost_lower=cost_lower)
    assert stats['qrl_viol_upper'] == 0.0
    assert stats['qrl_viol_lower'] == pytest.approx(16.0)
    assert stats['qrl_viol'] == pytest.approx(16.0)

