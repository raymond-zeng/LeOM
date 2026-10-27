import os
from pathlib import Path

import pytest
import torch

from leom.lowlevel import Window, checkpoint_root, load_lewm


def test_window_push_keeps_history_and_blocks_aligned():
    w = Window.single(torch.zeros(2, 4), action_dim=3)
    for t in range(1, 6):
        w = w.push(torch.full((2, 3), float(t)), torch.full((2, 4), float(t)), history=3)
        assert w.z.size(1) == min(t + 1, 3)
        assert w.a.size(1) == w.z.size(1) - 1
    # newest frame t=5 was reached by block 5; block 4 led from frame 3 to 4
    assert w.z[0, :, 0].tolist() == [3.0, 4.0, 5.0]
    assert w.a[0, :, 0].tolist() == [4.0, 5.0]


def test_step_matches_lewm_rollout(small_lewm):
    ll, _ = small_lewm
    torch.manual_seed(1)
    B, H, T = 3, 3, 5
    pix = torch.randint(0, 255, (B, H, 28, 28, 3), dtype=torch.uint8)
    hist, fut = torch.randn(B, H - 1, 10), torch.randn(B, T, 10)
    x = ll.preprocess(pix.flatten(0, 1)).view(B, 1, H, 3, 28, 28)
    with torch.no_grad():
        ref = ll.model.rollout({'pixels': x}, torch.cat([hist, fut], 1)[:, None])['predicted_emb'][:, 0]
        w = Window(ll.encode(pix.flatten(0, 1)).view(B, H, -1), hist)
        outs = []
        for t in range(T):
            w = ll.step(w, fut[:, t])
            outs.append(w.last)
    assert torch.allclose(torch.stack(outs, 1), ref[:, H:], atol=1e-4)


def test_lowlevel_is_frozen(small_lewm):
    ll, _ = small_lewm
    ll.train()
    assert not ll.model.training
    assert not any(p.requires_grad for p in ll.parameters())


def test_option_model_step_leaves_lewm_untouched(small_lewm):
    from leom.heads import OptionModel
    from leom.losses import option_loss

    ll, _ = small_lewm
    before = {k: v.clone() for k, v in ll.model.state_dict().items()}
    om = OptionModel(ll.latent_dim, hidden=64)
    w = Window(torch.randn(4, 3, ll.latent_dim), torch.randn(4, 2, 10))
    z1 = ll.step(w, torch.randn(4, 10)).last
    pred = om(w.last, z1)
    loss, _ = option_loss(pred, z1, torch.ones(4), torch.ones(4, dtype=torch.bool), torch.ones(4))
    loss.backward()
    assert all(p.grad is None for p in ll.parameters())
    after = ll.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


CKPT = os.environ.get('LEOM_TEST_CKPT')


@pytest.mark.skipif(
    not CKPT and not (checkpoint_root() / 'models--quentinll--lewm-pusht' / 'weights.pt').exists(),
    reason='released checkpoint not available offline (set LEOM_TEST_CKPT)',
)
def test_released_pusht_checkpoint_loads_strict():
    ll = load_lewm(CKPT or 'quentinll/lewm-pusht')
    assert (ll.history_size, ll.latent_dim, ll.action_dim) == (3, 192, 10)
    z = ll.encode(torch.randint(0, 255, (2, 224, 224, 3), dtype=torch.uint8))
    assert z.shape == (2, 192) and torch.isfinite(z).all()
