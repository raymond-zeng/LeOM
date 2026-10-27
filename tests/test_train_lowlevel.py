import pytest
import torch

from leom.heads import InverseDynamicsHead, QuasimetricHead
from leom.losses import QRLDual
from leom.lowlevel import build_lewm, lewm_config
from leom.train_lowlevel import ARMS, lowlevel_losses, registry


@pytest.mark.parametrize('arm', sorted(ARMS))
def test_one_step_every_arm(arm):
    from stable_worldmodel.wm.loss import SIGReg

    torch.manual_seed(0)
    cfg = lewm_config(10, img_size=28, patch=14)
    model = build_lewm(cfg).train()
    heads = {'idm': InverseDynamicsHead(192, 10, hidden=32), 'dist': QuasimetricHead(192, hidden=32, emb=32)}
    B, T = 4, 5  # history 3 + 2 rollout steps
    action = torch.randn(B, T, 10)
    action[:, -1] = float('nan')  # dataset boundary
    batch = {'pixels': torch.randint(0, 255, (B, T, 3, 28, 28), dtype=torch.uint8), 'action': action}
    terms, loss_dual, _ = lowlevel_losses(
        model, heads, SIGReg(num_proj=64), QRLDual(), batch, torch.zeros(2), torch.ones(2),
        arm, 3, 2, 0.1, 28, 'cpu')
    reg = registry(arm, 0.09, 0.1, 0.01, 1.0, 2)
    loss = sum((s.weight if s.reaches_encoder else 1.0) * terms[k]
               for k, s in reg.specs.items() if k in terms and (s.weight or not s.reaches_encoder))
    (loss + loss_dual).backward()
    assert torch.isfinite(loss)
    assert all(t.requires_grad for t in terms.values())
    enc_grad = model.encoder.embeddings.patch_embeddings.projection.weight.grad
    assert enc_grad is not None and torch.isfinite(enc_grad).all()
    assert any(p.grad is not None for p in heads['idm'].parameters())
