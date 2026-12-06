import torch

from leom.controller import HeadController, ModelCEMController, make_controller
from leom.heads import GoalActionHead
from leom.lowlevel import Window


class _DummyLL:
    action_dim = 2
    latent_dim = 4
    history_size = 2

    def step(self, window: Window, a: torch.Tensor) -> Window:
        z_next = window.last + torch.cat([a, torch.zeros_like(a)], dim=-1) * 0.1
        return window.push(a, z_next, self.history_size)


def test_cem_plan_chunking_and_make_controller():
    ll = _DummyLL()
    head = GoalActionHead(latent_dim=4, action_dim=2, hidden=16)
    cem = make_controller('cem', ll, samples=64, iters=2, horizon=2)
    head_cem = make_controller('head+cem', ll, head=head, samples=32, iters=2, horizon=2)
    assert isinstance(cem, ModelCEMController)
    assert isinstance(head_cem, ModelCEMController)
    assert isinstance(head_cem.proposal, HeadController)

    # B=130, S=64 => B*S=8320 > 4096 triggers chunking along B
    w = Window.single(torch.zeros(130, 4), action_dim=2)
    cmd = torch.ones(130, 4)
    out = cem(w, cmd)
    assert out.shape == (130, 2)
    assert torch.isfinite(out).all()
