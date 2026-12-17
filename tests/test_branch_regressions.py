import torch

from leom.controller import HeadController
from leom.heads import FlowActionHead, OptionModel
from leom.hops import Hops
from leom.lowlevel import Window
from leom.planner import CommandPlanner, PlannerConfig, score_candidates
from leom.stage2 import option_step


def test_middle_mask_blocks_later_gradients():
    model = OptionModel(3, hidden=16)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    z = torch.zeros(2, 3)
    steps = [
        Hops(
            z,
            z,
            torch.ones_like(z, requires_grad=True),
            torch.ones(2),
            torch.ones(2, dtype=torch.bool),
            torch.zeros(2),
        )
        for _ in range(3)
    ]
    steps[1].unc[0] = 1.0
    idx = torch.arange(2)
    option_step(
        model,
        opt,
        steps[0],
        idx,
        torch.ones(2, dtype=torch.bool),
        chain_steps=steps,
        chain_idx=idx,
        w_chain=1.0,
        u_max=1.0,
    )
    for hop in steps[1:]:
        assert hop.landing.grad[0].abs().sum() == 0
        assert hop.landing.grad[1].abs().sum() > 0


def test_terminal_reducers():
    def om(z, c):
        samples = z.new_tensor([[[-1.0], [3.0]]]).expand(len(z), -1, -1)
        return dict(
            landings=samples, landing=samples[:, 0], tau=z.new_ones(len(z)), p_logit=z.new_zeros(len(z))
        )

    z = torch.zeros(1, 1)
    w = Window.single(z, 2)
    cfg = PlannerConfig(
        om_samples=2, w_dist=1.0, w_tau=0.0, w_fail=0.0, min_hop_dist=0.0, cvar_alpha=0.0
    )
    planner = CommandPlanner(om, lambda a, b: (a - b).norm(dim=-1), None, cfg)
    commands = torch.zeros(8, 1)
    costs, _ = score_candidates(planner, w, z, commands)
    assert (costs == 2).all()  # distance at the mean is only 1
    cfg.cvar_alpha = 0.5
    assert (score_candidates(planner, w, z, commands)[0] == 3).all()


def test_paired_noise_and_no_discard():
    class Record:
        def next(self, w, a):
            self.actions = a
            return w.last

    model = FlowActionHead(3, 10, hidden=16, depth=1, n_steps=1)
    ll = Record()
    z = torch.zeros(1, 3)
    w = Window.single(z, 10)
    one = HeadController(model)(w, z, gen=torch.Generator().manual_seed(1))
    many = HeadController(model, ll, 8, 12)(w, z, gen=torch.Generator().manual_seed(1))
    torch.testing.assert_close(one, ll.actions[:1])
    torch.testing.assert_close(one, many)
