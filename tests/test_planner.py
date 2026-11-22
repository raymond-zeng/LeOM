import torch
import pytest

from leom.planner import CommandPlanner, PlannerConfig


class DummyOptionModel(torch.nn.Module):
    def __init__(self, landings, p_logits, taus):
        super().__init__()
        self.landings = landings
        self.p_logits = p_logits
        self.taus = taus

    def forward(self, z, c):
        # returns predefined outputs matching the batch size
        B = z.size(0)
        return {
            'landing': self.landings[:B],
            'p_logit': self.p_logits[:B],
            'tau': self.taus[:B],
        }


def test_progress_scoring():
    # z is at 0, goal g is at 10 (cost = ||z - g||)
    B, S, K, D = 1, 2, 1, 2
    z = torch.zeros(B, D)
    g = torch.tensor([[10.0, 0.0]])

    # Candidate 0: high progress, high probability
    # land at 8.0 (distance to goal becomes 2.0), p = sigmoid(5.0) ~ 0.993, tau = 2.0
    # Candidate 1: low progress, high probability (stays at 0.5, distance to goal becomes 9.5)
    # land at 0.5, p = sigmoid(5.0) ~ 0.993, tau = 2.0
    landings = torch.tensor([[8.0, 0.0], [0.5, 0.0]])
    p_logits = torch.tensor([5.0, 5.0])
    taus = torch.tensor([2.0, 2.0])

    om = DummyOptionModel(landings, p_logits, taus)
    cost = lambda a, b: (a - b).norm(dim=-1)
    bank = torch.zeros(10, D)

    # Under score='progress':
    # expected_dist = p * V(landing, g) + (1-p) * V(z, g)
    # For Cand 0: 0.993 * 2.0 + 0.007 * 10.0 ≈ 2.05
    # For Cand 1: 0.993 * 9.5 + 0.007 * 10.0 ≈ 9.50
    # Cand 0 cost should be significantly lower than Cand 1
    cfg_prog = PlannerConfig(n_hops=1, samples=2, score='progress', w_tau=1.0, w_dist=1.0)
    planner_prog = CommandPlanner(om, cost, bank, cfg_prog)

    cmds = torch.zeros(B, S, K, D)
    cost_prog, pred_prog = planner_prog.evaluate(z, g, cmds)

    assert cost_prog[0, 0] < cost_prog[0, 1]
    assert torch.isclose(cost_prog[0, 0], torch.tensor(2.0 + 2.05), atol=0.1)


def test_progress_scoring_p_min_penalty():
    B, S, K, D = 1, 1, 1, 2
    z = torch.zeros(B, D)
    g = torch.tensor([[10.0, 0.0]])

    # land at 9.0 (dist 1.0), but p is low: logit = -2.0 -> p ~ 0.119
    landings = torch.tensor([[9.0, 0.0]])
    p_logits = torch.tensor([-2.0])
    taus = torch.tensor([2.0])

    om = DummyOptionModel(landings, p_logits, taus)
    cost = lambda a, b: (a - b).norm(dim=-1)
    bank = torch.zeros(10, D)

    # Without p_min constraint
    cfg_no_pmin = PlannerConfig(n_hops=1, samples=1, score='progress', w_tau=0.0, w_dist=1.0, p_min=0.0)
    planner_no_pmin = CommandPlanner(om, cost, bank, cfg_no_pmin)
    cost_no_pmin, _ = planner_no_pmin.evaluate(z, g, torch.zeros(B, S, K, D))

    # With p_min constraint: p_min = 0.5, w_fail = 100.0 -> penalty = 100 * (0.5 - 0.119) ≈ 38.1
    cfg_pmin = PlannerConfig(n_hops=1, samples=1, score='progress', w_tau=0.0, w_dist=1.0, p_min=0.5, w_fail=100.0)
    planner_pmin = CommandPlanner(om, cost, bank, cfg_pmin)
    cost_pmin, _ = planner_pmin.evaluate(z, g, torch.zeros(B, S, K, D))

    assert cost_pmin[0, 0] > cost_no_pmin[0, 0] + 30.0
