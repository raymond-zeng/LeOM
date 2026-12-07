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


def test_min_hop_dist_filtering():
    B, S, K, D = 1, 2, 1, 2
    z = torch.zeros(B, D)
    g = torch.tensor([[10.0, 0.0]])

    # Candidate 0: hop command is at distance 1.0 (< min_hop_dist 3.0)
    # Candidate 1: hop command is at distance 5.0 (>= min_hop_dist 3.0)
    cmds = torch.zeros(B, S, K, D)
    cmds[0, 0, 0] = torch.tensor([1.0, 0.0])
    cmds[0, 1, 0] = torch.tensor([5.0, 0.0])

    # Both land at 5.0 with same p and tau
    landings = torch.tensor([[5.0, 0.0], [5.0, 0.0]])
    p_logits = torch.tensor([5.0, 5.0])
    taus = torch.tensor([1.0, 1.0])

    om = DummyOptionModel(landings, p_logits, taus)
    cost = lambda a, b: (a - b).norm(dim=-1)
    bank = torch.zeros(10, D)

    # Without min_hop_dist
    cfg_unconstrained = PlannerConfig(n_hops=1, samples=2, min_hop_dist=0.0)
    planner_uncon = CommandPlanner(om, cost, bank, cfg_unconstrained)
    cost_uncon, _ = planner_uncon.evaluate(z, g, cmds)
    assert torch.isclose(cost_uncon[0, 0], cost_uncon[0, 1])

    # With min_hop_dist = 3.0: Candidate 0 gets penalized
    cfg_filtered = PlannerConfig(n_hops=1, samples=2, min_hop_dist=3.0)
    planner_filt = CommandPlanner(om, cost, bank, cfg_filtered)
    cost_filt, _ = planner_filt.evaluate(z, g, cmds)
    assert cost_filt[0, 0] > cost_filt[0, 1] + 5000.0


def test_hilbert_linear_cost():
    from leom.distance import make_cost
    gamma = 0.99
    # Suppose true step distance is 50
    d_true = 50.0
    v_discounted = (1.0 - (gamma ** d_true)) / (1.0 - gamma)

    mock_head = lambda z, g: torch.tensor([v_discounted])
    cost_fn = make_cost('hilbert_linear', heads={'hilbert': mock_head})

    z = torch.zeros(1, 2)
    g = torch.zeros(1, 2)
    d_est = cost_fn(z, g)

    assert torch.isclose(d_est, torch.tensor([d_true]), atol=1e-3)


def test_prefix_penalty_propagation():
    # 2-hop plan: Cand 0 has invalid hop 0, valid hop 1.
    # Cand 1 has valid hop 0, valid hop 1.
    B, S, K, D = 1, 2, 2, 2
    z = torch.zeros(B, D)
    g = torch.tensor([[10.0, 0.0]])

    cmds = torch.zeros(B, S, K, D)
    # Cand 0: hop 0 is short (1.0), hop 1 is valid (5.0 from landing)
    cmds[0, 0, 0] = torch.tensor([1.0, 0.0])
    cmds[0, 0, 1] = torch.tensor([7.0, 0.0])
    # Cand 1: hop 0 is valid (4.0), hop 1 is valid (4.0)
    cmds[0, 1, 0] = torch.tensor([4.0, 0.0])
    cmds[0, 1, 1] = torch.tensor([8.0, 0.0])

    landings = torch.tensor([[2.0, 0.0], [4.0, 0.0], [7.0, 0.0], [8.0, 0.0]])
    p_logits = torch.full((4,), 5.0)
    taus = torch.full((4,), 1.0)
    om = DummyOptionModel(landings, p_logits, taus)
    cost = lambda a, b: (a - b).norm(dim=-1)
    bank = torch.zeros(10, D)

    cfg = PlannerConfig(n_hops=2, samples=2, min_hop_dist=3.0)
    planner = CommandPlanner(om, cost, bank, cfg)
    cost_res, pred = planner.evaluate(z, g, cmds)

    # Cand 0 must be heavily penalized (> 5000) at its best prefix because hop 0 was short
    assert cost_res[0, 0] > 5000.0
    # Cand 1 should be unpenalized and strictly win
    assert cost_res[0, 1] < 100.0
    assert cost_res[0, 0] > cost_res[0, 1] + 5000.0


def test_proposer_agent():
    from leom.planner import ProposerAgent

    # Mock controller and proposer
    ctrl_called = []
    def mock_ctrl(window, cmd):
        ctrl_called.append(cmd.clone())
        return torch.ones(len(cmd), 2)

    def mock_proposer(z, goal):
        return goal * 0.5

    agent = ProposerAgent(mock_ctrl, mock_proposer, T_max=4, eps=1.0)
    agent.reset(1, 'cpu')

    class MockWindow:
        last = torch.zeros(1, 2)
    win = MockWindow()
    goal = torch.tensor([[10.0, 0.0]])

    # Act 1: should propose goal * 0.5 = [5.0, 0.0]
    a1 = agent.act(win, goal)
    assert len(ctrl_called) == 1
    assert torch.allclose(ctrl_called[0], torch.tensor([[5.0, 0.0]]))
    assert agent.counts['proposals'] == 1
    assert agent.steps[0] == 1

    # Next 3 steps (steps 2, 3, 4): should keep same command (steps increments to 4)
    for _ in range(3):
        agent.act(win, goal)
    assert agent.counts['proposals'] == 1
    assert agent.steps[0] == 4

    # Step 5: enters with steps=4 >= T_max=4, triggers timeout and new proposal
    agent.act(win, goal)
    assert agent.counts['timeout'] == 1
    assert agent.counts['proposals'] == 2


def test_weakened_anisotropic():
    from leom.controller import Weakened

    class MockBase:
        def __call__(self, window, command):
            # 1 batch, fs=2, action_dim=2 -> 4 values: [vx1, vy1, vx2, vy2]
            # vx1 = -1.0 (negative), vy1 = 2.0, vx2 = 1.0 (positive), vy2 = -0.5
            return torch.tensor([[-1.0, 2.0, 1.0, -0.5]])

    base = MockBase()
    # Throttle negative x (dim 0) by 0.2
    w = Weakened(base, frameskip=2, env_action_dim=2, aniso_dim=0, aniso_scale=0.2, aniso_sign=-1)

    act = w(None, None)
    # Expected: vx1 throttled to -0.2, vy1 remains 2.0, vx2 remains 1.0, vy2 remains -0.5
    expected = torch.tensor([[-0.2, 2.0, 1.0, -0.5]])
    assert torch.allclose(act, expected, atol=1e-5)


def test_direct_goal_gate_and_no_bank():
    class DualOM(torch.nn.Module):
        def forward(self, z, c):
            # High p for z near 0, low p for z near -10
            close = (z[:, 0] > -1.0)
            p_logit = torch.where(close, torch.tensor(5.0), torch.tensor(-5.0))
            return {
                'landing': c.clone(),
                'p_logit': p_logit,
                'tau': torch.full((len(z),), 2.0),
            }

    class MockProposer(torch.nn.Module):
        k_max = 4

        def forward(self, z, g, k):
            return 0.5 * (z + g)

    om = DualOM()
    cost = lambda a, b: (a - b).norm(dim=-1)
    cfg = PlannerConfig(n_hops=2, samples=4, iters=1, search='learned',
                        snap=0, p_direct=0.8)
    # No bank passed at all (drops the 2.2M store when snap=0)
    planner = CommandPlanner(om, cost, None, cfg, proposer=MockProposer())

    z = torch.tensor([[0.0, 0.0], [-10.0, 0.0]])
    g = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    cmds, pred = planner.plan(z, g)

    # Row 0 gated directly to g; Row 1 searched via proposer (midpoint [-4.5, 0.0])
    assert planner.last_direct.tolist() == [True, False]
    assert planner.direct_hops == 1
    assert torch.allclose(cmds[0, 0], g[0])
    assert pred['k_best'][0].item() == 0
    # Gate checks B=2 rows once, then only searches the 1 ungated row (S=4, K=2 -> 2*4*2=16 om rows)
    assert planner.om_rows == 2 + 16

    # --goal-snap with the gate off: only the row inside the arrival radius of its goal commands the goal
    cfg_snap = PlannerConfig(n_hops=2, samples=4, iters=1, search='learned', snap=0, p_direct=0.0,
                             goal_snap=True, eps=2.0)
    planner_snap = CommandPlanner(om, cost, None, cfg_snap, proposer=MockProposer())
    cmds, pred = planner_snap.plan(z, g)
    assert planner_snap.last_direct.tolist() == [True, False]
    assert torch.allclose(cmds[0, 0], g[0]) and not torch.allclose(cmds[1, 0], g[1])
    # and without it, a gate-off planner never commands the goal directly
    cfg_off = PlannerConfig(n_hops=2, samples=4, iters=1, search='learned', snap=0, p_direct=0.0, eps=2.0)
    planner_off = CommandPlanner(om, cost, None, cfg_off, proposer=MockProposer())
    planner_off.plan(z, g)
    assert planner_off.last_direct.tolist() == [False, False]

    # Blind commanded ablation bypasses the direct gate
    cfg_cmd = PlannerConfig(n_hops=2, samples=4, iters=1, search='learned',
                            snap=0, p_direct=0.8, score='commanded')
    planner_cmd = CommandPlanner(om, cost, None, cfg_cmd, proposer=MockProposer())
    planner_cmd.plan(z, g)
    assert planner_cmd.last_direct.tolist() == [False, False]
    assert planner_cmd.direct_hops == 0

    # HierAgent with p_direct < p_hi still uses pi (mode=0) without fallback
    from leom.lowlevel import Window
    from leom.planner import HierAgent

    class DummyLL:
        action_dim = 2
        history_size = 1

    class RecCtrl:
        def __call__(self, w, cmd):
            return torch.zeros(len(cmd), 2)

    class BoomFallback:
        def __call__(self, w, cmd):
            raise AssertionError('fallback should not run on direct-gated rows')

    # Single close row -> p = sigmoid(5.0) = 0.993, test with p_hi=0.999 > p >= p_direct=0.5
    cfg_hi = PlannerConfig(n_hops=2, samples=4, iters=1, search='learned',
                           snap=0, p_direct=0.5, p_hi=0.999, p_lo=0.4)
    pl_hi = CommandPlanner(om, cost, None, cfg_hi, proposer=MockProposer())
    ag = HierAgent(DummyLL(), RecCtrl(), om, pl_hi, fallback=BoomFallback())
    ag.reset(1, 'cpu')
    ag.act(Window.single(z[:1], 2), g[:1])
    assert ag.counts['direct'] == 1
    assert ag.counts['tier_search'] == 0
    assert ag.mode[0].item() == 0
    # evaluate --trace reads these: nothing was open before the first act, so nothing closed
    assert ag.last_closed.tolist() == [False] and ag.last_arrived.tolist() == [False]
    assert (ag.active & (ag.steps == 1)).tolist() == [True]


def test_mix_bank_and_commanded_wfail():
    class FailBadXOptionModel(torch.nn.Module):
        def forward(self, z, c):
            # Commands at y > 0 are detour waypoints that reliably land there; y <= 0 fail
            ok = c[:, 1] > 0.5
            p_logit = torch.where(ok, torch.tensor(5.0), torch.tensor(-5.0))
            landing = torch.where(ok[:, None], c, z)
            return {'landing': landing, 'p_logit': p_logit, 'tau': torch.full((len(z),), 2.0)}

    class StaleXProposer(torch.nn.Module):
        k_max = 4

        def forward(self, z, g, k):
            # Always proposes straight along x (y = 0, blocked!)
            return torch.stack([0.5 * (z[:, 0] + g[:, 0]), torch.zeros_like(z[:, 1])], -1)

    om = FailBadXOptionModel()
    cost = lambda a, b: (a - b).norm(dim=-1)
    # Bank has a clean detour waypoint at (5.0, 2.0)
    bank = torch.tensor([[5.0, 2.0]] * 8)
    z = torch.tensor([[0.0, 0.0]])
    g = torch.tensor([[10.0, 0.0]])

    # Without mix_bank: proposer only offers y=0 -> forced to pick direct/blocked candidate
    cfg_no_mix = PlannerConfig(n_hops=1, samples=8, iters=1, search='learned',
                               snap=0, mix_bank=0.0, p_direct=0.0)
    cmds_no_mix, _ = CommandPlanner(om, cost, None, cfg_no_mix, proposer=StaleXProposer()).plan(z, g)
    assert cmds_no_mix[0, 0, 1].item() == pytest.approx(0.0)

    # With mix_bank=0.5 (including B=2 batch indexing): each query picks its own corridor detour
    bank2 = torch.tensor([[5.0, 2.0], [25.0, 2.0]] * 4)
    z2 = torch.tensor([[0.0, 0.0], [20.0, 0.0]])
    g2 = torch.tensor([[10.0, 0.0], [30.0, 0.0]])
    cfg_mix = PlannerConfig(n_hops=1, samples=32, iters=1, search='learned',
                            snap=0, mix_bank=0.5, bank_sample=32, support=1, p_direct=0.0)
    cmds_mix, _ = CommandPlanner(om, cost, bank2, cfg_mix, proposer=StaleXProposer()).plan(z2, g2)
    assert torch.allclose(cmds_mix[:, 0], torch.tensor([[5.0, 2.0], [25.0, 2.0]]))

    # commanded_wfail scores p_logit penalty even when assuming zk = ck (commanded)
    cfg_cw = PlannerConfig(n_hops=1, samples=2, iters=1, search='learned',
                           score='commanded_wfail', w_tau=0.0, w_dist=1.0, w_fail=5.0, p_direct=0.8)
    pl_cw = CommandPlanner(om, cost, bank, cfg_cw, proposer=StaleXProposer())
    cmds_eval = torch.tensor([[[[5.0, 0.0]], [[5.0, 2.0]]]])  # cand 0 blocked (p~0), cand 1 ok (p~1)
    score_cw, _ = pl_cw.evaluate(z, g, cmds_eval)
    assert score_cw[0, 0] > score_cw[0, 1] + 20.0
    # And score='commanded_wfail' skips direct-goal gate just like 'commanded'
    pl_cw.plan(z, g)
    assert pl_cw.direct_hops == 0







def test_cem_act_filter_throttles_exactly_once():
    """--weak-fallback: the tier-3 search seeded by the un-weakened pi rolls out and
    returns handicapped actions, throttled once; without a filter it is unchanged."""
    from leom.controller import ModelCEMController, Weakened
    from leom.lowlevel import LowLevel, Window

    class PointLL(LowLevel):
        history_size, latent_dim, action_dim = 1, 2, 2

        def __init__(self):
            super().__init__()
            self.seen = []

        def next(self, window, a_block):
            self.seen.append(a_block.clone())
            return window.last + a_block

    class Left:
        def __call__(self, window, command):
            return torch.tensor([[-1.0, 0.5]]).repeat(window.z.size(0), 1)

    weak = Weakened(Left(), frameskip=1, env_action_dim=2, aniso_dim=0, aniso_scale=0.2, aniso_sign=-1)
    win = Window.single(torch.zeros(3, 2), 2)
    goal = torch.tensor([[-5.0, 0.0]]).repeat(3, 1)  # only reachable through the throttled direction
    kw = dict(horizon=2, samples=16, elites=4, iters=2)

    ll = PointLL()
    a = ModelCEMController(ll, proposal=weak.base, act_filter=weak.apply, **kw)(win, goal)
    # every rolled-out action went through the handicap: a filtered x is never below -0.2 * a_max
    assert torch.cat(ll.seen)[:, 0].min() >= -0.2 * 3.0 - 1e-6
    assert a[:, 0].min() >= -0.2 * 3.0 - 1e-6
    # the incumbent is throttled once (-1 -> -0.2), not twice (-0.04)
    assert torch.allclose(ll.seen[0], torch.tensor([[-0.2, 0.5]]).repeat(3, 1))

    # default path: same draws, same output as before the flag existed, and unthrottled
    torch.manual_seed(0)
    ref = ModelCEMController(PointLL(), proposal=weak, **kw)(win, goal)
    torch.manual_seed(0)
    again = ModelCEMController(PointLL(), proposal=weak, act_filter=None, **kw)(win, goal)
    assert torch.equal(ref, again)
    assert ref[:, 0].min() < -0.2 * 3.0  # the unfiltered search does escape the handicap


def test_fallback_shares_the_handicap_of_a_weakened_pi():
    """evaluate's tier-3 search: with a weakened pi it acts through the handicap by
    default; --strong-fallback (rows from before the fix) and an intact pi do not."""
    from leom.controller import Weakened
    from leom.evaluate import make_fallback
    from leom.lowlevel import LowLevel, Window

    class PointLL(LowLevel):
        history_size, latent_dim, action_dim = 1, 2, 2

        def next(self, window, a_block):
            return window.last + a_block

    class Left:
        def __call__(self, window, command):
            return torch.tensor([[-1.0, 0.5]]).repeat(window.z.size(0), 1)

    weak = Weakened(Left(), frameskip=1, env_action_dim=2, aniso_dim=0, aniso_scale=0.2, aniso_sign=-1)
    win = Window.single(torch.zeros(8, 2), 2)
    goal = torch.tensor([[-5.0, 0.0]]).repeat(8, 1)  # only reachable through the throttled direction
    floor = -0.2 * 3.0 - 1e-6  # a filtered x is never below aniso_scale * a_max

    fb, kind = make_fallback(PointLL(), weak)
    assert kind == 'handicapped' and fb.proposal is weak.base
    assert fb(win, goal)[:, 0].min() >= floor
    fb, kind = make_fallback(PointLL(), weak, controller='cem')  # unseeded search: still filtered
    assert kind == 'handicapped' and fb.proposal is None
    assert fb(win, goal)[:, 0].min() >= floor

    fb, kind = make_fallback(PointLL(), weak, strong=True)
    assert kind == 'unhandicapped' and fb.act_filter is None
    assert fb(win, goal)[:, 0].min() < floor  # the old default: the search escapes the handicap
    fb, kind = make_fallback(PointLL(), Left())
    assert kind == 'search' and fb.act_filter is None
    assert make_fallback(PointLL(), weak, no_fallback=True) == (None, 'none')
