import torch

from leom.heads import FlowMatchingSubgoalHead
from leom.planner import CommandPlanner, PlannerConfig


class _DetourOM:
    """Synthetic 2D option model with a blocked direct path and a 2-hop upper detour:
      start=(0,0), goal=(10,0).
      - Direct moves toward x>0 at y=0 (e.g. y in [-1, 1]) fail (p=0.05, land at z0).
      - Hop 1 to upper waypoint (0, 5) succeeds (p=0.95) when from near (0,0).
      - Hop 2 from (0, 5) to (10, 5) succeeds (p=0.95).
      - Hop 3 from (10, 5) to (10, 0) succeeds (p=0.95).
    """

    def __call__(self, z, c):
        B = z.size(0)
        # Check whether moving horizontally across the wall (x<3 to x>3 while y<3)
        blocked_wall = (z[:, 0] < 3.0) & (c[:, 0] > 3.0) & ((z[:, 1] < 3.0) | (c[:, 1] < 3.0))
        too_far = (c - z).norm(dim=-1) > 11.5
        fail = blocked_wall | too_far
        land = torch.where(fail[:, None], z, c)
        p_logit = torch.where(fail, torch.full((B,), -3.0, device=z.device), torch.full((B,), 3.0, device=z.device))
        tau = torch.where(fail, torch.full((B,), 8.0, device=z.device), torch.full((B,), 3.0, device=z.device))
        return {'landing': land, 'p_logit': p_logit, 'tau': tau}


class _BadOODProposer:
    """Out-of-distribution proposer that always proposes straight into the blocked wall."""

    k_max = 4

    def __call__(self, z, g, k):
        return 0.5 * z + 0.5 * g


def test_beam_search_stitches_detour_with_local_bank():
    torch.manual_seed(0)
    om = _DetourOM()
    cost = lambda a, b: (a - b).norm(dim=-1)
    # Dense grid bank covering both the detour waypoints and irrelevant states
    xs = torch.linspace(-2.0, 12.0, 8)
    ys = torch.linspace(-2.0, 8.0, 6)
    gx, gy = torch.meshgrid(xs, ys, indexing='ij')
    bank = torch.stack([gx.flatten(), gy.flatten()], dim=-1)

    cfg = PlannerConfig(
        n_hops=3,
        search='beam',
        beam_width=16,
        beam_branch=16,
        mix_bank=1.0,
        local_bank_k=32,
        min_hop_dist=1.0,
        p_direct=0.0,
        w_tau=0.5,
        w_dist=4.0,
        w_fail=5.0,
    )
    pl = CommandPlanner(om, cost, bank, cfg, proposer=_BadOODProposer())
    z = torch.tensor([[0.0, 0.0]])
    g = torch.tensor([[10.0, 0.0]])
    cmds, pred = pl.plan(z, g)
    k_last = int(pred['k_best'][0].item())
    # Must discover a multi-hop detour above y>=3 with high reliability, avoiding the wall at y=0
    assert k_last >= 1
    assert pred['p'][0, :k_last + 1].min().item() > 0.8
    assert cost(pred['landing'][0, k_last:k_last + 1], g[0:1]).item() < 3.5


def test_beam_search_prefix_stopping_and_chunking():
    om = _DetourOM()
    cost = lambda a, b: (a - b).norm(dim=-1)
    fm = FlowMatchingSubgoalHead(latent_dim=2, k_max=4, hidden=32, depth=2, n_steps=2)
    cfg = PlannerConfig(
        n_hops=4,
        search='beam',
        beam_width=4,
        beam_branch=4,
        mix_bank=0.0,
        p_direct=0.0,
        w_tau=1.0,
        w_dist=4.0,
        w_fail=5.0,
    )
    pl = CommandPlanner(om, cost, None, cfg, proposer=fm)
    # B=1100 triggers B*W*M = 17,600 > 16,384 batch chunking inside plan_beam
    z = torch.zeros(1100, 2)
    g = torch.tensor([[2.0, 0.0]]).expand(1100, 2).clone()
    cmds, pred = pl.plan(z, g)
    assert cmds.shape == (1100, 4, 2)
    assert pred['k_best'].shape == (1100,)
    # g=(2,0) is directly reachable in 1 hop -> k_best == 0 and cmd_0 == g
    assert (pred['k_best'] == 0).all()
    assert torch.allclose(cmds[:, 0], g)


def test_beam_diversity_and_hysteresis():
    torch.manual_seed(2)
    om = _DetourOM()
    cost = lambda a, b: (a - b).norm(dim=-1)
    fm = FlowMatchingSubgoalHead(latent_dim=2, k_max=4, hidden=32, depth=2, n_steps=2)

    # _select_beam must separate clusters by >= min_div when alternatives exist
    total_b = torch.tensor([[1.0, 1.1, 1.2, 2.0, 2.1, 3.0]])
    land_b = torch.tensor([[[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [5.0, 0.0], [5.1, 0.0], [10.0, 0.0]]])
    picks = CommandPlanner._select_beam(total_b, land_b, W=3, min_div=1.0)
    assert picks.tolist() == [[0, 3, 5]]

    # With large replan_hyst, plan_beam preserves `prev` when fresh draws don't beat it by margin
    cfg = PlannerConfig(
        n_hops=3, search='beam', beam_width=4, beam_branch=4, beam_root=8,
        beam_div=0.5, replan_hyst=100.0, p_direct=0.0,
    )
    pl = CommandPlanner(om, cost, None, cfg, proposer=fm)
    z = torch.zeros(2, 2)
    g = torch.tensor([[8.0, 0.0], [8.0, 0.0]])
    prev = torch.tensor([[[0.0, 4.0], [8.0, 4.0], [8.0, 0.0]],
                         [[0.0, 4.0], [8.0, 4.0], [8.0, 0.0]]])
    cmds, _ = pl.plan(z, g, prev=prev)
    assert torch.allclose(cmds[:, 0], prev[:, 0])

    # With prev_mask=[True, False], only row 0 keeps prev; row 1 ignores prev despite large replan_hyst.
    prev_mask = torch.tensor([True, False])
    cmds2, _ = pl.plan(z, g, prev=prev, prev_mask=prev_mask)
    assert torch.allclose(cmds2[0, 0], prev[0, 0])
    assert not torch.allclose(cmds2[1, 0], prev[1, 0])


def test_hier_agent_gates_prev_on_timeout_and_near_goal():
    from leom.lowlevel import LowLevel, Window
    from leom.planner import HierAgent

    class DummyLL(LowLevel):
        history_size, latent_dim, action_dim = 1, 2, 2

        def next(self, window, a):
            return window.last + a

    torch.manual_seed(0)
    om = _DetourOM()
    cost = lambda a, b: (a - b).norm(dim=-1)
    fm = FlowMatchingSubgoalHead(latent_dim=2, k_max=4, hidden=32, depth=2, n_steps=2)
    cfg = PlannerConfig(
        n_hops=3, search='beam', beam_width=4, beam_branch=4, beam_root=8,
        replan_hyst=1.5, T_max=2, eps=1.0, surprise=10.0, p_direct=0.0,
    )
    pl = CommandPlanner(om, cost, None, cfg, proposer=fm)
    seen = []
    orig_plan = pl.plan

    def spy_plan(*args, **kwargs):
        pm = kwargs.get('prev_mask')
        seen.append(None if pm is None else pm.tolist())
        return orig_plan(*args, **kwargs)

    pl.plan = spy_plan
    ag = HierAgent(DummyLL(), lambda w, c: torch.zeros(w.z.size(0), 2), om, pl)
    ag.reset(2, torch.device('cpu'))
    w = Window.single(torch.zeros(2, 2), 2)
    g = torch.tensor([[10.0, 0.0], [1.2, 0.0]])  # env 1 is within 1.5*eps after hop
    ag.act(w, g)  # step 0 -> initial plan
    assert seen[-1] is None and ag.has_prev.all()
    ag.act(w, g)  # step 1
    ag.act(w, g)  # step 2 -> timeout (steps == T_max == 2) clears has_prev before replan
    assert seen[-1] is None  # all cleared after timeout
    assert ag.counts['timeout'] == 2

    # When both envs arrive cleanly, env 1 (near goal < 1.5*eps) still drops hysteresis
    w_arr = Window.single(ag.cmd.clone(), 2)
    g2 = torch.stack([torch.tensor([50.0, 50.0]), ag.cmd[1].clone()])  # env 1 at goal (< 1.5*eps)
    ag.act(w_arr, g2)
    assert ag.counts['arrived'] == 2
    assert seen[-1] == [True, False]


def test_select_k_stratified_and_funnel_beam():
    import torch
    from leom.planner import CommandPlanner, PlannerConfig

    total_b = torch.tensor([[100.0, 50.0, 51.0, 52.0, 1.0, 53.0, 54.0, 55.0, 2.0]])
    k_idx = torch.tensor([-1, 0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    picks = CommandPlanner._select_k_stratified(total_b, k_idx, W=5, k_max=4)
    assert picks.shape == (1, 5)
    assert set(picks[0].tolist()) == {0, 1, 2, 3, 4}

    class _OM:
        def __call__(self, z, c):
            land = z + 0.5 * (c - z)
            return {'landing': land, 'tau': torch.ones(len(z)), 'p_logit': torch.full((len(z),), 3.0)}

    class _Prop:
        k_max = 4
        def __call__(self, z, g, k):
            step = k.float()[:, None] * 0.25
            return z + step * (g - z)

    cost = lambda x, y: (x - y).norm(dim=-1)
    cfg = PlannerConfig(
        n_hops=4, search='beam', beam_width=2, beam_branch=4, beam_root=8,
        beam_k_strat=True, beam_funnel=True, p_direct=0.0,
    )
    pl = CommandPlanner(_OM(), cost, None, cfg, proposer=_Prop())
    cmds, pred = pl.plan(torch.zeros(3, 2), torch.full((3, 2), 4.0))
    assert cmds.shape == (3, 4, 2)
    assert pred['k_best'].shape == (3,)
    # M0=8 -> W0=8 (b=2 -> 16), W1=4 (b=4 -> 8), W2=2 (b=4 -> 8) -> 8 + 16 + 8 + 8 = 40/env
    assert pl.om_rows == 3 * 40


def test_plan_tree_softmin_rejects_cliff_outlier():
    import torch
    from leom.planner import CommandPlanner, PlannerConfig

    class _CliffProp:
        k_max = 2
        def __call__(self, z, g, k):
            # From origin [0,0], k=1 proposes [1,0] (cliff), k=2 proposes [2,0] (safe basin)
            out = torch.zeros_like(z)
            at_origin = z[:, 0].abs() < 0.2
            out[at_origin] = torch.where((k[at_origin] == 1)[:, None],
                                         torch.tensor([[1.0, 0.0]]), torch.tensor([[2.0, 0.0]]))
            out[~at_origin] = torch.tensor([[3.0, 0.0]])
            return out

    class _CliffOM:
        def __call__(self, z, c):
            at_origin = z[:, 0].abs() < 0.2
            at_cliff = (z[:, 0] - 1.0).abs() < 0.2
            is_goal_cmd = (c[:, 0] - 10.0).abs() < 0.2
            land = c.clone()
            # Cliff child 0 (g=[10,0]) hallucinates landing at [9.9,0], all others fail back to [0,0]
            land[at_cliff & is_goal_cmd] = torch.tensor([9.9, 0.0])
            land[at_cliff & ~is_goal_cmd] = torch.tensor([0.0, 0.0])
            # Safe basin ([2,0]) consistently lands at [9.0,0] across all children
            at_safe = (z[:, 0] - 2.0).abs() < 0.2
            land[at_safe] = torch.tensor([9.0, 0.0])
            # At origin: g=[10,0] fails badly at [0,0]; root [1,0] -> [1,0], root [2,0] -> [2,0]
            land[at_origin & is_goal_cmd] = torch.tensor([0.0, 0.0])
            return {'landing': land, 'tau': torch.ones(len(z)), 'p_logit': torch.full((len(z),), 5.0)}

    cost = lambda x, y: (x - y).norm(dim=-1)
    z = torch.zeros(1, 2)
    g = torch.tensor([[10.0, 0.0]])

    cfg_min = PlannerConfig(
        n_hops=2, search='beam', beam_root=4, beam_tree_fanout='3,4', beam_softmin=0.0,
        w_tau=0.0, w_fail=0.0, w_dist=1.0, p_direct=0.0,
    )
    cmds_min, _ = CommandPlanner(_CliffOM(), cost, None, cfg_min, proposer=_CliffProp()).plan(z, g)
    assert torch.allclose(cmds_min[0, 0], torch.tensor([1.0, 0.0]))

    cfg_soft = PlannerConfig(
        n_hops=2, search='beam', beam_root=4, beam_tree_fanout='3,4', beam_softmin=1.0,
        w_tau=0.0, w_fail=0.0, w_dist=1.0, p_direct=0.0,
    )
    cmds_soft, _ = CommandPlanner(_CliffOM(), cost, None, cfg_soft, proposer=_CliffProp()).plan(z, g)
    assert torch.allclose(cmds_soft[0, 0], torch.tensor([2.0, 0.0]))


def test_plan_tree_hysteresis_and_prev_mask():
    import torch
    from leom.planner import CommandPlanner, PlannerConfig

    class _OM:
        def __call__(self, z, c):
            return {'landing': 0.5 * (z + c), 'tau': torch.ones(len(z)), 'p_logit': torch.full((len(z),), 3.0)}

    class _Prop:
        k_max = 4
        def __call__(self, z, g, k):
            return 0.5 * (z + g)

    cost = lambda x, y: (x - y).norm(dim=-1)
    cfg = PlannerConfig(
        n_hops=4, search='beam', beam_root=8, beam_k_strat=True,
        beam_tree_fanout='4,3,3', beam_softmin=2.0, replan_hyst=100.0, p_direct=0.0,
    )
    pl = CommandPlanner(_OM(), cost, None, cfg, proposer=_Prop())
    z = torch.zeros(2, 2)
    g = torch.full((2, 2), 6.0)
    prev = torch.full((2, 3, 2), 1.23)
    prev_mask = torch.tensor([True, False])
    cmds, pred = pl.plan(z, g, prev=prev, prev_mask=prev_mask)
    assert cmds.shape == (2, 3, 2)
    assert pred['k_best'].max().item() <= 2
    assert torch.allclose(cmds[0], prev[0])
    assert not torch.allclose(cmds[1], prev[1])


def test_plan_verify_consensus_and_prev_mask():
    import torch
    from leom.planner import CommandPlanner, PlannerConfig

    class _VerifyProp:
        k_max = 2
        def __call__(self, z, g, k):
            at_origin = z[:, 0].abs() < 0.2
            out = torch.zeros_like(z)
            out[at_origin] = torch.where((k[at_origin] == 1)[:, None],
                                         torch.tensor([[1.0, 0.0]]), torch.tensor([[2.0, 0.0]]))
            # From [1,0], ~50% random glitch vs cliff drop; Stage 2 reveals instability
            at_cliff = (z[:, 0] - 1.0).abs() < 0.2
            # Make deterministic via k: k=1 glitch ([9.9,0]), k=2 drop ([0.0,0])
            out[at_cliff] = torch.where((k[at_cliff] == 1)[:, None],
                                        torch.tensor([[9.9, 0.0]]), torch.tensor([[0.0, 0.0]]))
            at_safe = (z[:, 0] - 2.0).abs() < 0.2
            out[at_safe] = torch.tensor([[9.0, 0.0]])
            return out

    class _VerifyOM:
        def __call__(self, z, c):
            land = c.clone()
            at_origin = z[:, 0].abs() < 0.2
            is_goal = (c[:, 0] - 10.0).abs() < 0.2
            land[at_origin & is_goal] = torch.tensor([0.0, 0.0])
            return {'landing': land, 'tau': torch.ones(len(z)), 'p_logit': torch.full((len(z),), 5.0)}

    cost = lambda x, y: (x - y).norm(dim=-1)
    z = torch.zeros(1, 2)
    g = torch.tensor([[10.0, 0.0]])

    # Root [1,0] hits [9.9,0] ~half the time (cost 0.1) and [0,0] ~half (cost 10.0), so verify_topq=1 sees 0.1
    # while verify_topq=6 (majority out of 8) sees bad mean > safe basin [2,0] (cost 1.0)
    torch.manual_seed(0)
    cfg1 = PlannerConfig(
        n_hops=2, search='beam', beam_root=4, verify_roots=2, verify_rollouts=8, verify_topq=1,
        w_tau=0.0, w_fail=0.0, w_dist=1.0, p_direct=0.0,
    )
    pl1 = CommandPlanner(_VerifyOM(), cost, None, cfg1, proposer=_VerifyProp())
    cmds1, _ = pl1.plan(z, g)
    assert torch.allclose(cmds1[0, 0], torch.tensor([1.0, 0.0]))
    assert pl1.om_rows == 4 * 2 + 2 * 7 * 1

    torch.manual_seed(0)
    cfg6 = PlannerConfig(
        n_hops=2, search='beam', beam_root=4, verify_roots=2, verify_rollouts=8, verify_topq=6,
        w_tau=0.0, w_fail=0.0, w_dist=1.0, p_direct=0.0,
    )
    cmds6, _ = CommandPlanner(_VerifyOM(), cost, None, cfg6, proposer=_VerifyProp()).plan(z, g)
    assert torch.allclose(cmds6[0, 0], torch.tensor([2.0, 0.0]))

    # Verify prev_mask gating with replan_hyst
    cfg_h = PlannerConfig(
        n_hops=2, search='beam', beam_root=4, verify_roots=2, verify_rollouts=4, verify_topq=2,
        replan_hyst=100.0, p_direct=0.0,
    )
    z2 = torch.zeros(2, 2)
    g2 = torch.tensor([[10.0, 0.0], [10.0, 0.0]])
    prev = torch.full((2, 2, 2), 3.33)
    cmds_h, _ = CommandPlanner(_VerifyOM(), cost, None, cfg_h, proposer=_VerifyProp()).plan(
        z2, g2, prev=prev, prev_mask=torch.tensor([True, False]),
    )
    assert torch.allclose(cmds_h[0], prev[0])
    assert not torch.allclose(cmds_h[1], prev[1])





