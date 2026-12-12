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



