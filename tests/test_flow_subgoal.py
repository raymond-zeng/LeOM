import pytest
import torch

from leom.heads import FlowMatchingSubgoalHead, SubgoalHead
from leom.hops import Hops
from leom.planner import CommandPlanner, PlannerConfig, imagined_episodes
from leom.stage2 import ImaginedTrajPool, subgoal_adapt_step
from leom.toy import ToyWorld, greedy, make_buffer
from leom.train_subgoal import load_subgoal, subgoal_checkpoint


def _train_bimodal_proposers(steps=600, seed=0):
    """Bimodal detour task: from z=(0,0) to g=(1,0), valid k=2 subgoals sit at
    (0.5, +0.4) or (0.5, -0.4) (e.g. going above or below a central obstacle)."""
    torch.manual_seed(seed)
    D, k_max = 2, 4
    mlp_head = SubgoalHead(D, k_max=k_max, hidden=64, depth=2, gap=0.25)
    fm_head = FlowMatchingSubgoalHead(
        D, k_max=k_max, hidden=64, depth=2, gap=0.25, scale=0.4, n_steps=12, time_dim=32
    )
    opt_m = torch.optim.AdamW(mlp_head.parameters(), lr=3e-3)
    opt_f = torch.optim.AdamW(fm_head.parameters(), lr=3e-3)

    B = 256
    for _ in range(steps):
        z = torch.randn(B, 2) * 0.02
        g = torch.tensor([[1.0, 0.0]]).expand(B, 2) + torch.randn(B, 2) * 0.02
        k = torch.full((B,), 2, dtype=torch.long)
        sign = torch.where(torch.rand(B) < 0.5, 1.0, -1.0)
        target = torch.stack([
            torch.full((B,), 0.5) + torch.randn(B) * 0.02,
            0.4 * sign + torch.randn(B) * 0.02,
        ], dim=-1)

        loss_m = (mlp_head(z, g, k) - target).pow(2).mean()
        opt_m.zero_grad(set_to_none=True)
        loss_m.backward()
        opt_m.step()

        loss_f = fm_head.loss(z, g, k, target)
        opt_f.zero_grad(set_to_none=True)
        loss_f.backward()
        opt_f.step()

    mlp_head.eval()
    fm_head.eval()
    return mlp_head, fm_head


def test_flow_matching_captures_multimodal_subgoals():
    mlp_head, fm_head = _train_bimodal_proposers(steps=600, seed=0)
    z = torch.zeros(512, 2)
    g = torch.tensor([[1.0, 0.0]]).expand(512, 2)
    k = torch.full((512,), 2, dtype=torch.long)

    with torch.no_grad():
        pred_m = mlp_head(z, g, k)
        pred_f = fm_head(z, g, k)

    # MSE head averages the two modes into the blocked obstacle center y ~ 0
    assert pred_m[:, 1].abs().mean().item() < 0.08

    # Flow matching generates sharp samples on BOTH modes (+0.4 and -0.4),
    # with almost none falling in the blocked gap |y| < 0.15
    pos_frac = (pred_f[:, 1] > 0.2).float().mean().item()
    neg_frac = (pred_f[:, 1] < -0.2).float().mean().item()
    mid_frac = (pred_f[:, 1].abs() < 0.15).float().mean().item()
    assert pos_frac > 0.30
    assert neg_frac > 0.30
    assert mid_frac < 0.25
    assert pred_f[:, 0].mean().item() == pytest.approx(0.5, abs=0.08)


def test_flow_subgoal_checkpoint_roundtrip_and_chunking(tmp_path):
    torch.manual_seed(1)
    fm = FlowMatchingSubgoalHead(6, k_max=4, hidden=32, depth=2, gap=0.5, scale=torch.full((6,), 1.5), n_steps=6)
    fm.eval()
    p = tmp_path / 'fm.pt'
    torch.save(subgoal_checkpoint(fm), p)
    loaded = load_subgoal(p, 'cpu')
    assert isinstance(loaded, FlowMatchingSubgoalHead)
    assert torch.allclose(loaded.scale, fm.scale)
    assert loaded.n_steps == 6

    z, g = torch.randn(40, 6), torch.randn(40, 6)
    k = torch.randint(1, 5, (40,))
    with torch.no_grad():
        g1 = torch.Generator().manual_seed(42)
        y_full = loaded.sample(z, g, k, gen=g1, chunk=100)
        g2 = torch.Generator().manual_seed(42)
        y_chunk = loaded.sample(z, g, k, gen=g2, chunk=100)
        assert torch.allclose(y_full, y_chunk, atol=1e-6)
        # chunked call returns valid finite tensor of identical shape
        y_small = loaded.sample(z, g, k, chunk=13)
        assert y_small.shape == (40, 6) and torch.isfinite(y_small).all()

    # Legacy MLP checkpoint without 'kind' still loads as SubgoalHead
    mlp_h = SubgoalHead(6, k_max=4, hidden=32, depth=3, gap=0.5)
    p_old = tmp_path / 'old_mlp.pt'
    torch.save({'state': mlp_h.state_dict(), 'latent_dim': 6, 'k_max': 4, 'hidden': 32}, p_old)
    loaded_mlp = load_subgoal(p_old, 'cpu')
    assert isinstance(loaded_mlp, SubgoalHead)


def test_flow_proposer_plans_detour_with_zero_bank():
    """With bank=None, snap=0, mix_bank=0, the flow proposer generates both
    detour modes so OptionModel selects the controller-feasible route."""
    _, fm_head = _train_bimodal_proposers(steps=600, seed=2)

    class UpperOnlyOptionModel(torch.nn.Module):
        def forward(self, z, c):
            # Only upper detour (y > 0.2) succeeds; lower detour / straight fail
            ok = c[:, 1] > 0.2
            p_logit = torch.where(ok, torch.tensor(5.0), torch.tensor(-5.0))
            landing = torch.where(ok[:, None], c, z)
            return {'landing': landing, 'p_logit': p_logit, 'tau': torch.full((len(z),), 2.0)}

    om = UpperOnlyOptionModel()
    cost = lambda a, b: (a - b).norm(dim=-1)
    cfg = PlannerConfig(n_hops=1, samples=32, iters=1, search='learned',
                        snap=0, mix_bank=0.0, p_direct=0.0)
    planner = CommandPlanner(om, cost, bank=None, cfg=cfg, proposer=fm_head)

    z = torch.zeros(4, 2)
    g = torch.tensor([[1.0, 0.0]]).expand(4, 2)
    cmds, pred = planner.plan(z, g)
    # Every query chooses the feasible upper detour with bank=None
    assert (cmds[:, 0, 1] > 0.2).all()
    assert (pred['p'][:, 0] > 0.9).all()


def test_imagination_subgoal_adaptation_prunes_infeasible_mode():
    """Adapting a bimodal flow proposer in imagination under an asymmetric
    OptionModel shifts proposals onto the controller-feasible (+y) mode."""
    _, fm_head = _train_bimodal_proposers(steps=600, seed=3)
    fm_head.requires_grad_(True)

    # Synthetic buffer containing bimodal trajectories (z -> +0.4 or -0.4 -> g)
    N_ep = 80
    zs, acts, eps_id = [], [], []
    for ep in range(N_ep):
        sign = 1.0 if ep % 2 == 0 else -1.0
        pts = torch.tensor([
            [0.0, 0.0],
            [0.25, 0.2 * sign],
            [0.5, 0.4 * sign],
            [0.75, 0.2 * sign],
            [1.0, 0.0],
        ])
        zs.append(pts)
        acts.append(torch.zeros(5, 2))
        eps_id.append(torch.full((5,), ep, dtype=torch.int32))
    from leom.data import LatentBuffer
    buf = LatentBuffer(
        torch.cat(zs), torch.cat(acts), torch.cat(eps_id),
        frameskip=1, history=1, action_mean=torch.zeros(2), action_std=torch.ones(2),
    )

    class UpperOnlyOM(torch.nn.Module):
        def forward(self, z, c):
            ok = c[:, 1] > 0.1
            return {
                'landing': torch.where(ok[:, None], c, z),
                'p_logit': torch.where(ok, torch.tensor(5.0), torch.tensor(-5.0)),
                'tau': torch.full((len(z),), 2.0),
            }

    om = UpperOnlyOM()
    cost = lambda a, b: (a - b).norm(dim=-1)
    # Imagined trajectories from the swapped controller only traverse the +y corridor
    traj_z = torch.tensor([
        [0.0, 0.0], [0.25, 0.2], [0.5, 0.4], [0.75, 0.2], [1.0, 0.0]
    ])[None].repeat(32, 1, 1)
    pool = ImaginedTrajPool()
    pool.add(traj_z, torch.zeros(32, 4))

    hops = Hops(
        z0=torch.zeros(64, 2),
        command=torch.tensor([[0.5, 0.4]]).repeat(64, 1),
        landing=torch.tensor([[0.5, 0.4]]).repeat(64, 1),
        tau=torch.full((64,), 2.0),
        success=torch.ones(64, dtype=torch.bool),
        unc=torch.zeros(64),
    )
    keep = torch.ones(64, dtype=torch.bool)
    opt = torch.optim.AdamW(fm_head.parameters(), lr=2e-3)

    for _ in range(250):
        st = subgoal_adapt_step(
            fm_head, opt, om, cost, hops, keep, buf,
            batch=128, goal_max=4, traj_pool=pool,
            off_frac=0.4, traj_frac=0.4, p_gamma=2.0,
        )
    assert 'sg_loss' in st

    fm_head.eval()
    with torch.no_grad():
        z_eval = torch.zeros(256, 2)
        g_eval = torch.tensor([[1.0, 0.0]]).expand(256, 2)
        k_eval = torch.full((256,), 2, dtype=torch.long)
        samps = fm_head(z_eval, g_eval, k_eval)
    # After imagination adaptation, almost all samples should route through +y
    assert (samps[:, 1] > 0.15).float().mean().item() > 0.85


def test_imagined_episodes_return_traj_on_toy():
    world, pi = ToyWorld(), greedy()
    buf = make_buffer(world, n_episodes=20, seed=0)

    class IdentityOM(torch.nn.Module):
        def forward(self, z, c):
            return {'landing': c, 'p_logit': torch.full((len(z),), 5.0), 'tau': torch.ones(len(z))}

    om = IdentityOM()
    cfg = PlannerConfig(n_hops=1, samples=4, iters=1, search='unconstrained',
                        support=4, bank_sample=32, T_max=4, eps=0.05)
    planner = CommandPlanner(om, lambda a, b: (a - b).norm(dim=-1), buf.z, cfg)
    from leom.planner import HierAgent
    agent = HierAgent(world, pi, om, planner)
    rate, traj_z, traj_u = imagined_episodes(world, agent, buf, n=8, steps=6, return_traj=True)
    assert 0.0 <= rate <= 1.0
    assert traj_z.shape == (8, 7, 2)
    assert traj_u.shape == (8, 6)
    pool = ImaginedTrajPool()
    pool.add(traj_z, traj_u)
    z, g, k, tgt, w = pool.sample_hindsight(16, k_max=3, goal_max=5)
    assert z.shape == (16, 2) and tgt.shape == (16, 2) and w.shape == (16,)
