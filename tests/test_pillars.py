"""Unit tests for the Three Pillars + finisher-free FlowActionHead."""

import torch

from leom.common import seed_all
from leom.controller import HeadController, make_controller
from leom.distance import hop_smdp_td_step
from leom.heads import (FlowActionHead, FlowOptionModel, HilbertHead,
                        OptionEnsemble, ResidualQuasimetricHead)
from leom.hops import CommandProposal, generate_chained_hops, generate_hops
from leom.lowlevel import Window
from leom.planner import CommandPlanner, PlannerConfig
from leom.stage2 import dH_smdp_step, label_mask, option_step
from leom.tasks import TASKS
from leom.toy import ToyWorld, greedy, make_buffer
from leom.train_heads import build_heads, load_heads
from leom.train_option import load_option
from leom.train_subgoal import sample as sample_subgoal


def test_flow_action_head_and_world_model_selection(tmp_path):
    seed_all(0)
    D, A = 8, 4
    head = FlowActionHead(D, A, hidden=64, depth=2, n_steps=4)
    z = torch.randn(16, D)
    g = z + 0.05 * torch.randn(16, D)  # near-goal regime
    a_tgt = torch.randn(16, A).clamp(-2.0, 2.0)

    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    l0 = head.loss(z, g, a_tgt).item()
    for _ in range(30):
        loss = head.loss(z, g, a_tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    l1 = head.loss(z, g, a_tgt).item()
    assert l1 < l0

    # Drop-in forward & world-model best-of-M selection on ToyWorld (D=2, A=2)
    world = ToyWorld()
    f2 = FlowActionHead(2, 2, hidden=32, depth=2, n_steps=4, a_max=1.0).eval()
    ctrl_1 = HeadController(f2)
    ctrl_m = HeadController(f2, lowlevel=world, n_samples=8, select_radius=0.0)
    ctrl_r = make_controller('head', world, f2, n_samples=8, select_radius=0.5)
    w = Window.single(torch.tensor([[0.2, 0.2], [0.7, 0.7]]), 2)
    cmd = torch.tensor([[0.25, 0.25], [0.8, 0.8]])
    a1 = ctrl_1(w, cmd)
    am = ctrl_m(w, cmd)
    ar = ctrl_r(w, cmd)
    assert a1.shape == (2, 2) and am.shape == (2, 2) and ar.shape == (2, 2)

    # Checkpoint round-trip via load_heads
    cfg = {'ctrl_kind': 'flow', 'ctrl_hidden': 64, 'ctrl_depth': 2,
           'ctrl_flow_steps': 4, 'ctrl_flow_temp': 1.0, 'qmet': 'iqe'}
    hs = build_heads(D, A, ['controller', 'hilbert'], cfg)
    assert isinstance(hs['controller'], FlowActionHead)
    p = tmp_path / 'heads_flow.pt'
    torch.save({
        'names': list(hs), 'cfg': cfg, 'latent_dim': D, 'block_dim': A,
        'state': {k: m.state_dict() for k, m in hs.items()}, 'eps': 1.0, 'frameskip': 5,
    }, p)
    loaded, _ = load_heads(p)
    assert isinstance(loaded['controller'], FlowActionHead)


def test_flow_option_model_and_compositional_chain_supervision(tmp_path):
    gen = seed_all(0)
    world, pi = ToyWorld(teleport=True), greedy()
    buf = make_buffer(world, n_episodes=20, T=30, seed=0)
    prop = CommandProposal(buf, T_max=8)
    hops = generate_hops(world, pi, buf, prop, n=256, T_max=8, eps=0.05, gen=gen)
    ch, steps = generate_chained_hops(world, pi, buf, prop, n=128, T_max=8, eps=0.05,
                                      chain_len=2, gen=gen, return_steps=True)
    assert hops.start_row is not None and len(steps) == 2

    om = FlowOptionModel(2, hidden=64, depth=2, n_modes=2, scale=buf.latent_std(), n_steps=4)
    opt = torch.optim.AdamW(om.parameters(), lr=3e-3)
    keep = label_mask(hops, None)
    idx = torch.arange(64)
    cidx = torch.arange(64)
    st = option_step(om, opt, hops, idx, keep, chain_steps=steps, chain_idx=cidx, w_chain=0.5, gen=gen)
    assert 'om_land' in st and 'om_chain' in st

    # Drop-in compatibility with OptionEnsemble and CommandPlanner
    om.eval()
    out = om(hops.z0[:8], hops.command[:8])
    assert out['landing'].shape == (8, 2)
    assert out['landings'].shape == (8, 2, 2)
    assert out['tau'].shape == (8,) and out['p_logit'].shape == (8,)

    ens = OptionEnsemble([om])
    cfg = PlannerConfig(n_hops=2, samples=16, elites=4, iters=1, support=16, bank_sample=64, T_max=8, eps=0.05)
    planner = CommandPlanner(ens, lambda z, g: (z - g).norm(dim=-1), buf.z, cfg)
    plan, _ = planner.plan(hops.z0[:4], hops.command[:4])
    assert plan.shape == (4, 2, 2)

    # Checkpoint round-trip via load_option
    base_hil = HilbertHead(2, hidden=32, emb=8)
    dH = ResidualQuasimetricHead(2, base=base_hil, hidden=32, emb=16, components=4)
    p = tmp_path / 'opt_flow.pt'
    torch.save({
        'option_model': om.state_dict(),
        'dH': dH.state_dict(),
        'cfg': {'latent_dim': 2, 'hidden': 64, 'om_kind': 'flow', 'om_depth': 2,
                'om_flow_steps': 4, 'n_modes': 2, 'T_max': 8, 'eps': 0.05,
                'dH_kind': 'residual', 'dH_loss': 'smdp_td', 'dH_gamma': 0.99, 'ensemble': 1},
    }, p)
    # Note: load_option constructs default hidden/emb for dH; test with default ResidualQuasimetricHead shapes
    dH_def = ResidualQuasimetricHead(2)
    torch.save({
        'option_model': om.state_dict(),
        'dH': dH_def.state_dict(),
        'cfg': {'latent_dim': 2, 'hidden': 64, 'om_kind': 'flow', 'om_depth': 2,
                'om_flow_steps': 4, 'n_modes': 2, 'T_max': 8, 'eps': 0.05,
                'dH_kind': 'residual', 'dH_loss': 'smdp_td', 'dH_gamma': 0.99, 'ensemble': 1},
    }, p)
    lom, ldH, _ = load_option(p)
    assert isinstance(lom, FlowOptionModel)
    assert isinstance(ldH, ResidualQuasimetricHead)


def test_residual_quasimetric_and_smdp_future_goals():
    gen = seed_all(0)
    world, pi = ToyWorld(), greedy()
    buf = make_buffer(world, n_episodes=20, T=30, seed=0)
    prop = CommandProposal(buf, T_max=8)
    hops = generate_hops(world, pi, buf, prop, n=256, T_max=8, eps=0.05, gen=gen)

    base = HilbertHead(2, hidden=32, emb=8).eval()
    dH = ResidualQuasimetricHead(2, base=base, hidden=32, emb=16, components=4)
    a, b, c = torch.rand(16, 2), torch.rand(16, 2), torch.rand(16, 2)
    # Identity and triangle inequality
    assert torch.allclose(dH(a, a), torch.zeros(16), atol=1e-5)
    assert (dH(a, c) <= dH(a, b) + dH(b, c) + 1e-4).all()
    # Initially close to Hilbert base
    assert (dH(a, b) - base(a, b)).abs().max().item() < 0.2

    import copy
    target = copy.deepcopy(dH).requires_grad_(False)
    opt = torch.optim.AdamW(dH.parameters(), lr=1e-3)
    loss, stats = hop_smdp_td_step(dH, target, hops, buf, eps=0.05, gen=gen, p_future=0.35)
    assert torch.isfinite(loss)
    st = dH_smdp_step(dH, target, opt, hops, torch.arange(64), buf, eps=0.05, gen=gen, p_future=0.35)
    assert 'dH_td_loss' in st


def test_cross_episode_subgoal_sampling_and_cube_double_callables():
    gen = seed_all(0)
    world = ToyWorld()
    buf = make_buffer(world, n_episodes=20, T=30, seed=0)
    cost = lambda a, b: (a - b).norm(dim=-1)
    z, g, k, tgt, _ = sample_subgoal(buf, 64, k_max=6, goal_max=20, gen=gen,
                                     cross_frac=0.5, cost_fn=cost, cross_pool=8)
    assert z.shape == (64, 2) and g.shape == (64, 2) and tgt.shape == (64, 2)
    # Cube-double must configure both cube 0 and cube 1 targets
    cube_ids = [c['args']['cube_id']['value'] for c in TASKS['cube-double']['callables']
                if c['method'] == 'set_target_pos']
    assert cube_ids == [0, 1]
