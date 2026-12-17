"""Unit tests covering the 5 December research opportunities:
1. Clean Claim A (`commanded` without sample-0 shortcut or hidden `om` rollouts) + `diag_arbitrage.py`.
2. Model-based SMDP Option-Bellman `d_H` (`hop_model_bellman_step`) + `ResidualQuasimetricHead`.
3. Active epistemic-uncertainty compute routing (`HierAgent.route_pi`, `route_unc`, `route_p`, `route_random`).
4. `FlowOptionModel` multi-sample dispersion + `cvar_alpha` planning, `imagine_chain` `u_max` mask fix,
   and planner-distilled expert iteration in `subgoal_adapt_step`.
5. `ResidualOptionWrapper` + `finetune_on_real_hops` online real-to-imagination grounding.
"""

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from leom.distance import (
    HilbertTrainer,
    hop_model_bellman_step,
    make_cost,
)
from leom.heads import (
    FlowMatchingSubgoalHead,
    FlowOptionModel,
    HilbertHead,
    OptionModel,
    QuasimetricHead,
    ResidualOptionWrapper,
    ResidualQuasimetricHead,
)
from leom.hops import CommandProposal, Hops, generate_hops, imagine_chain
from leom.lowlevel import LowLevel, Window
from leom.planner import CommandPlanner, HierAgent, PlannerConfig
from leom.stage2 import dH_model_bellman_step, finetune_on_real_hops, label_mask, option_step, subgoal_adapt_step
from leom.toy import ToyWorld, greedy, make_buffer


class _TinyLL(LowLevel):
    latent_dim = 4
    action_dim = 2
    frameskip = 1
    history_size = 1

    def next(self, window, action):
        self.calls += len(action)
        return window.last + 0.1 * torch.cat([action, torch.zeros_like(action)], dim=-1)


class _RecordingOM(nn.Module):
    """Records `(z, c)` pairs passed during planning and returns shifted landings."""

    def __init__(self, shift=0.5, unc=0.0, p_logit=4.0):
        super().__init__()
        self.shift = shift
        self.unc_val = unc
        self.p_logit_val = p_logit
        self.calls = []

    def forward(self, z, c):
        self.calls.append((z.detach().clone(), c.detach().clone()))
        B = len(z)
        return {
            'landing': c + self.shift,
            'tau': torch.full((B,), 2.0, device=z.device),
            'p_logit': torch.full((B,), self.p_logit_val, device=z.device),
            'unc': torch.full((B,), self.unc_val, device=z.device),
            'unc_p': torch.zeros(B, device=z.device),
        }


class _ConstProposer(nn.Module):
    k_max = 4

    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, z, g, k=None):
        return self.c[None].expand(len(z), -1).to(z)

    def sample(self, z, g, k=None, **kw):
        return self.forward(z, g, k)


def test_commanded_no_sample0_shortcut_and_no_om_rollout():
    D = 4
    z = torch.zeros(1, D)
    g = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    c_mid = torch.tensor([5.0, 0.0, 0.0, 0.0])

    # Check that `score='commanded'` & `'commanded_wfail'` roll forward with ck (not om['landing'])
    # and never inject g at candidate index 0.
    for score in ('commanded', 'commanded_wfail'):
        om = _RecordingOM(shift=3.0)
        cfg = PlannerConfig(n_hops=2, samples=4, score=score, search='learned', p_direct=0.0, T_max=8, eps=0.5)
        planner = CommandPlanner(om, make_cost('l2'), None, cfg, proposer=_ConstProposer(c_mid))
        cmds, _ = planner.plan(z, g)
        # No commanded waypoint should equal the goal `g` via candidate-0 injection
        assert not torch.allclose(cmds[0, 0], g[0])
        assert not torch.allclose(cmds[0, 1], g[0])
        # Second-hop rollout starts at `ck = c_mid` (5.0), NOT `c_mid + shift` (8.0)
        hop2_z = om.calls[1][0]
        assert torch.allclose(hop2_z[0], c_mid), f'{score}: hop 2 rolled from {hop2_z[0]} instead of {c_mid}'

    # Check `landing` DOES still inject candidate-0 = g (when p_direct=0, it's just one candidate)
    # and DOES step `zk = om['landing']` (8.0).
    om_land = _RecordingOM(shift=3.0)
    cfg_land = PlannerConfig(n_hops=2, samples=4, score='landing', search='learned', p_direct=0.0, T_max=8, eps=0.5)
    planner_land = CommandPlanner(om_land, make_cost('l2'), None, cfg_land, proposer=_ConstProposer(c_mid))
    planner_land.plan(z, g)
    assert torch.allclose(om_land.calls[0][1][0], g[0])  # sample 0 injected as g
    assert torch.allclose(om_land.calls[1][0][1], c_mid + 3.0)  # hop 2 starts at om['landing']


def test_diag_arbitrage_helpers():
    from scripts.diag_arbitrage import analyze_hops_dict, analyze_trace_dict

    d = {
        'z0': torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
        'command': torch.tensor([[4.0, 0.0], [6.0, 0.0]]),
        'landing': torch.tensor([[3.1, 0.0], [1.0, 0.0]]),  # hop 0 stops 0.9 away (boundary), hop 1 fails
        'tau': torch.tensor([2.0, 8.0]),
        'success': torch.tensor([True, False]),
        'goal': torch.tensor([[5.0, 0.0], [10.0, 0.0]]),
    }
    rep = analyze_hops_dict(d, eps=1.0)
    assert abs(rep['hop_success_rate'] - 0.5) < 1e-6
    assert abs(rep['boundary_frac_arrived'] - 1.0) < 1e-6
    assert abs(rep['rel_eps_arrived']['mean'] - 0.9) < 1e-5
    # On arrived hop: ||land - g|| = 1.9 vs ||cmd - g|| = 1.0 -> phantom = +0.9
    assert abs(rep['phantom_cost_arrived']['mean'] - 0.9) < 1e-5

    tr = {
        'closed': np.array([[False], [True]]),
        'arrived': np.array([[False], [True]]),
        'done': np.array([[False], [False]]),
        'd_cmd_goal': np.array([[1.0], [9.9]]),
        'd_goal': np.array([[5.0], [1.9]]),
        'd_cmd': np.array([[1.2], [9.9]]),
    }
    trep = analyze_trace_dict(tr, eps=1.0)
    assert trep['n_hops'] == 1
    assert abs(trep['phantom_euclid_arrived']['mean'] - 0.9) < 1e-6


def test_model_bellman_dH_bounded_and_asymmetric():
    torch.manual_seed(0)
    world = ToyWorld(speed=0.08)
    buf = make_buffer(world, n_episodes=40, T=30, seed=0)
    hil = HilbertHead(2, hidden=32, emb=16)
    ht = HilbertTrainer(hil)
    ht_opt = torch.optim.Adam(hil.parameters(), lr=1e-3)
    for _ in range(15):
        ht_opt.zero_grad()
        ht.loss(buf, 128).backward()
        ht_opt.step()
        ht.update_target()

    pi = greedy(0.08)
    hops = generate_hops(world, pi, buf, CommandProposal(buf, T_max=8), n=400, T_max=8, eps=0.06)
    om = OptionModel(2, hidden=64)
    om_opt = torch.optim.AdamW(om.parameters(), lr=3e-3)
    keep_all = torch.ones(len(hops), dtype=torch.bool)
    for _ in range(40):
        idx = torch.randint(0, len(hops), (128,))
        option_step(om, om_opt, hops, idx, keep_all)
    om.eval()

    dH = ResidualQuasimetricHead(2, base=hil, hidden=32, emb=16, components=4)
    target = ResidualQuasimetricHead(2, base=hil, hidden=32, emb=16, components=4)
    target.load_state_dict(dH.state_dict())
    opt = torch.optim.AdamW(dH.parameters(), lr=1e-3)

    metrics = []
    for _ in range(30):
        idx = torch.randint(0, len(hops), (64,))
        m = dH_model_bellman_step(
            dH, target, om, opt, hops, idx, buf, eps=0.06,
            gamma=0.99, n_cands=8, fail_penalty=1.0, res_l2=1e-2,
        )
        metrics.append(m)

    last = metrics[-1]
    assert np.isfinite(last['dH_td_loss'])
    assert 0.0 <= last['dH_d_mean'] <= 105.0
    assert abs(last['dH_res_mean']) < 5.0

    # Also check direct `hop_model_bellman_step` works on standalone `QuasimetricHead`.
    q_dH = QuasimetricHead(2, hidden=32, emb=16, components=4)
    q_targ = QuasimetricHead(2, hidden=32, emb=16, components=4)
    q_targ.load_state_dict(q_dH.state_dict())
    q_opt = torch.optim.AdamW(q_dH.parameters(), lr=1e-3)
    loss, qm = hop_model_bellman_step(q_dH, q_targ, om, hops, buf, eps=0.06, gamma=0.99, n_cands=6)
    loss.backward()
    q_opt.step()
    assert torch.isfinite(loss) and qm['d_mean'] >= 0.0


def test_hier_agent_epistemic_routing():
    torch.manual_seed(0)
    ll = _TinyLL()
    D = 4
    w = Window.single(torch.zeros(2, D), ll.action_dim)
    g = torch.tensor([[5.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]])

    class _RecordingPi:
        def __init__(self, val):
            self.val = val
            self.calls = 0

        def __call__(self, window, cmd):
            self.calls += len(cmd)
            return torch.full((len(cmd), ll.action_dim), self.val)

    # Case 1: route_unc > 0 escalates mode == 0 hops to route_pi, leaves fallback mode == 1 untouched
    om = _RecordingOM(shift=0.0, unc=0.45, p_logit=5.0)
    pi = _RecordingPi(1.0)
    fb = _RecordingPi(-1.0)
    rpi = _RecordingPi(2.0)
    cfg = PlannerConfig(n_hops=1, samples=32, elites=8, search='unconstrained', p_direct=0.0,
                        route_unc=0.3, T_max=4, eps=0.2)
    bank = torch.randn(32, D)
    planner = CommandPlanner(om, make_cost('l2'), bank, cfg)
    ag = HierAgent(ll, pi, om, planner, fallback=fb, route_pi=rpi)
    ag.reset(2, torch.device('cpu'))
    act = ag.act(w, g)
    assert ag.counts['routed'] == 2
    assert (ag.mode == 2).all()
    assert torch.allclose(act, torch.full_like(act, 2.0))
    assert pi.calls == 0 and fb.calls == 0 and rpi.calls == 2

    # Case 2: route_p escalates low-p certified hops, while fallback still handles mode == 1
    om_mid = _RecordingOM(shift=0.0, unc=0.0, p_logit=0.405)  # sigmoid(0.405) ~ 0.60
    pi2 = _RecordingPi(1.0)
    fb2 = _RecordingPi(-1.0)
    rpi2 = _RecordingPi(3.0)
    cfg2 = PlannerConfig(n_hops=1, samples=32, elites=8, search='unconstrained', p_direct=0.0,
                         p_hi=0.5, p_lo=0.4, route_p=0.75, T_max=4, eps=0.2)
    planner2 = CommandPlanner(om_mid, make_cost('l2'), bank, cfg2)
    ag2 = HierAgent(ll, pi2, om_mid, planner2, fallback=fb2, route_pi=rpi2)
    ag2.reset(2, torch.device('cpu'))
    act2 = ag2.act(w, g)
    assert ag2.counts['routed'] == 2
    assert torch.allclose(act2, torch.full_like(act2, 3.0))

    # Case 3: low p -> mode == 1 fallback overrides route_random=1.0
    om_low = _RecordingOM(shift=0.0, unc=1.0, p_logit=-5.0)  # p ~ 0.007 < p_lo
    pi3 = _RecordingPi(1.0)
    fb3 = _RecordingPi(-1.0)
    rpi3 = _RecordingPi(3.0)
    cfg3 = PlannerConfig(n_hops=1, samples=32, elites=8, search='unconstrained', p_direct=0.0,
                         p_hi=0.8, p_lo=0.4, route_random=1.0, T_max=4, eps=0.2)
    planner3 = CommandPlanner(om_low, make_cost('l2'), bank, cfg3)
    ag3 = HierAgent(ll, pi3, om_low, planner3, fallback=fb3, route_pi=rpi3)
    ag3.reset(2, torch.device('cpu'))
    act3 = ag3.act(w, g)
    assert ag3.counts['routed'] == 0
    assert (ag3.mode == 1).all()
    assert torch.allclose(act3, torch.full_like(act3, -1.0))


def test_flow_option_cvar_and_chain_mask_and_expert_iter():
    torch.manual_seed(0)
    # 1. FlowOptionModel multi-sample dispersion
    fom = FlowOptionModel(4, hidden=32, n_steps=3, temp=1.0)
    z = torch.zeros(5, 4)
    c = torch.ones(5, 4)
    out = fom(z, c, n_samples=4)
    assert out['landings'].shape == (5, 4, 4)
    assert out['landing'].shape == (5, 4)
    assert (out['unc'] > 0).all()

    # 2. CVaR upper-tail risk preference over equal-mean bimodal vs deterministic landing
    c_safe = torch.tensor([1.0, 0.0, 0.0, 0.0])
    c_risky = torch.tensor([2.0, 0.0, 0.0, 0.0])

    class _BimodalOM(nn.Module):
        def forward(self, z_in, c_in, n_samples=4):
            B = len(z_in)
            is_risky = (c_in[:, 0] > 1.5)
            lands = torch.zeros(B, n_samples, 4, device=z_in.device)
            # Safe command lands at [8.0, 0, 0, 0] (dist to g=10 is 2.0)
            lands[~is_risky, :, 0] = 8.0
            # Risky command lands half at [10.0, 0, 0, 0] (dist 0.0) and half at [6.0, 0, 0, 0] (dist 4.0)
            # Equal mean distance (2.0), higher CVaR_0.5 (4.0 > 2.0)
            lands[is_risky, : n_samples // 2, 0] = 10.0
            lands[is_risky, n_samples // 2 :, 0] = 6.0
            return {
                'landing': lands[:, 0],
                'landings': lands,
                'tau': torch.full((B,), 2.0),
                'p_logit': torch.full((B,), 4.0),
                'unc': is_risky.float(),
            }

    class _TwoCandProposer(nn.Module):
        k_max = 4

        def forward(self, z_in, g_in, k=None):
            base = torch.stack([c_risky, c_safe], dim=0).to(z_in)
            reps = (len(z_in) + 1) // 2
            return base.repeat(reps, 1)[:len(z_in)]

        def sample(self, z_in, g_in, k=None, **kw):
            return self.forward(z_in, g_in, k)

    g = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    cfg_cvar = PlannerConfig(n_hops=1, samples=4, search='learned', p_direct=0.0,
                             om_samples=4, cvar_alpha=0.5, w_tau=0.0, w_fail=0.0, T_max=8, eps=0.5)
    planner_cvar = CommandPlanner(_BimodalOM(), make_cost('l2'), None, cfg_cvar, proposer=_TwoCandProposer())
    cmds_cvar, _ = planner_cvar.plan(torch.zeros(1, 4), g)
    assert torch.allclose(cmds_cvar[0, 0], c_safe)

    # 3. `imagine_chain` records uncertainty and `option_step` respects `u_max` mask
    ll = _TinyLL()
    win = Window.single(torch.randn(6, 4), ll.action_dim)
    cmds = torch.randn(2, 6, 4)  # (K=2, B=6, D=4)

    def _unc_fn(z_b, a_b):
        # Rows 0..2 have huge uncertainty, rows 3..5 have zero uncertainty
        u = torch.zeros(len(z_b))
        u[:3] = 5.0
        return u

    chained, singles = imagine_chain(ll, lambda w_, c_: torch.ones(len(c_), 2), win, cmds,
                                     T_max=2, eps=0.01, uncertainty=_unc_fn)
    assert (singles[0].unc[:3] > 0).all()
    assert (singles[0].unc[3:] == 0).all()
    assert (chained.unc[:3] > 0).all()
    assert (chained.unc[3:] == 0).all()

    om_chain = OptionModel(4, hidden=32)
    opt_chain = torch.optim.AdamW(om_chain.parameters(), lr=1e-3)
    cidx = torch.arange(len(chained))
    m_chain = option_step(om_chain, opt_chain, chained, cidx, label_mask(chained, 1.0),
                          chain_steps=singles, chain_idx=cidx, w_chain=1.0, u_max=1.0)
    assert m_chain['om_chain'] > 0.0
    # When all chain steps violate u_max, `om_chain` collapses cleanly to 0.0
    singles[0].unc[:] = 5.0
    m_masked = option_step(om_chain, opt_chain, chained, cidx, label_mask(chained, 1.0),
                           chain_steps=singles, chain_idx=cidx, w_chain=1.0, u_max=1.0)
    assert m_masked['om_chain'] == 0.0

    # 4. Expert iteration in `subgoal_adapt_step`
    buf = make_buffer(ToyWorld(), n_episodes=10, T=15, seed=1)
    # Deterministic reaching option model guarantees planner produces valid progressing expert targets
    om2 = _RecordingOM(shift=0.0, p_logit=4.0)
    prop2 = FlowMatchingSubgoalHead(2, k_max=6, hidden=32, depth=2, n_steps=2, scale=buf.latent_std())
    prop2_opt = torch.optim.AdamW(prop2.parameters(), lr=1e-3)
    cfg_exp = PlannerConfig(n_hops=2, samples=16, elites=4, search='learned', p_direct=0.8, T_max=6, eps=0.1)
    exp_planner = CommandPlanner(om2, make_cost('l2'), None, cfg_exp, proposer=prop2)
    hops2 = Hops(
        z0=buf.z[:32], command=buf.z[1:33], landing=buf.z[1:33],
        tau=torch.ones(32), success=torch.ones(32, dtype=torch.bool), unc=torch.zeros(32),
    )
    sg_metrics = subgoal_adapt_step(
        prop2, prop2_opt, om2, make_cost('l2'), hops2, torch.ones(32, dtype=torch.bool),
        buf, batch=16, expert_frac=0.5, planner=exp_planner, awr_w_tau=0.0,
    )
    assert sg_metrics['sg_exp_keep'] > 0
    assert np.isfinite(sg_metrics['sg_loss'])


def test_residual_option_wrapper_and_online_finetune():
    torch.manual_seed(0)
    base = OptionModel(4, hidden=32)
    z = torch.randn(16, 4)
    c = torch.randn(16, 4)
    with torch.no_grad():
        base_out = base(z, c)

    wrapper = ResidualOptionWrapper(base, hidden=32)
    with torch.no_grad():
        wrap_out = wrapper(z, c)

    # Zero-initialized residual equals base output identically
    assert torch.allclose(wrap_out['landing'], base_out['landing'], atol=1e-6)
    assert torch.allclose(wrap_out['tau'], base_out['tau'], atol=1e-6)
    assert torch.allclose(wrap_out['p_logit'], base_out['p_logit'], atol=1e-6)

    # Base weights stay frozen while residual weights adapt toward shifted real hops
    base_before = [p.detach().clone() for p in base.parameters()]
    shifted_target = base_out['landing'] + 2.0
    real_hops = Hops(
        z0=z, command=c, landing=shifted_target,
        tau=torch.full((16,), 4.0), success=torch.ones(16, dtype=torch.bool),
        unc=torch.zeros(16),
    )
    opt = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad], lr=5e-3)
    err_before = (wrapper(z, c)['landing'] - shifted_target).pow(2).mean().item()
    finetune_on_real_hops(wrapper, opt, real_hops, steps=30, batch=16, reg_l2=1e-3)
    with torch.no_grad():
        err_after = (wrapper(z, c)['landing'] - shifted_target).pow(2).mean().item()

    for pb, pa in zip(base_before, base.parameters()):
        assert not pa.requires_grad
        assert torch.equal(pb, pa)
    assert err_after < err_before * 0.5
