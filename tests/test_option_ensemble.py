import torch

from leom.heads import HilbertHead, OptionEnsemble, OptionModel
from leom.hops import Hops
from leom.planner import CommandPlanner, PlannerConfig
from leom.stage2 import calibrate_option_ensemble, evaluate_option_model
from leom.train_option import load_option


class _StubOption(OptionModel):
    """Deterministic OptionModel with linear biases for predictable ensemble disagreement."""

    def __init__(self, latent_dim: int, shift_c: float = 0.0, logit_val: float = 3.0, ood_shift: float = 0.0):
        super().__init__(latent_dim, hidden=32, n_modes=1)
        self.shift_c = shift_c
        self.logit_val = logit_val
        self.ood_shift = ood_shift

    def forward(self, z, c):
        # OOD region triggered when ||c|| > 2.0
        is_ood = (c.norm(dim=-1, keepdim=True) > 2.0).float()
        landing = c + is_ood * self.ood_shift + self.shift_c * 0.01
        tau = torch.full((len(z),), 2.0, device=z.device)
        p_logit = torch.full((len(z),), self.logit_val, device=z.device)
        if self.ood_shift != 0.0:
            p_logit = torch.where(is_ood.squeeze(-1) > 0.5, torch.full_like(p_logit, 1.5), p_logit)
        mode_logits = torch.zeros((len(z), self.n_modes), device=z.device)
        return {
            'landings': landing[:, None],
            'mode_logits': mode_logits,
            'landing': landing,
            'tau': tau,
            'p_logit': p_logit,
        }


def test_option_ensemble_uncertainty_and_single_compat():
    torch.manual_seed(0)
    m0 = OptionModel(4, hidden=32, n_modes=2).eval()
    z = torch.randn(6, 4)
    c = torch.randn(6, 4)
    ens1 = OptionEnsemble([m0])
    o0 = m0(z, c)
    o1 = ens1(z, c)
    assert torch.allclose(o0['landing'], o1['landing'])
    assert torch.allclose(o0['tau'], o1['tau'])
    assert torch.allclose(o0['p_logit'], o1['p_logit'])
    assert (o1['unc'] == 0).all() and (o1['unc_p'] == 0).all()

    s0 = _StubOption(4, logit_val=3.5, ood_shift=0.0)
    s1 = _StubOption(4, logit_val=3.5, ood_shift=3.0)
    s2 = _StubOption(4, logit_val=3.5, ood_shift=-3.0)
    ens = OptionEnsemble([s0, s1, s2])
    z_in = torch.zeros(4, 4)
    c_in = torch.full((4, 4), 0.2)   # ||c|| < 2 -> agreement
    c_ood = torch.full((4, 4), 2.0)  # ||c|| = 4 > 2 -> OOD disagreement
    out_in = ens(z_in, c_in)
    out_ood = ens(z_in, c_ood)
    assert (out_in['unc'] < 1e-5).all()
    assert (out_in['unc_p'] < 1e-5).all()
    assert (out_ood['unc'] > 2.0).all()
    assert (out_ood['unc_p'] > 0.03).all()
    # mode_logits across 3 uniform 1-mode stubs sum evenly under softmax
    probs = out_ood['mode_logits'].softmax(-1)
    assert torch.allclose(probs, torch.full_like(probs, 1.0 / 3.0), atol=1e-5)


def test_option_ensemble_calibration_and_stage2_auroc():
    torch.manual_seed(0)
    s0 = _StubOption(4, logit_val=3.5, ood_shift=0.0)
    s1 = _StubOption(4, logit_val=3.5, ood_shift=3.0)
    s2 = _StubOption(4, logit_val=3.5, ood_shift=-3.0)
    ens = OptionEnsemble([s0, s1, s2])

    N = 400
    z = torch.zeros(N, 4)
    c_safe = torch.full((N // 2, 4), 0.2)
    c_risk = torch.full((N // 2, 4), 2.0)
    c = torch.cat([c_safe, c_risk], 0)
    ok = torch.cat([torch.ones(N // 2, dtype=torch.bool), torch.zeros(N // 2, dtype=torch.bool)])
    hops = Hops(z, c, c, torch.full((N,), 2.0), ok, torch.zeros(N), torch.zeros(N, dtype=torch.long))

    pre = evaluate_option_model(ens, hops)
    assert pre['unc_fail'] > pre['unc_ok'] + 1.0
    assert pre['unc_auroc'] > 0.95
    assert pre['ece'] > 0.3  # overconfident on OOD failures before calibration

    cal = calibrate_option_ensemble(ens, hops)
    post = evaluate_option_model(ens, hops)
    assert cal['cal_alpha'] > 0.1
    assert post['ece'] < pre['ece'] * 0.25
    assert post['p_fail'] < 0.2
    assert post['fail_auroc'] > 0.95


def test_planner_risk_w_unc_and_p_lcb_and_direct_gate():
    class _SelectiveEns(OptionModel):
        def __init__(self):
            super().__init__(2, hidden=16, n_modes=1)

        def forward(self, z, c):
            # c[:, 0] > 0 is risky high-disagreement command (lands slightly closer at x=1.0 vs safe x=0.5)
            risky = c[:, 0] > 0.0
            landing = torch.where(risky[:, None], torch.tensor([[1.0, 0.0]]), torch.tensor([[0.5, 0.0]]))
            return {
                'landings': landing[:, None],
                'mode_logits': torch.zeros(len(z), 1),
                'landing': landing,
                'tau': torch.full((len(z),), 2.0),
                'p_logit': torch.full((len(z),), 1.6),  # sigmoid ~ 0.832
                'unc': torch.where(risky, 3.0, 0.0),
                'unc_p': torch.where(risky, 0.25, 0.0),
                'unc_tau': torch.zeros(len(z)),
            }

    class _ConstantProposer:
        k_max = 1

        def __init__(self, cands):
            self.cands = cands  # (M, D)

        def __call__(self, z, g, k):
            idx = torch.arange(len(z)) % len(self.cands)
            return self.cands[idx]

    z = torch.zeros(1, 2)
    g = torch.tensor([[5.0, 0.0]])  # c=[1.0, 0] lands at x=1.0 (dist 4.0) vs safe x=0.5 (dist 4.5)
    om = _SelectiveEns()
    cost = lambda a, b: (a - b).norm(dim=-1)
    cands = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])  # index 0 = safe, index 1 = risky-slightly-closer

    cfg_base = PlannerConfig(
        n_hops=1, search='learned', p_direct=0.0, w_dist=1.0, w_tau=0.0, w_fail=1.0, w_unc=0.0, p_lcb=0.0,
    )
    pl_base = CommandPlanner(om, cost, None, cfg_base, proposer=_ConstantProposer(cands))
    cmd_base, _ = pl_base.plan(z, g)
    assert float(cmd_base[0, 0, 0]) > 0.0  # without uncertainty penalty, picks risky slightly-closer cmd

    for search, kw in [
        ('learned', {}),
        ('beam', {'beam_width': 2, 'beam_branch': 2}),
        ('beam', {'beam_width': 2, 'beam_branch': 2, 'verify_roots': 2, 'verify_rollouts': 2}),
    ]:
        cfg_risk = PlannerConfig(
            n_hops=1, search=search, p_direct=0.0, w_dist=1.0, w_tau=0.0, w_fail=1.0,
            w_unc=0.5, p_lcb=1.0, **kw,
        )
        pl_risk = CommandPlanner(om, cost, None, cfg_risk, proposer=_ConstantProposer(cands))
        cmd_risk, _ = pl_risk.plan(z, g)
        assert float(cmd_risk[0, 0, 0]) < 0.0  # with w_unc/p_lcb, avoids high-disagreement cmd

    # Also test p_lcb suppresses direct-goal gate on risky direct shot (g[0] > 0 -> risky)
    cfg_dir = PlannerConfig(
        n_hops=1, search='learned', p_direct=0.8, p_lcb=1.0, w_unc=0.5, w_dist=1.0, w_tau=0.0, w_fail=1.0,
    )
    pl_dir = CommandPlanner(om, cost, None, cfg_dir, proposer=_ConstantProposer(cands))
    pl_dir.plan(z, g)
    assert not bool(pl_dir.last_direct[0])  # raw p=0.832 >= 0.8, but p - 1.0*0.25 = 0.582 < 0.8


def test_local_support_reach_filter_prefers_dynamically_reachable_waypoint():
    torch.manual_seed(0)
    om = _StubOption(2)
    z = torch.zeros(1, 2)
    g = torch.tensor([[10.0, 0.0]])
    # bad is L2-closer to z (0.2) than good (0.5), but its learned cost is huge
    bad = torch.tensor([[0.2, 0.0]])
    good = torch.tensor([[0.5, 0.0]])
    extras = torch.stack([torch.full((2,), 5.0 + i) for i in range(10)])
    bank = torch.cat([bad, good, extras], 0)

    def twisted_cost(a, b):
        # Any endpoint equal to `bad` incurs huge transition penalty
        is_bad = ((a - bad).abs().sum(-1) < 1e-4) | ((b - bad).abs().sum(-1) < 1e-4)
        base = (a - b).norm(dim=-1)
        return torch.where(is_bad, base + 50.0, base)

    cfg = PlannerConfig(local_bank_k=6, bank_filter='reach', support=1, bank_sample=len(bank))
    pl = CommandPlanner(om, twisted_cost, bank, cfg, support_cost=twisted_cost)
    picked = pl._local_support(z, g, bank, n_pick=1)
    assert torch.allclose(picked[0, 0], good[0])


def test_load_option_single_ensemble_and_comma_paths(tmp_path):
    m0 = OptionModel(4, hidden=32, n_modes=1)
    m1 = OptionModel(4, hidden=32, n_modes=1)
    dH = HilbertHead(4)  # any dummy matching QuasimetricHead API isn't needed for save, use state_dict of QuasimetricHead
    from leom.heads import QuasimetricHead
    dH = QuasimetricHead(4)
    cfg = {'latent_dim': 4, 'hidden': 32, 'n_modes': 1, 'T_max': 8, 'eps': 1.0}

    p0, p1, pe = tmp_path / 'm0.pt', tmp_path / 'm1.pt', tmp_path / 'ens.pt'
    torch.save({'option_model': m0.state_dict(), 'dH': dH.state_dict(), 'cfg': cfg}, p0)
    torch.save({'option_model': m1.state_dict(), 'dH': dH.state_dict(), 'cfg': cfg}, p1)
    torch.save({
        'option_model': m0.state_dict(),
        'option_ensemble': [m0.state_dict(), m1.state_dict()],
        'cal': {'logit_scale': 0.7, 'logit_bias': -0.2, 'unc_alpha': 0.9},
        'dH': dH.state_dict(),
        'cfg': cfg,
    }, pe)

    om_s, _, _ = load_option(str(p0))
    assert isinstance(om_s, OptionModel) and not isinstance(om_s, OptionEnsemble)

    om_comma, _, _ = load_option(f'{p0},{p1}')
    assert isinstance(om_comma, OptionEnsemble) and len(om_comma.models) == 2

    om_e, _, _ = load_option(str(pe))
    assert isinstance(om_e, OptionEnsemble) and len(om_e.models) == 2
    assert abs(float(om_e.logit_scale) - 0.7) < 1e-5
    assert abs(float(om_e.logit_bias) + 0.2) < 1e-5
    assert abs(float(om_e.unc_alpha) - 0.9) < 1e-5


def test_hier_agent_real_calibration_reports_auroc_and_unc():
    from leom.planner import HierAgent

    s0 = _StubOption(4, logit_val=3.5, ood_shift=0.0)
    s1 = _StubOption(4, logit_val=3.5, ood_shift=3.0)
    ens = OptionEnsemble([s0, s1])
    agent = object.__new__(HierAgent)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    agent.om = ens.to(dev)
    N = 20
    z0 = torch.zeros(N, 4, device=dev)
    c = torch.cat([torch.full((10, 4), 0.2, device=dev), torch.full((10, 4), 2.0, device=dev)], 0)
    ok = torch.cat([torch.ones(10, dtype=torch.bool, device=dev), torch.zeros(10, dtype=torch.bool, device=dev)])
    agent.hops = [Hops(z0, c, c, torch.full((N,), 2.0, device=dev), ok, torch.zeros(N, device=dev),
                       torch.zeros(N, dtype=torch.long, device=dev))]
    p = torch.cat([torch.full((10,), 0.95, device=dev), torch.full((10,), 0.70, device=dev)])
    agent.hop_preds = [torch.stack([p, torch.full((N,), 2.0, device=dev)], -1)]
    cal = HierAgent.real_calibration(agent)
    assert cal['real_fail_auroc'] > 0.95
    assert cal['real_unc_fail'] > cal['real_unc_ok']
    assert cal['real_unc_auroc'] > 0.95


def test_option_ensemble_chunked_forward_matches_unchunked():
    torch.manual_seed(0)
    ens = OptionEnsemble([OptionModel(4, hidden=32, n_modes=2) for _ in range(3)]).eval()
    ens.logit_scale.fill_(0.6)
    ens.logit_bias.fill_(-0.3)
    ens.unc_alpha.fill_(0.4)
    z = torch.randn(25, 4)
    c = torch.randn(25, 4)
    with torch.no_grad():
        full = ens(z, c, chunk=100)
        chunked = ens(z, c, chunk=7)
    for k in full:
        assert torch.allclose(full[k], chunked[k], atol=1e-6), f'mismatch on {k}'
