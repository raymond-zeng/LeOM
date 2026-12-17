"""Phase 2 (critical path): the option model of the controller, in imagination.

    uv run python -m leom.train_option --task pusht --latents latents/pusht.pt \
        --heads runs/pusht/heads.pt --out runs/pusht/option

Stage 1 (LeWM + pi from train_heads) is frozen. Each round generates a pool
of imagined hops (dataset start windows, proposal commands, plus the (state,
command) pairs the planner searched while running inside the model), then
trains O(z, c) -> (landing, tau, p) and d_H on it. Calibration on held-out
imagined hops is reported at every eval (and is the step-0 row after a
controller swap, before any re-learning).

Controller swap (Phase 3's signature test): train with one controller, then
    --init runs/pusht/option.pt --controller weak --weak-cap 0.5
re-learns only the option model and d_H in imagination, with no new data.

After each round it writes <out>.pt (latest), a kept <out>.round<N>.pt, the
planner's pairs, and <out>.state.pt (latest optimizer state, RNG): rerunning
the same command resumes after the last finished round.
"""

import argparse
import copy
from pathlib import Path

import torch

from leom.data import add_split_args, resolve_split, check_resume, split_identity
from leom.common import CSVLog, fmt, pick_device, results_dir, run_tag, save_atomic, seed_all
from leom.controller import Weakened, make_controller
from leom.data import LatentBuffer
from leom.distance import make_cost
from leom.heads import FlowOptionModel, OptionEnsemble, OptionModel, QuasimetricHead, ResidualQuasimetricHead
from leom.hops import SOURCES, CommandProposal, PairPool, generate_hops, generate_chained_hops
from leom.losses import LossRegistry, QRLDual
from leom.lowlevel import load_lewm
from leom.metrics import anchor_candidates, per_anchor_spearman, reliability
from leom.planner import CommandPlanner, HierAgent, PlannerConfig, imagined_episodes
from leom.stage2 import (ImaginedTrajPool, calibrate_option_ensemble, dH_model_bellman_step,
                         dH_smdp_step, dH_step, evaluate_option_model, label_mask, option_step,
                         subgoal_adapt_step)
from leom.tasks import TASKS
from leom.train_heads import load_heads
from leom.train_subgoal import load_subgoal, subgoal_checkpoint


def build_controller(args, ll, heads, buf):
    ctrl_kw = ({'samples': args.cem_samples, 'iters': args.cem_iters, 'horizon': args.cem_horizon}
               if 'cem' in args.controller
               else {'n_samples': getattr(args, 'pi_samples', 1),
                     'select_radius': getattr(args, 'pi_select_radius', 0.0)})
    ctrl = make_controller(
        'head' if args.controller == 'weak' else args.controller, ll, heads.get('controller'),
        **ctrl_kw,
    )
    if args.controller == 'weak':
        dims = [int(d) for d in args.weak_disable.split(',') if d]
        ctrl = Weakened(ctrl, buf.frameskip, buf.action.size(1), args.weak_cap, dims,
                        buf.action_mean, buf.action_std,
                        aniso_dim=args.weak_aniso_dim, aniso_scale=args.weak_aniso_scale,
                        aniso_sign=args.weak_aniso_sign)
    return ctrl


@torch.no_grad()
def ladder_eval(heads, val, buf_ngc, gen, n_anchor=128, n_cand=32):
    """Per-anchor Spearman of every rung against data-time offsets, plus the
    asymmetry of the directed rungs (|d(a,b) - d(b,a)| / mean d)."""
    r, cand, offs = anchor_candidates(val, n_anchor, n_cand, gen=gen)
    za = val.z[r].repeat_interleave(n_cand, 0)
    zc = val.z[cand].flatten(0, 1)
    out = {}
    for name in ('l2', 'hilbert', 'qrl', 'dH', 'ngc'):
        if name in ('hilbert', 'qrl', 'dH') and name not in heads:
            continue
        if name == 'ngc' and buf_ngc is None:
            continue
        cost = buf_ngc if name == 'ngc' else make_cost(name, heads)
        d = cost(za, zc).view(n_anchor, n_cand)
        out[f'spearman_{name}'] = per_anchor_spearman(d, offs.float())
        if name in ('qrl', 'dH'):
            back = cost(zc, za).view(n_anchor, n_cand)
            out[f'asym_{name}'] = ((d - back).abs().mean() / d.mean().clamp(min=1e-8)).item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--latents', required=True)
    ap.add_argument('--heads', required=True, help='train_heads checkpoint (pi, d_psi, ensemble)')
    ap.add_argument('--lewm')
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', help='option checkpoint to start from (controller swap)')
    ap.add_argument('--frac', type=float, default=None)
    # controller
    ap.add_argument('--controller', default='head', choices=('head', 'cem', 'head+cem', 'weak'))
    ap.add_argument('--weak-cap', type=float, default=None, help='max per-step action norm (normalised)')
    ap.add_argument('--weak-disable', default='', help='env action dims to pin at raw 0, e.g. "1"')
    ap.add_argument('--weak-aniso-dim', type=int, default=None, help='anisotropic controller swap: action dim to throttle')
    ap.add_argument('--weak-aniso-scale', type=float, default=1.0, help='anisotropic throttle factor (< 1.0)')
    ap.add_argument('--weak-aniso-sign', type=int, default=-1, help='direction to throttle (-1 for negative actions, +1 for positive)')
    ap.add_argument('--cem-samples', type=int, default=64)
    ap.add_argument('--cem-iters', type=int, default=2)
    ap.add_argument('--cem-horizon', type=int, default=3)
    ap.add_argument('--pi-samples', type=int, default=1,
                    help='FlowActionHead best-of-M 1-step world-model selection during hop generation')
    ap.add_argument('--pi-select-radius', type=float, default=0.0,
                    help='apply --pi-samples only within this latent radius of command (0: always)')
    # hops
    ap.add_argument('--T-max', type=int, default=8, help='predictor steps; keep within accurate rollouts')
    ap.add_argument('--eps', type=float, default=None, help='arrival radius; default: data.EPS_SCALE x median block gap')
    ap.add_argument('--pool', type=int, default=100_000, help='hops per round')
    ap.add_argument('--rounds', type=int, default=10)
    ap.add_argument('--steps-per-round', type=int, default=4000)
    ap.add_argument('--keep-pools', type=int, default=3, help='rounds of hops kept for training')
    ap.add_argument('--chained-hops', type=int, default=0, help='chained multi-hop rollouts per round for dH training')
    ap.add_argument('--chain-len', type=int, default=2, help='length of hop chain (e.g. 2)')
    ap.add_argument('--u-max-q', type=float, default=0.9,
                    help='mask hops above this quantile of summed disagreement (1 = keep all)')
    ap.add_argument('--pair-frac', type=float, default=0.3)
    ap.add_argument('--coverage-episodes', type=int, default=256)
    ap.add_argument('--coverage-steps', type=int, default=30)
    ap.add_argument('--plan-cost', default='hilbert', choices=('l2', 'qrl', 'hilbert', 'dH', 'dH_linear'),
                    help="the coverage planner's cost; match evaluate's --cost")
    ap.add_argument('--subgoal', help='train_subgoal checkpoint: the coverage planner then proposes '
                                      'with it (search=learned), as evaluate --search learned does')
    ap.add_argument('--mix-bank', type=float, default=0.0,
                    help='fraction of coverage planner sequences sampled from support bank')
    ap.add_argument('--flow-steps', type=int, default=0,
                    help='override FlowMatchingSubgoalHead Euler steps during coverage (0: model default)')
    ap.add_argument('--flow-temp', type=float, default=0.0,
                    help='override FlowMatchingSubgoalHead sampling temp during coverage (0: model default)')
    ap.add_argument('--guide-scale', type=float, default=PlannerConfig.guide_scale,
                    help='option-guided flow sampling scale during coverage (0: off)')
    ap.add_argument('--guide-every', type=int, default=PlannerConfig.guide_every,
                    help='apply option guidance every N Euler steps during coverage')
    ap.add_argument('--guide-clip', type=float, default=PlannerConfig.guide_clip,
                    help='per-sample RMS clip for option guidance gradient during coverage')
    ap.add_argument('--adapt-subgoal', action='store_true',
                    help='co-adapt the subgoal proposer in imagination to the current controller pi')
    ap.add_argument('--subgoal-out', help='where to save the adapted subgoal checkpoint (default: <out>.subgoal.pt)')
    ap.add_argument('--subgoal-steps-per-round', type=int, default=1000)
    ap.add_argument('--subgoal-lr', type=float, default=1e-4)
    ap.add_argument('--subgoal-off-frac', type=float, default=0.4)
    ap.add_argument('--subgoal-traj-frac', type=float, default=0.3)
    ap.add_argument('--subgoal-expert-frac', type=float, default=0.0,
                    help='fraction of option-planner expert-iteration targets distilled into proposer')
    ap.add_argument('--subgoal-p-gamma', type=float, default=2.0)
    ap.add_argument('--subgoal-awr-beta', type=float, default=2.0)
    ap.add_argument('--subgoal-goal-max', type=int, default=40)
    # models
    ap.add_argument('--om-kind', default='mlp', choices=('mlp', 'flow'),
                    help='mlp: OptionModel (Gaussian/mean); flow: FlowOptionModel (distributional OT-CFM landing)')
    ap.add_argument('--om-flow-steps', type=int, default=6, help='Euler steps for --om-kind flow')
    ap.add_argument('--om-depth', type=int, default=3)
    ap.add_argument('--om-chain-weight', type=float, default=0.0,
                    help='compositional multi-hop supervision weight for O(z, c) using --chained-hops (0: off)')
    ap.add_argument('--n-modes', type=int, default=1)
    ap.add_argument('--hidden', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--w-tau', type=float, default=0.1)
    ap.add_argument('--fail-penalty', type=float, default=5.0)
    # push-up saturation in blocks, as d_psi's in train_heads: at 4 x T_max (32) the
    # push stopped before goals 20-30 blocks away were ordered (Spearman fell to 0.31)
    ap.add_argument('--qrl-margin', type=float, default=200.0)
    ap.add_argument('--dH-kind', default='qmet', choices=('qmet', 'residual'),
                    help='qmet: standalone QuasimetricHead; residual: frozen Hilbert base + directed QuasimetricHead residual')
    ap.add_argument('--dH-loss', default='qrl', choices=('qrl', 'smdp_td', 'model_bellman'),
                    help='objective for controller-time quasimetric d_H: qrl, smdp_td, or model_bellman')
    ap.add_argument('--dH-expectile', type=float, default=0.8,
                    help='expectile tau for --dH-loss smdp_td (upper expectile on V = -d_H)')
    ap.add_argument('--dH-gamma', type=float, default=0.99,
                    help='per-step discount factor for --dH-loss smdp_td / model_bellman')
    ap.add_argument('--dH-tau-ema', type=float, default=0.005,
                    help='target EMA rate for --dH-loss smdp_td / model_bellman')
    ap.add_argument('--dH-p-future', type=float, default=0.25,
                    help='trajectory-future goal fraction in --dH-loss smdp_td / model_bellman')
    ap.add_argument('--dH-bellman-cands', type=int, default=16,
                    help='candidate options per anchor in --dH-loss model_bellman')
    ap.add_argument('--dH-bellman-temp', type=float, default=0.0,
                    help='softmin temperature in --dH-loss model_bellman (0: hard min)')
    ap.add_argument('--dH-fail-penalty', type=float, default=1.0,
                    help='-fail_penalty * log p risk term in --dH-loss model_bellman')
    ap.add_argument('--dH-res-l2', type=float, default=1e-3,
                    help='L2 shrinkage weight on ResidualQuasimetricHead delta in --dH-loss model_bellman')
    ap.add_argument('--ensemble', type=int, default=1,
                    help='number of bootstrapped OptionModels in OptionEnsemble')
    ap.add_argument('--bootstrap-frac', type=float, default=0.75,
                    help='fraction of pool hops visible to each ensemble member when --ensemble > 1')
    ap.add_argument('--calibrate', action='store_true',
                    help='fit held-out logit temperature and epistemic shrinkage on half of val_hops')
    ap.add_argument('--ngc', action='store_true', help='include NGC in the ladder eval')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    add_split_args(ap)
    args = ap.parse_args()
    split_kw = resolve_split(args)

    gen = seed_all(args.seed)
    dev = pick_device(args.device)
    task = TASKS[args.task]
    buf = LatentBuffer.load(args.latents, dev, 'train', **split_kw)
    val = LatentBuffer.load(args.latents, dev, 'val', **split_kw)
    ll = load_lewm(args.lewm or task['lewm'], task['frameskip'], dev)
    heads, _ = load_heads(args.heads, dev)
    eps = args.eps or buf.default_eps()
    T = args.T_max
    pi = build_controller(args, ll, heads, buf)
    ens = heads.get('ensemble')
    unc = ens.disagreement if ens is not None and args.u_max_q < 1 else None

    D = buf.latent_dim
    om_scale = buf.latent_std().clamp(min=1e-3)
    def _make_om():
        if args.om_kind == 'flow':
            return FlowOptionModel(D, hidden=args.hidden, depth=args.om_depth,
                                   n_modes=args.n_modes, scale=om_scale,
                                   n_steps=args.om_flow_steps).to(dev)
        return OptionModel(D, hidden=args.hidden, depth=args.om_depth, n_modes=args.n_modes).to(dev)

    if args.ensemble > 1:
        models = []
        for e in range(args.ensemble):
            with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
                torch.manual_seed(args.seed + 1009 * e)
                models.append(_make_om())
        om = OptionEnsemble(models).to(dev)
    else:
        models = None
        om = _make_om()
    if args.dH_kind == 'residual':
        if 'hilbert' not in heads:
            raise SystemExit('--dH-kind residual requires a hilbert head in --heads')
        dH = ResidualQuasimetricHead(D, base=copy.deepcopy(heads['hilbert'])).to(dev)
    else:
        dH = QuasimetricHead(D).to(dev)
    if args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        if 'option_ensemble' in ck and models is not None:
            for m, sd in zip(models, ck['option_ensemble']):
                m.load_state_dict(sd)
        elif models is not None:
            for m in models:
                m.load_state_dict(ck['option_model'])
        else:
            om.load_state_dict(ck['option_model'])
        dH.load_state_dict(ck['dH'])
    reg = LossRegistry().add('option', 1.0, False).add('dH', 1.0, False).check_cap()
    if models is not None:
        opts_om = [torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4) for m in models]
        opt_om = None
    else:
        opts_om = None
        opt_om = torch.optim.AdamW(om.parameters(), lr=args.lr, weight_decay=1e-4)
    opt_dH = torch.optim.AdamW(dH.parameters(), lr=args.lr, weight_decay=1e-4)
    dual = QRLDual().to(dev)
    dual_opt = torch.optim.Adam(dual.parameters(), lr=1e-2)
    dH_target = copy.deepcopy(dH).requires_grad_(False) if args.dH_loss in ('smdp_td', 'model_bellman') else None
    margin = args.qrl_margin

    if args.adapt_subgoal and not args.subgoal:
        raise SystemExit('--adapt-subgoal needs --subgoal (train a base proposer with leom.train_subgoal)')
    proposer = load_subgoal(args.subgoal, dev, trainable=args.adapt_subgoal) if args.subgoal else None
    opt_subgoal = (
        torch.optim.AdamW(proposer.parameters(), lr=args.subgoal_lr, weight_decay=1e-4)
        if args.adapt_subgoal else None
    )
    traj_pool = ImaginedTrajPool() if args.adapt_subgoal else None

    proposal = CommandProposal(buf, T)
    pairs = PairPool()
    val_prop = CommandProposal(val, T, weights={**CommandProposal.DEFAULT_WEIGHTS, 'planner': 0})
    val_hops = generate_hops(ll, pi, val, val_prop, 8192, T, eps, unc, gen=gen)
    val_eval_hops = val_hops.index(slice(0, len(val_hops) // 2)) if args.calibrate else val_hops
    val_cal_hops = val_hops.index(slice(len(val_hops) // 2, len(val_hops))) if args.calibrate else None
    ngc = make_cost('ngc', buffer=buf) if args.ngc else None
    tag = run_tag(ctrl=args.controller, T=T, frac=args.frac, s=args.seed)
    log = CSVLog(results_dir(args.task) / f'option_{tag}.csv')
    print(f'[option] D={D} T_max={T} eps={eps:.4f} controller={args.controller} ens={args.ensemble} '
          f'val imagined success={val_hops.success.float().mean():.3f} {reg.describe()}')

    def evaluate(step, rnd, extra=None):
        om.eval()
        dH.eval()
        with torch.no_grad():
            row = {'step': step, 'round': rnd, **evaluate_option_model(om, val_eval_hops)}
            p = torch.sigmoid(om(val_eval_hops.z0, val_eval_hops.command)['p_logit'])
            for i, s in enumerate(SOURCES):
                m = val_eval_hops.source == i
                if m.sum() > 50:
                    row[f'ece_{s}'] = reliability(p[m], val_eval_hops.success[m])[0]
            row.update(ladder_eval({**heads, 'dH': dH}, val, ngc, gen))
        row.update(extra or {})
        print(f'[option {step}] {fmt(row)}')
        log.write(**row)
        om.train()
        dH.train()
        return row

    out = Path(args.out if args.out.endswith('.pt') else f'{args.out}.pt')
    out.parent.mkdir(parents=True, exist_ok=True)
    subgoal_out = (
        Path(args.subgoal_out if args.subgoal_out.endswith('.pt') else f'{args.subgoal_out}.pt')
        if args.subgoal_out else out.with_name(f'{out.stem}.subgoal.pt')
    )
    state_path = out.with_name(f'{out.stem}.state.pt')
    parts = {'option_model': om, 'dH': dH, 'opt_dH': opt_dH,
             'dual': dual, 'dual_opt': dual_opt}
    if opts_om is not None:
        for i, opt_i in enumerate(opts_om):
            parts[f'opt_om_{i}'] = opt_i
    else:
        parts['opt_om'] = opt_om
    if dH_target is not None:
        parts['dH_target'] = dH_target
    if args.adapt_subgoal:
        parts['proposer'] = proposer
        parts['opt_subgoal'] = opt_subgoal
    pools, chained_pools, chain_steps_pools, step, u_max, start = [], [], [], 0, float('inf'), 1
    if state_path.exists():  # rerun after a timed-out job: continue after the last round
        st = torch.load(state_path, map_location=dev, weights_only=True)
        check_resume(st, args)
        for k, m in parts.items():
            if k in st:
                m.load_state_dict(st[k])
        gen.set_state(st['gen'])
        step, u_max, start = st['step'], st['u_max'], st['round'] + 1
        if start > args.rounds:
            print(f'[option] {out} already trained ({st["round"]} rounds)')
            return
        pk = torch.load(out.with_suffix('.pairs.pt'), map_location=dev, weights_only=True)
        pairs.z, pairs.a, pairs.c = pk['z'], pk['a'], pk['c']
        # the replay window of older hop pools is not saved: it refills over --keep-pools rounds
        print(f'[option] resuming at round {start}')
    elif args.init:
        evaluate(0, 0, {'note': 'after swap, before re-learning'})

    pcfg = PlannerConfig(T_max=T, eps=eps, samples=128, elites=16, support=128, bank_sample=4096,
                         search='learned' if args.subgoal else 'unconstrained',
                         mix_bank=args.mix_bank,
                         flow_steps=args.flow_steps, flow_temp=args.flow_temp,
                         guide_scale=args.guide_scale, guide_every=args.guide_every,
                         guide_clip=args.guide_clip)
    for rnd in range(start, args.rounds + 1):
        new = generate_hops(ll, pi, buf, proposal, args.pool, T, eps, unc, gen=gen,
                            pairs=pairs, pair_frac=args.pair_frac)
        if unc is not None and rnd == 1:
            u_max = float(new.unc.quantile(args.u_max_q))
        pools = (pools + [new])[-args.keep_pools:]
        hops = pools[0]
        for p in pools[1:]:
            hops = hops.cat(p)
        keep = label_mask(hops, u_max)
        
        chained_hops = None
        chain_steps = None
        if args.chained_hops > 0:
            need_steps = args.om_chain_weight > 0.0
            new_chained, new_steps = generate_chained_hops(
                ll, pi, buf, proposal, args.chained_hops, T, eps,
                chain_len=args.chain_len, gen=gen, return_steps=need_steps,
                uncertainty=unc,
            )
            chained_pools = (chained_pools + [new_chained])[-args.keep_pools:]
            chained_hops = chained_pools[0]
            for cp in chained_pools[1:]:
                chained_hops = chained_hops.cat(cp)
            if need_steps:
                chain_steps_pools = (chain_steps_pools + [new_steps])[-args.keep_pools:]
                chain_steps = []
                for k_step in range(len(chain_steps_pools[0])):
                    hk = chain_steps_pools[0][k_step]
                    for sp in chain_steps_pools[1:]:
                        hk = hk.cat(sp[k_step])
                    chain_steps.append(hk)

        member_pools = None
        if models is not None:
            m_n = max(1, int(len(hops) * args.bootstrap_frac))
            member_pools = [
                torch.randperm(len(hops), generator=gen).to(dev)[:m_n]
                if m_n < len(hops) else torch.arange(len(hops), device=dev)
                for _ in models
            ]

        for _ in range(args.steps_per_round):
            step += 1
            idx = torch.randint(len(hops), (args.batch,), generator=gen).to(dev)
            ch_idx = None
            if chained_hops is not None and len(chained_hops) > 0:
                ch_idx = torch.randint(len(chained_hops), (min(args.batch, len(chained_hops)),), generator=gen).to(dev)
            if models is not None:
                st = {}
                for e, (m_e, opt_e) in enumerate(zip(models, opts_om)):
                    mp = member_pools[e]
                    idx_e = mp[torch.randint(len(mp), (args.batch,), generator=gen).to(dev)]
                    st_e = option_step(m_e, opt_e, hops, idx_e, keep, args.w_tau,
                                       chain_steps=chain_steps, chain_idx=ch_idx,
                                       w_chain=args.om_chain_weight, gen=gen, u_max=u_max)
                    if e == 0:
                        st = st_e
            else:
                st = option_step(om, opt_om, hops, idx, keep, args.w_tau,
                                 chain_steps=chain_steps, chain_idx=ch_idx,
                                 w_chain=args.om_chain_weight, gen=gen, u_max=u_max)
            if args.dH_loss == 'model_bellman':
                st.update(dH_model_bellman_step(
                    dH, dH_target, om, opt_dH, hops, idx, buf, eps,
                    proposer=proposer, gen=gen, keep=keep, tau_ema=args.dH_tau_ema,
                    gamma=args.dH_gamma, n_cands=args.dH_bellman_cands,
                    fail_penalty=args.dH_fail_penalty, softmin_temp=args.dH_bellman_temp,
                    res_l2=args.dH_res_l2, p_future=args.dH_p_future,
                ))
            elif args.dH_loss == 'smdp_td':
                st.update(dH_smdp_step(
                    dH, dH_target, opt_dH, hops, idx, buf, eps, gen,
                    chained=chained_hops, chained_idx=ch_idx, keep=keep,
                    expectile=args.dH_expectile, gamma=args.dH_gamma, tau_ema=args.dH_tau_ema,
                    p_future=args.dH_p_future,
                ))
            else:
                st.update(dH_step(dH, dual, opt_dH, dual_opt, hops, idx, buf, T, args.fail_penalty,
                                  gen, margin=margin, chained=chained_hops, chained_idx=ch_idx,
                                  keep=keep))
        # coverage: run the hierarchy inside the frozen model, harvest where it searched
        om.eval()
        dH.eval()
        if proposer is not None:
            proposer.eval()
        plan_cost_fn = make_cost(args.plan_cost, {**heads, 'dH': dH}, gamma=args.dH_gamma)
        planner = CommandPlanner(om, plan_cost_fn, buf.z, pcfg, proposer=proposer)
        agent = HierAgent(ll, pi, om, planner, uncertainty=unc, proposal=proposal, pairs=pairs)
        if args.adapt_subgoal:
            im, traj_z, traj_u = imagined_episodes(
                ll, agent, buf, args.coverage_episodes, args.coverage_steps, gen, return_traj=True
            )
            traj_pool.add(traj_z, traj_u)
            sg_st = {}
            for _ in range(args.subgoal_steps_per_round):
                sg_st = subgoal_adapt_step(
                    proposer, opt_subgoal, om, plan_cost_fn, hops, keep, buf,
                    batch=min(args.batch, 512), goal_max=args.subgoal_goal_max,
                    traj_pool=traj_pool, u_max=u_max,
                    off_frac=args.subgoal_off_frac, traj_frac=args.subgoal_traj_frac,
                    expert_frac=args.subgoal_expert_frac, planner=planner,
                    p_gamma=args.subgoal_p_gamma, awr_beta=args.subgoal_awr_beta, gen=gen,
                )
            proposer.eval()
            st.update(sg_st)
        else:
            im = imagined_episodes(ll, agent, buf, args.coverage_episodes, args.coverage_steps, gen)
        if args.calibrate and val_cal_hops is not None:
            om.eval()
            st.update(calibrate_option_ensemble(om, val_cal_hops))
        evaluate(step, rnd, {
            **st, 'pool_success': new.success.float().mean().item(),
            'masked_frac': 1 - keep.float().mean().item(), 'pairs': len(pairs),
            'imagined_episode_success': im, 'u_max': u_max,
        })
        ck = {
            'option_model': (models[0] if models is not None else om).state_dict(),
            'dH': dH.state_dict(),
            'cfg': {'latent_dim': D, 'hidden': args.hidden, 'n_modes': args.n_modes,
                    'om_kind': args.om_kind, 'om_depth': args.om_depth,
                    'om_flow_steps': args.om_flow_steps,
                    'T_max': T, 'eps': eps, 'u_max': u_max,
                    'dH_kind': args.dH_kind, 'dH_loss': args.dH_loss, 'dH_gamma': args.dH_gamma,
                    'ensemble': args.ensemble},
            'args': vars(args),
        }
        if models is not None:
            ck['option_ensemble'] = [m.state_dict() for m in models]
            ck['cal'] = {
                'logit_scale': float(om.logit_scale),
                'logit_bias': float(om.logit_bias),
                'unc_alpha': float(om.unc_alpha),
            }
        save_atomic(ck, out)  # latest, read by evaluate
        save_atomic(ck, out.with_name(f'{out.stem}.round{rnd}.pt'))  # kept
        if args.adapt_subgoal:
            sg_ck = subgoal_checkpoint(proposer, args)
            save_atomic(sg_ck, subgoal_out)
            save_atomic(sg_ck, subgoal_out.with_name(f'{subgoal_out.stem}.round{rnd}.pt'))
        save_atomic({'z': pairs.z, 'a': pairs.a, 'c': pairs.c}, out.with_suffix('.pairs.pt'))
        save_atomic({'split_identity': split_identity(args), 'step': step, 'round': rnd, 'u_max': u_max, 'gen': gen.get_state(),
                     **{k: m.state_dict() for k, m in parts.items()}}, state_path)


def _build_option_member(c: dict):
    om_kind = c.get('om_kind', 'mlp')
    if om_kind == 'flow':
        return FlowOptionModel(
            c['latent_dim'], hidden=c['hidden'], depth=c.get('om_depth', 3),
            n_modes=c['n_modes'], n_steps=c.get('om_flow_steps', 6),
        )
    return OptionModel(c['latent_dim'], hidden=c['hidden'], depth=c.get('om_depth', 3),
                       n_modes=c['n_modes'])


def _load_single_option(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    c = ck['cfg']
    if 'option_ensemble' in ck:
        ms = []
        for sd in ck['option_ensemble']:
            m = _build_option_member(c)
            m.load_state_dict(sd)
            ms.append(m)
        om = OptionEnsemble(ms)
        if 'cal' in ck:
            om.logit_scale.fill_(ck['cal']['logit_scale'])
            om.logit_bias.fill_(ck['cal']['logit_bias'])
            om.unc_alpha.fill_(ck['cal']['unc_alpha'])
    else:
        om = _build_option_member(c)
        om.load_state_dict(ck['option_model'])
    dH_kind = c.get('dH_kind', 'qmet')
    dH = ResidualQuasimetricHead(c['latent_dim']) if dH_kind == 'residual' else QuasimetricHead(c['latent_dim'])
    dH.load_state_dict(ck['dH'])
    return om, dH, c


def load_option(path, device='cpu'):
    paths = [p.strip() for p in str(path).split(',') if p.strip()]
    if len(paths) == 1:
        om, dH, c = _load_single_option(paths[0])
        return om.to(device).eval(), dH.to(device).eval(), c
    models = []
    dH0, c0 = None, None
    for p in paths:
        om_i, dH_i, c_i = _load_single_option(p)
        if dH0 is None:
            dH0, c0 = dH_i, c_i
        if isinstance(om_i, OptionEnsemble):
            models.extend(list(om_i.models))
        else:
            models.append(om_i)
    ens = OptionEnsemble(models)
    return ens.to(device).eval(), dH0.to(device).eval(), c0


if __name__ == '__main__':
    main()
