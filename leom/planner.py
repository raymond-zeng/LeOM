"""Phase 3: planning over commands with the option model alone.

`CommandPlanner` runs CEM over short sequences of commands. Each sequence is
scored on predicted outcomes: summed durations, -log predicted success, and
the ladder cost from the last predicted landing to the goal (best prefix, so
shorter plans can win). A command pi cannot fulfil is scored where it would
actually land. `score='commanded'` is the ablation that scores a command as
if it were reached (the unconstrained-search failure).

Agents share one interface, `reset(B)` then `act(window, goal) -> block`
once per action block, so `evaluate.py` and the toy run them identically:
  HierAgent    ours: certify, execute with pi, monitor, revise, log real hops
  FlatAgent    pi (or any controller) aimed straight at the goal
  OracleAgent  Phase 0 ceiling: true future latents as subgoals every k blocks
"""

from dataclasses import dataclass
import math

import torch

from leom.heads import FlowMatchingSubgoalHead, FlowOptionModel
from leom.hops import Hops, imagine


@dataclass
class PlannerConfig:
    n_hops: int = 5
    samples: int = 256
    elites: int = 32
    iters: int = 3
    support: int = 256  # bank latents kept per query as the proposal
    bank_sample: int = 4096  # bank latents scored per query to pick them
    noise: float = 0.25  # refinement std, in units of the latent std
    # w_dist 4 / 5 hops: with w_dist 1 / 3 hops the planner took ~2-block hops that
    # barely progressed (Hilbert shrinks by gamma^k < 1 per block of progress);
    # PushT offset 100 / 150 went 32 -> 45% / 30 -> 41%
    w_tau: float = 1.0
    w_dist: float = 4.0
    w_fail: float = 5.0
    w_unc: float = 0.0  # epistemic uncertainty penalty on OptionEnsemble out['unc'] (0: off)
    p_lcb: float = 0.0  # lower confidence bound multiplier on out['unc_p'] (0: off)
    om_samples: int = 1  # FlowOptionModel samples per hop for distributional/CVaR scoring (>1: multi-sample)
    cvar_alpha: float = 0.0  # worst-alpha fraction for CVaR over multi-sample landings (0: expected mean)
    route_unc: float = 0.0  # epistemic uncertainty threshold to route hop to upgraded controller (0: off)
    route_p: float = 0.0  # predicted p_succ threshold to route hop to upgraded controller (0: off)
    route_random: float = 0.0  # matched-rate random routing probability control (0: off)
    score: str = 'landing'  # 'landing' | 'commanded' | 'commanded_wfail' | 'progress'
    p_min: float = 0.0  # reachability constraint for progress score (0: unconstrained)
    min_hop_dist: float = 0.0  # reject/penalize candidate subgoals with ||c - z|| < min_hop_dist
    # 'unconstrained' | 'restricted' (Hi-LeWM-style, the Phase 2 gate's partner)
    # | 'demo' (diagnostic: only the episode's demonstration latents, see plan_demo)
    # | 'learned' (a SubgoalHead proposes each hop, see plan_learned)
    search: str = 'unconstrained'
    snap: int = 0  # 'learned' | 'beam': snap proposals to one of their n nearest bank latents (0: raw, no bank)
    mix_bank: float = 0.0  # 'learned' | 'beam': fraction of candidate commands drawn from bank support
    beam_width: int = 16  # 'beam': surviving frontier states per hop
    beam_branch: int = 16  # 'beam': candidate commands expanded per frontier state
    beam_root: int = 128  # 'beam': depth-0 candidate fan-out before pruning to beam_width (0: use beam_branch)
    beam_div: float = 0.0  # 'beam': minimum latent separation between kept frontier landings (0: off)
    beam_k_strat: bool = False  # 'beam': preserve balanced root frontier across proposer horizons k=1..k_max
    beam_funnel: bool = False  # 'beam': wide-to-narrow frontier (4*W -> 2*W -> W) at constant W*M work
    beam_softmin: float = 0.0  # 'beam': softmin Bellman backup inverse temperature (>0 for expectimax tree backup)
    beam_tree_fanout: str = ''  # 'beam': comma-separated tree fanouts per depth (e.g. '64,4,3,3')
    verify_roots: int = 0  # 'beam': Stage-2 root verification count (0: off; >0: roll out full-K then verify top-W)
    verify_rollouts: int = 8  # 'beam' verify: continuations per verified root (including Stage-1 trajectory)
    verify_topq: int = 2  # 'beam' verify: score each verified root by mean of its best `verify_topq` continuations
    replan_hyst: float = 0.0  # MPC hysteresis: keep shifted previous plan if within this margin of fresh plan
    local_bank_k: int = 128  # 'beam': local reachable bank pool per frontier state when mix_bank > 0
    bank_filter: str = 'l2'  # 'l2' (default L2+cost pool) | 'reach' (cost-reachability filter then progress)
    flow_steps: int = 0  # override FlowMatchingSubgoalHead Euler steps (0: model default)
    flow_temp: float = 0.0  # override FlowMatchingSubgoalHead sampling temp (0: model default)
    guide_scale: float = 0.0  # option-guided flow sampling step scale (0: off)
    guide_every: int = 2  # apply option guidance every N Euler steps (final step always unguided)
    guide_clip: float = 1.0  # per-sample RMS clip for option guidance gradient
    p_direct: float = 0.8  # direct-goal gate: command goal directly when om gives p >= p_direct (0: off)
    # inside the arrival radius of the final goal, command the goal itself instead of
    # searching for a subgoal next to it: a controller that finishes (holds, places the
    # agent) can only do so when its command is the goal
    goal_snap: bool = False
    # execute the plan's hops in order up to its best prefix, replanning only after a
    # timeout, an uncertainty spike or the plan's end (LeWM executes its whole CEM plan
    # the same way); otherwise replan after every hop
    commit: bool = False
    # certification and monitoring
    p_hi: float = 0.8
    p_lo: float = 0.4
    margin: int = 2
    T_max: int = 10
    eps: float = 1.0
    hop_timeout: int = 0  # max steps per executed hop (0: align with T_max; -1: ceil(pred_tau) + margin)
    surprise: float = 2.0  # landing error that counts as a surprise
    u_max: float = float('inf')  # mid-hop uncertainty that triggers a replan


def snap_to(x, nodes, n, chunk=8192):
    """Each row of x replaced by one of its n nearest `nodes`, chosen uniformly."""
    out = torch.empty_like(x)
    for i in range(0, len(x), chunk):
        near = torch.cdist(x[i:i + chunk], nodes).topk(n, dim=1, largest=False).indices
        pick = torch.randint(n, (len(near), 1), device=x.device)
        out[i:i + chunk] = nodes[near.gather(1, pick)[:, 0]]
    return out


class CommandPlanner:
    def __init__(self, option_model, cost, bank: torch.Tensor | None, cfg: PlannerConfig,
                 extra_proposals=None, support_cost=None, buffer=None, proposer=None):
        self.om = option_model
        self.cost = cost
        self.proposer = proposer  # SubgoalHead, needed by search='learned'
        # cost used only to preselect bank latents; NGC is too slow for B x 4096 goals
        self.support_cost = support_cost or cost
        self.bank = bank
        self.buffer = buffer  # LatentBuffer, needed by search='restricted'
        self.cfg = cfg
        self.std = bank.std(0) if bank is not None and len(bank) > 0 else None
        self.extra = extra_proposals  # (z, g) -> (B, K, D), e.g. H-JEPA predictions
        self.calls = 0
        self.om_rows = 0
        self.direct_hops = 0
        self.last_direct = None

    def _support(self, z, g):
        c = self.cfg
        B = z.size(0)
        j = torch.randint(len(self.bank), (c.bank_sample,), device=z.device)
        cand = self.bank[j]  # (M, D)
        M = len(cand)
        zz = z.repeat_interleave(M, 0)
        gg = g.repeat_interleave(M, 0)
        cc = cand.repeat(B, 1)
        score = (self.support_cost(zz, cc) + self.support_cost(cc, gg)).view(B, M)
        top = score.topk(min(c.support, M), largest=False).indices
        sup = cand[top]  # (B, m, D)
        parts = [sup, g[:, None]]
        if self.extra is not None:
            parts.append(self.extra(z, g))
        return torch.cat(parts, 1)

    def _local_support(self, zk, gg, nodes, n_pick):
        """Local reachable bank candidates near `zk`, ranked toward `gg`."""
        c = self.cfg
        N, M_bank = zk.size(0), nodes.size(0)
        L = min(c.local_bank_k, M_bank)
        d2 = torch.cdist(zk, nodes)  # (N, M_bank)
        if c.min_hop_dist > 0.0:
            far_enough = d2 >= c.min_hop_dist
            has_any = far_enough.any(dim=-1, keepdim=True)
            d2 = torch.where(has_any & ~far_enough, float('inf'), d2)
        near_idx = d2.topk(L, dim=-1, largest=False).indices  # (N, L)
        cand = nodes[near_idx]  # (N, L, D)
        if not hasattr(self.support_cost, 'graph'):
            zz = zk[:, None].expand(N, L, -1).reshape(N * L, -1)
            cc = cand.reshape(N * L, -1)
            ge = gg[:, None].expand(N, L, -1).reshape(N * L, -1)
            if c.bank_filter == 'reach':
                dz = self.support_cost(zz, cc).view(N, L)
                dg = self.support_cost(cc, ge).view(N, L)
                n_reach = min(L, max(n_pick * 2, L // 3))
                reach_idx = dz.topk(n_reach, dim=-1, largest=False).indices
                cand = cand.gather(1, reach_idx[..., None].expand(-1, -1, cand.size(-1)))
                sc = 0.5 * dz.gather(1, reach_idx) + dg.gather(1, reach_idx)
                if n_pick <= cand.size(1):
                    top = sc.topk(n_pick, dim=-1, largest=False).indices
                    return cand.gather(1, top[..., None].expand(-1, -1, cand.size(-1)))
            else:
                sc = (self.support_cost(zz, cc) + self.support_cost(cc, ge)).view(N, L)
                pool = min(L, max(1, max(L // 2, n_pick * 2)))
                top = sc.topk(pool, dim=-1, largest=False).indices
                cand = cand.gather(1, top[..., None].expand(-1, -1, cand.size(-1)))
        pick = torch.randint(cand.size(1), (N, n_pick), device=zk.device)
        return cand.gather(1, pick[..., None].expand(-1, -1, cand.size(-1)))

    def _query_om(self, z, c):
        if self.cfg.om_samples > 1 and isinstance(self.om, FlowOptionModel):
            return self.om(z, c, n_samples=self.cfg.om_samples)
        return self.om(z, c)

    def _terminal_cost(self, out, gg):
        c = self.cfg
        if c.om_samples > 1 and 'landings' in out and out['landings'].dim() == 3 and out['landings'].size(1) > 1:
            M = min(c.om_samples, out['landings'].size(1))
            lands = out['landings'][:, :M]
            N, _, D = lands.shape
            gg_m = gg[:, None].expand(N, M, D)
            dists = self.cost(lands.reshape(N * M, D), gg_m.reshape(N * M, D)).view(N, M)
            if c.cvar_alpha > 0.0:
                k_cvar = max(1, min(M, int(math.ceil(c.cvar_alpha * M))))
                return dists.topk(k_cvar, dim=1, largest=True).values.mean(1)
            return dists.mean(1)
        return self.cost(out['landing'], gg)

    def _eff_p(self, out):
        p = torch.sigmoid(out['p_logit'])
        if self.cfg.p_lcb > 0.0 and 'unc_p' in out:
            p = p - self.cfg.p_lcb * out['unc_p']
        return p.clamp(1e-6, 1.0)

    def _unc_pen(self, out):
        if self.cfg.w_unc > 0.0 and 'unc' in out:
            return self.cfg.w_unc * out['unc']
        return 0.0

    def _guide_energy(self, cz, cc, cg, diff_cost: bool):
        c = self.cfg
        out = self.om(cz, cc)
        self.om_rows += len(cz)
        p = self._eff_p(out)
        if c.score == 'progress':
            e = c.w_tau * out['tau'] + self._unc_pen(out)
            if diff_cost:
                e = e + c.w_dist * (p * self.cost(out['landing'], cg) + (1.0 - p) * self.cost(cz, cg))
            if c.p_min > 0.0:
                e = e + c.w_fail * (c.p_min - p).clamp(min=0.0)
            return e
        e = c.w_tau * out['tau'] - c.w_fail * torch.log(p.clamp(min=1e-4)) + self._unc_pen(out)
        if diff_cost:
            e = e + c.w_dist * self._terminal_cost(out, cg)
        return e

    def _step_score(self, z_start, ck, out, gg, run):
        """One-hop running score accumulation + terminal total cost, shared across planners."""
        c = self.cfg
        p = self._eff_p(out)
        if c.min_hop_dist > 0.0:
            dist_hop = torch.linalg.norm(ck - z_start, dim=-1)
            dist_goal = torch.linalg.norm(gg - z_start, dim=-1)
            too_short = (dist_hop < c.min_hop_dist) & (dist_goal >= c.min_hop_dist)
            run = run + torch.where(too_short, 1e4, 0.0)
        run = run + c.w_tau * out['tau'] + self._unc_pen(out)
        if c.score == 'landing':
            run = run - c.w_fail * torch.log(p.clamp(min=1e-4))
            zk = out['landing']
            total = run + c.w_dist * self._terminal_cost(out, gg)
        elif c.score == 'progress':
            v_curr = self.cost(z_start, gg)
            v_land = self._terminal_cost(out, gg)
            expected_dist = p * v_land + (1.0 - p) * v_curr
            zk = out['landing']
            penalty = c.w_fail * (c.p_min - p).clamp(min=0.0) if c.p_min > 0.0 else 0.0
            total = run + c.w_dist * expected_dist + penalty
        elif c.score == 'commanded_wfail':
            run = run - c.w_fail * torch.log(p.clamp(min=1e-4))
            zk = ck
            total = run + c.w_dist * self.cost(zk, gg)
        else:
            zk = ck
            total = run + c.w_dist * self.cost(zk, gg)
        return run, total, zk, p

    def evaluate(self, z, g, cmds):
        """cmds (B, S, K, D) -> total cost (B, S) and per-hop predictions."""
        c = self.cfg
        B, S, K, D = cmds.shape
        zk = z.repeat_interleave(S, 0)
        gg = g.repeat_interleave(S, 0)
        run = torch.zeros(B * S, device=z.device)
        best = torch.full((B * S,), float('inf'), device=z.device)
        k_best = torch.zeros(B * S, dtype=torch.long, device=z.device)  # last hop of the best prefix
        taus, ps, lands = [], [], []
        for k in range(K):
            ck = cmds[:, :, k].reshape(B * S, D)
            out = self._query_om(zk, ck)
            self.om_rows += B * S
            run, total, zk, p = self._step_score(zk, ck, out, gg, run)
            k_best = torch.where(total < best, torch.full_like(k_best, k), k_best)
            best = torch.minimum(best, total)
            taus.append(out['tau'])
            ps.append(p)
            lands.append(out['landing'])
        pred = {
            'tau': torch.stack(taus, 1).view(B, S, K),
            'p': torch.stack(ps, 1).view(B, S, K),
            'landing': torch.stack(lands, 1).view(B, S, K, D),
            'k_best': k_best.view(B, S),
        }
        return best.view(B, S), pred

    @torch.no_grad()
    def plan_restricted(self, z, g):
        """Commands restricted to transitions seen in training: each hop
        commands a latent 1..T_max blocks after the dataset frame nearest the
        current (predicted) state, the command-space analogue of Mind the
        Gap's search over training macro-actions. Random shooting, scored by
        the same option-model objective."""
        c, buf = self.cfg, self.buffer
        B, D, S, K = z.size(0), z.size(1), c.samples * c.iters, c.n_hops
        rows = torch.randint(len(buf), (c.bank_sample,), device=z.device)
        nodes = buf.z[rows]
        zk, cmds = z.repeat_interleave(S, 0), []
        for _ in range(K):
            near = rows[torch.cdist(zk, nodes).argmin(-1)]
            off = torch.randint(1, c.T_max + 1, (len(zk),), device=z.device)
            ck = buf.z[buf.future(near, off)]
            cmds.append(ck)
            if c.score.startswith('commanded'):
                zk = ck
            else:
                zk = self._query_om(zk, ck)['landing']
                self.om_rows += len(zk)
        cmds = torch.stack(cmds, 1).view(B, S, K, D)
        cost, pred = self.evaluate(z, g, cmds)
        b = cost.argmin(1)
        ar = torch.arange(B, device=z.device)
        return cmds[ar, b], {k: v[ar, b] for k, v in pred.items()}

    @torch.no_grad()
    def plan_demo(self, z, g, demo):
        """Diagnostic: commands are only this episode's demonstration latents
        at block stride (the oracle's subgoals, goal last), hops in demo order,
        scored by the usual objective. Near the oracle's success: the
        unconstrained candidate pool is what fails; far below it: the scoring."""
        c = self.cfg
        B, D, S, K = z.size(0), z.size(1), c.samples * c.iters, c.n_hops
        # first hop uniform over frames 1.. (frame 0 is the start state itself), each
        # later one uniform between the previous hop and the goal. (Sorting K uniform
        # draws instead makes the first hop the earliest of K, which leaves almost no
        # plans that start ahead of an agent late in the demo.)
        L, picks = demo.size(1), [torch.randint(1, demo.size(1), (B, S), device=z.device)]
        for _ in range(K - 1):
            prev = picks[-1]
            picks.append(prev + (torch.rand(B, S, device=z.device) * (L - prev)).long())
        pick = torch.stack(picks, -1)
        cmds = demo.gather(1, pick.view(B, S * K, 1).expand(-1, -1, D)).view(B, S, K, D)
        cost, pred = self.evaluate(z, g, cmds)
        b = cost.argmin(1)
        ar = torch.arange(B, device=z.device)
        return cmds[ar, b], {k: v[ar, b] for k, v in pred.items()}

    @torch.no_grad()
    def plan_factorial(self, z, goal, terminal, transition, coefficients, propose, *, diagnostics=False, control=None):
        """Shared one-pass prefix search. Caller handles forced goal snaps.

        propose(state, goal, depth) returns [B,S,D] commands with slot zero
        reserved for g. Changing terminal never changes the next proposal state.
        """
        cfg = self.cfg
        b, d = z.shape
        s = cfg.samples * cfg.iters
        state = z[:, None].expand(b, s, d)
        target = goal[:, None].expand_as(state)
        run = z.new_zeros(b, s)
        best = torch.full_like(run, torch.inf)
        depth = torch.zeros_like(best, dtype=torch.long)
        self.calls += 1
        def step(state, run, best, depth, propose, j):
            cmd = propose(state, target, j)
            out = self._query_om(state.reshape(-1, d), cmd.reshape(-1, d))
            self.om_rows += b * s
            distance = (state - cmd).norm(dim=-1)
            lam = torch.where(distance < cfg.eps, coefficients[:, 1:2], coefficients[:, :1])
            shrink = lam * (cfg.eps / distance.clamp_min(1e-8)).clamp_max(1)
            endpoints = {'cmd': cmd, 'geo': cmd + shrink[..., None] * (state - cmd),
                         'om': out['landing'].reshape(b, s, d)}
            short = (distance < cfg.min_hop_dist) & ((state - target).norm(dim=-1) >= cfg.min_hop_dist)
            if j == 0 and control is not None:
                control.eligible = ~short
                control.horizons = getattr(propose, 'horizons', None)
            tau = out['tau'].reshape(b, s)
            p = self._eff_p(out).reshape(b, s)
            run = run + 1e4 * short + cfg.w_tau * tau
            run = run - cfg.w_fail * p.clamp_min(1e-4).log()
            value = self.cost(endpoints[terminal].reshape(-1, d), target.reshape(-1, d)).view(b, s)
            total = run + cfg.w_dist * value
            depth = torch.where(total < best, j + 1, depth)
            best = torch.minimum(best, total)
            return endpoints[transition], run, best, depth, cmd, value, tau, p

        # Share the root commands, scores and next states exactly across all suffixes.
        state, run, best, depth, first, predicted, tau0, p0 = step(
            state, run, best, depth, propose, 0
        )
        root = state, run, best, depth
        scores, depths = [], []
        for m in range(control.repeats if control else 1):
            state, run, best, depth = root
            stream = propose if m == 0 else control.stream(m)
            for j in range(1, cfg.n_hops):
                state, run, best, depth = step(state, run, best, depth, stream, j)[:4]
            scores.append(best)
            depths.append(depth)
        if control:
            best, depth = control.reduce(root[2], scores, depths)
        row = torch.arange(b, device=z.device)
        slot = best.argmin(1)
        selection = first[row, slot], slot, depth[row, slot], predicted[row, slot]
        if diagnostics:
            return *selection, tau0[row, slot], p0[row, slot]
        return selection

    @torch.no_grad()
    def plan_learned(self, z, g):
        """Commands from the learned subgoal proposer: each hop proposes the latent
        k ~ U{1..k_max} blocks toward g from the current (predicted) state. When
        `snap > 0`, proposals snap to dataset bank latents; when `mix_bank > 0`,
        that fraction of candidate sequences draws from `_support(z, g)` instead of
        the proposer so off-policy detour waypoints remain searchable. Sample 0
        commands g itself at every hop, so the plan can fall back to pi alone."""
        c = self.cfg
        B, D, S, K = z.size(0), z.size(1), c.samples * c.iters, c.n_hops
        nodes = sup = None
        m_sup = 0
        if c.snap > 0:
            if self.bank is None:
                raise ValueError('snap > 0 requires a latent bank')
            nodes = self.bank[torch.randint(len(self.bank), (c.bank_sample,), device=z.device)]
        n_mix = min(S - 1, max(0, int(round(S * c.mix_bank)))) if c.mix_bank > 0.0 else 0
        if n_mix > 0:
            if self.bank is None:
                raise ValueError('mix_bank > 0 requires a latent bank')
            sup = self._support(z, g)  # (B, m, D)
            m_sup = sup.size(1)

        zk, gg, cmds = z.repeat_interleave(S, 0), g.repeat_interleave(S, 0), []
        direct = torch.zeros(B, S, dtype=torch.bool, device=z.device)
        direct[:, 0] = not c.score.startswith('commanded')
        direct = direct.flatten()
        mix_mask = torch.zeros(B, S, dtype=torch.bool, device=z.device)
        if n_mix > 0:
            mix_mask[:, S - n_mix:] = True
        mix_mask = mix_mask.flatten()
        non_direct = ~direct

        use_guidance = (
            isinstance(self.proposer, FlowMatchingSubgoalHead)
            and c.guide_scale > 0.0
            and not c.score.startswith('commanded')
        )
        diff_cost = not hasattr(self.cost, 'graph')

        def _guide_energy(cz, cc, cg):
            return self._guide_energy(cz, cc, cg, diff_cost)

        def _sample_hop(rows_mask, cur_z, cur_g):
            out = cur_z.new_empty(int(rows_mask.sum()), D)
            is_mix = mix_mask[rows_mask]
            is_prop = ~is_mix
            if is_prop.any():
                k = torch.randint(1, self.proposer.k_max + 1, (int(is_prop.sum()),), device=z.device)
                if isinstance(self.proposer, FlowMatchingSubgoalHead):
                    if use_guidance:
                        cp = self.proposer.sample_guided(
                            cur_z[is_prop], cur_g[is_prop], k, _guide_energy,
                            guide_scale=c.guide_scale, guide_every=c.guide_every,
                            guide_clip=c.guide_clip,
                            steps=c.flow_steps or None,
                            temp=c.flow_temp or None,
                        )
                    else:
                        cp = self.proposer.sample(
                            cur_z[is_prop], cur_g[is_prop], k,
                            steps=c.flow_steps or None,
                            temp=c.flow_temp or None,
                        )
                else:
                    cp = self.proposer(cur_z[is_prop], cur_g[is_prop], k)
                if c.snap > 0:
                    cp = snap_to(cp, nodes, c.snap)
                out[is_prop] = cp
            if is_mix.any():
                idx_mix = torch.nonzero(rows_mask).squeeze(-1)[is_mix]
                j = torch.randint(m_sup, (len(idx_mix),), device=z.device)
                out[is_mix] = sup[idx_mix // S, j]
            return out

        for _ in range(K):
            ck = gg.clone()
            if non_direct.any():
                ck[non_direct] = _sample_hop(non_direct, zk[non_direct], gg[non_direct])
            if c.min_hop_dist > 0.0:
                dist_goal = torch.linalg.norm(gg - zk, dim=-1)
                for _retry in range(3):
                    too_short = non_direct & (torch.linalg.norm(ck - zk, dim=-1) < c.min_hop_dist) & (dist_goal >= c.min_hop_dist)
                    if not too_short.any():
                        break
                    ck[too_short] = _sample_hop(too_short, zk[too_short], gg[too_short])
            cmds.append(ck)
            if c.score.startswith('commanded'):
                zk = ck
            else:
                zk = self._query_om(zk, ck)['landing']
                self.om_rows += len(zk)
        cmds = torch.stack(cmds, 1).view(B, S, K, D)
        cost, pred = self.evaluate(z, g, cmds)
        b = cost.argmin(1)
        ar = torch.arange(B, device=z.device)
        return cmds[ar, b], {k: v[ar, b] for k, v in pred.items()}

    @staticmethod
    def _select_beam(total_b: torch.Tensor, land_b: torch.Tensor, W: int, min_div: float) -> torch.Tensor:
        """Pick up to W lowest-cost indices, enforcing greedy latent separation >= min_div when possible."""
        B, C = total_b.shape
        next_w = min(W, C)
        if min_div <= 0.0 or next_w == C:
            return total_b.topk(next_w, dim=1, largest=False).indices
        order = total_b.argsort(dim=1)
        sorted_land = land_b.gather(1, order[..., None].expand(-1, -1, land_b.size(-1)))
        avail = torch.ones(B, C, dtype=torch.bool, device=total_b.device)
        picks = []
        for step in range(next_w):
            # True entries map to 1.0, False to 0.0; argmax returns the first True (lowest cost).
            best = avail.to(torch.int8).argmax(dim=1)
            picks.append(order.gather(1, best[:, None])[:, 0])
            avail.scatter_(1, best[:, None], False)
            if step == next_w - 1:
                break
            chosen_l = sorted_land.gather(1, best[:, None, None].expand(-1, 1, land_b.size(-1)))
            too_close = (sorted_land - chosen_l).norm(dim=-1) < min_div
            cand_avail = avail & ~too_close
            keep_mask = cand_avail.sum(dim=1, keepdim=True) >= (next_w - step - 1)
            avail = torch.where(keep_mask, cand_avail, avail)
        return torch.stack(picks, dim=1)

    @staticmethod
    def _select_k_stratified(total_b: torch.Tensor, k_idx: torch.Tensor, W: int, k_max: int) -> torch.Tensor:
        """Keep up to W indices per row, allocating proposer slots evenly across horizon buckets k=0..k_max-1."""
        B, C = total_b.shape
        next_w = min(W, C)
        if next_w == C:
            return torch.arange(C, device=total_b.device)[None].expand(B, C)
        reserved = torch.nonzero(k_idx < 0).squeeze(-1)[:next_w]
        picks = [reserved[None].expand(B, -1)] if len(reserved) > 0 else []
        taken = torch.zeros(B, C, dtype=torch.bool, device=total_b.device)
        if len(reserved) > 0:
            taken[:, reserved] = True
        rem = next_w - len(reserved)
        buckets = [torch.nonzero(k_idx == b).squeeze(-1) for b in range(k_max)]
        buckets = [bk for bk in buckets if len(bk) > 0]
        if buckets and rem > 0:
            q, r = divmod(rem, len(buckets))
            for bi, bk in enumerate(buckets):
                take = min(len(bk), q + (1 if bi < r else 0))
                if take <= 0:
                    continue
                loc = total_b[:, bk].topk(take, dim=1, largest=False).indices
                chosen = bk[loc]
                picks.append(chosen)
                taken.scatter_(1, chosen, True)
        picked = torch.cat(picks, dim=1) if picks else total_b.new_empty(B, 0, dtype=torch.long)
        shortfall = next_w - picked.size(1)
        if shortfall > 0:
            avail_scores = torch.where(taken, float('inf'), total_b)
            fill = avail_scores.topk(shortfall, dim=1, largest=False).indices
            picked = torch.cat([picked, fill], dim=1)
        return picked

    def _beam_prep(self, z):
        c = self.cfg
        if c.mix_bank < 1.0 and self.proposer is None:
            raise ValueError('search=beam with mix_bank < 1.0 requires a proposer')
        nodes = None
        if c.snap > 0 or c.mix_bank > 0.0:
            if self.bank is None:
                raise ValueError('snap > 0 or mix_bank > 0 requires a latent bank')
            if len(self.bank) <= c.bank_sample:
                nodes = self.bank
            else:
                nodes = self.bank[torch.randint(len(self.bank), (c.bank_sample,), device=z.device)]
        return nodes

    def _beam_candidates(self, cur_z, cur_g, branch_d, cyclic_k, nodes, prev_first=None, include_goal=True):
        """Generate (N, branch_d, D) subgoal candidates plus (branch_d,) horizon bucket tags (-1 for fixed)."""
        c = self.cfg
        N, D = cur_z.shape
        dev = cur_z.device
        parts, tag_parts = [], []
        if include_goal and not c.score.startswith('commanded') and branch_d >= 1:
            parts.append(cur_g[:, None])
            tag_parts.append(torch.tensor([-1], device=dev, dtype=torch.long))
        if prev_first is not None and len(parts) < branch_d:
            parts.append(prev_first[:, None])
            tag_parts.append(torch.tensor([-1], device=dev, dtype=torch.long))
        n_rest = max(0, branch_d - len(parts))
        n_mix = min(n_rest, max(0, int(round(n_rest * c.mix_bank)))) if c.mix_bank > 0.0 else 0
        n_prop = n_rest - n_mix
        if n_prop > 0:
            k_max = self.proposer.k_max
            zf = cur_z[:, None].expand(N, n_prop, D).reshape(N * n_prop, D)
            gf = cur_g[:, None].expand(N, n_prop, D).reshape(N * n_prop, D)
            if cyclic_k:
                base_k = torch.arange(n_prop, device=dev) % k_max
                k = base_k.repeat(N) + 1
                tag_parts.append(base_k.to(torch.long))
            else:
                k = torch.randint(1, k_max + 1, (N * n_prop,), device=dev)
                tag_parts.append(torch.full((n_prop,), k_max, device=dev, dtype=torch.long))
            use_guidance = (
                isinstance(self.proposer, FlowMatchingSubgoalHead)
                and c.guide_scale > 0.0
                and not c.score.startswith('commanded')
            )
            diff_cost = not hasattr(self.cost, 'graph')

            def _guide_energy(cz, cc, cg):
                return self._guide_energy(cz, cc, cg, diff_cost)

            if isinstance(self.proposer, FlowMatchingSubgoalHead):
                if use_guidance:
                    cp = self.proposer.sample_guided(
                        zf, gf, k, _guide_energy,
                        guide_scale=c.guide_scale, guide_every=c.guide_every,
                        guide_clip=c.guide_clip,
                        steps=c.flow_steps or None, temp=c.flow_temp or None,
                    )
                else:
                    cp = self.proposer.sample(
                        zf, gf, k, steps=c.flow_steps or None, temp=c.flow_temp or None,
                    )
            else:
                cp = self.proposer(zf, gf, k)
            if c.snap > 0:
                cp = snap_to(cp, nodes, c.snap)
            if c.min_hop_dist > 0.0:
                dist_goal = torch.linalg.norm(gf - zf, dim=-1)
                for _retry in range(3):
                    too_short = (torch.linalg.norm(cp - zf, dim=-1) < c.min_hop_dist) & (dist_goal >= c.min_hop_dist)
                    if not too_short.any():
                        break
                    kr = torch.randint(1, k_max + 1, (int(too_short.sum()),), device=dev)
                    if isinstance(self.proposer, FlowMatchingSubgoalHead):
                        rep = self.proposer.sample(
                            zf[too_short], gf[too_short], kr,
                            steps=c.flow_steps or None, temp=c.flow_temp or None,
                        )
                    else:
                        rep = self.proposer(zf[too_short], gf[too_short], kr)
                    if c.snap > 0:
                        rep = snap_to(rep, nodes, c.snap)
                    cp[too_short] = rep
            parts.append(cp.view(N, n_prop, D))
        if n_mix > 0:
            parts.append(self._local_support(cur_z, cur_g, nodes, n_mix))
            m_tag = self.proposer.k_max if self.proposer is not None else 0
            tag_parts.append(torch.full((n_mix,), m_tag, device=dev, dtype=torch.long))
        return torch.cat(parts, dim=1), torch.cat(tag_parts, dim=0)

    @torch.no_grad()
    def plan_tree(self, z, g, prev=None, prev_mask=None):
        """Multi-hop option-space tree search with exact Bellman / softmin expectimax backup."""
        c = self.cfg
        B, D = z.shape
        fanout = [int(x) for x in c.beam_tree_fanout.split(',') if x.strip()] if c.beam_tree_fanout else [max(1, c.beam_width)] * max(1, c.n_hops)
        K = len(fanout)
        M0 = max(fanout[0], c.beam_root) if c.beam_root > 0 else fanout[0]
        total_leaves = fanout[0]
        for m in fanout[1:]:
            total_leaves *= max(1, m)
        max_b = max(1, 16384 // max(1, max(M0, total_leaves)))
        if B > max_b:
            chunks = [
                self.plan_tree(
                    z[i:i + max_b], g[i:i + max_b],
                    None if prev is None else prev[i:i + max_b],
                    None if prev_mask is None else prev_mask[i:i + max_b],
                )
                for i in range(0, B, max_b)
            ]
            return torch.cat([ch[0] for ch in chunks], 0), {k: torch.cat([ch[1][k] for ch in chunks], 0) for k in chunks[0][1]}

        nodes = self._beam_prep(z)
        prev_total = prev_pred = still_prev = None
        if prev is not None and (c.replan_hyst > 0.0 or c.beam_softmin <= 0.0):
            valid_prev = torch.ones(B, dtype=torch.bool, device=z.device) if prev_mask is None else prev_mask
            if valid_prev.any():
                pc, pp = self.evaluate(z, g, prev[:, None])
                prev_total = torch.where(valid_prev, pc[:, 0], float('inf'))
                prev_pred = pp
                still_prev = valid_prev.clone()

        nodes_z = z[:, None]
        run = torch.zeros(B, 1, device=z.device)
        levels = []
        for d in range(K):
            m = M0 if d == 0 else max(1, fanout[d])
            N_prev = nodes_z.size(1)
            zf = nodes_z.reshape(B * N_prev, D)
            gf = g[:, None].expand(B, N_prev, D).reshape(B * N_prev, D)
            prev_first = prev[:, 0] if (d == 0 and prev is not None and m >= 2) else None
            include_goal = (d == 0) or (m >= 4)
            ck, k_idx = self._beam_candidates(zf, gf, m, cyclic_k=(d == 0), nodes=nodes,
                                              prev_first=prev_first, include_goal=include_goal)
            ck_flat = ck.reshape(B * N_prev * m, D)
            z_exp = zf[:, None].expand(B * N_prev, m, D).reshape(B * N_prev * m, D)
            g_exp = gf[:, None].expand(B * N_prev, m, D).reshape(B * N_prev * m, D)
            run_exp = run.reshape(B * N_prev, 1).expand(B * N_prev, m).reshape(B * N_prev * m)
            out = self._query_om(z_exp, ck_flat)
            self.om_rows += len(ck_flat)
            new_run, stop_cost, new_z, p = self._step_score(z_exp, ck_flat, out, g_exp, run_exp)
            N_d = N_prev * m
            cmd_b = ck.view(B, N_d, D)
            land_b = new_z.view(B, N_d, D)
            tau_b = out['tau'].view(B, N_d)
            p_b = p.view(B, N_d)
            stop_b = stop_cost.view(B, N_d)
            run_b = new_run.view(B, N_d)
            if d == 0 and M0 > fanout[0]:
                keep_w = fanout[0]
                if c.beam_k_strat and self.proposer is not None:
                    top_idx = self._select_k_stratified(stop_b, k_idx, keep_w, self.proposer.k_max)
                else:
                    top_idx = self._select_beam(stop_b, land_b, keep_w, c.beam_div)
                cmd_b = cmd_b.gather(1, top_idx[..., None].expand(-1, -1, D))
                land_b = land_b.gather(1, top_idx[..., None].expand(-1, -1, D))
                tau_b = tau_b.gather(1, top_idx)
                p_b = p_b.gather(1, top_idx)
                stop_b = stop_b.gather(1, top_idx)
                run_b = run_b.gather(1, top_idx)
                N_d = keep_w
            levels.append({'cmd': cmd_b, 'land': land_b, 'tau': tau_b, 'p': p_b, 'stop': stop_b})
            nodes_z = land_b
            run = run_b

        V = levels[-1]['stop']
        best_cmds = levels[-1]['cmd'].unsqueeze(2)
        best_lands = levels[-1]['land'].unsqueeze(2)
        best_taus = levels[-1]['tau'].unsqueeze(2)
        best_ps = levels[-1]['p'].unsqueeze(2)
        best_k_rel = torch.zeros_like(V, dtype=torch.long)

        for d in range(K - 2, -1, -1):
            lv = levels[d]
            m_next = max(1, fanout[d + 1])
            N_d = lv['stop'].size(1)
            Vc = V.view(B, N_d, m_next)
            v_min, ch_idx = Vc.min(dim=-1)
            if c.beam_softmin > 0.0 and m_next > 1:
                V_cont = v_min - (torch.logsumexp(-c.beam_softmin * (Vc - v_min[..., None]), dim=-1) - math.log(m_next)) / c.beam_softmin
            else:
                V_cont = v_min
            stop_here = lv['stop'] <= V_cont
            V = torch.where(stop_here, lv['stop'], V_cont)
            rem = K - 1 - d
            sel_cmds = best_cmds.view(B, N_d, m_next, rem, D).gather(2, ch_idx[..., None, None, None].expand(-1, -1, 1, rem, D)).squeeze(2)
            sel_lands = best_lands.view(B, N_d, m_next, rem, D).gather(2, ch_idx[..., None, None, None].expand(-1, -1, 1, rem, D)).squeeze(2)
            sel_taus = best_taus.view(B, N_d, m_next, rem).gather(2, ch_idx[..., None, None].expand(-1, -1, 1, rem)).squeeze(2)
            sel_ps = best_ps.view(B, N_d, m_next, rem).gather(2, ch_idx[..., None, None].expand(-1, -1, 1, rem)).squeeze(2)
            sel_k = best_k_rel.view(B, N_d, m_next).gather(2, ch_idx[..., None]).squeeze(2)
            pad_cmd = torch.where(stop_here[..., None, None], g[:, None, None, :].expand(B, N_d, rem, D), sel_cmds)
            best_cmds = torch.cat([lv['cmd'].unsqueeze(2), pad_cmd], dim=2)
            best_lands = torch.cat([lv['land'].unsqueeze(2), sel_lands], dim=2)
            best_taus = torch.cat([lv['tau'].unsqueeze(2), sel_taus], dim=2)
            best_ps = torch.cat([lv['p'].unsqueeze(2), sel_ps], dim=2)
            best_k_rel = torch.where(stop_here, torch.zeros_like(sel_k), sel_k + 1)

        root_v, r_idx = V.min(dim=1)
        ar = torch.arange(B, device=z.device)
        out_cmds, out_lands, out_taus, out_ps, out_k = best_cmds[ar, r_idx], best_lands[ar, r_idx], best_taus[ar, r_idx], best_ps[ar, r_idx], best_k_rel[ar, r_idx]
        if still_prev is not None:
            keep_prev = still_prev & ~(root_v < (prev_total - c.replan_hyst))
            if keep_prev.any():
                kp = keep_prev[:, None]
                n_copy = min(K, prev.size(1))
                p_cmd = g[:, None].expand(B, K, D).clone()
                p_land = g[:, None].expand(B, K, D).clone()
                p_tau = z.new_zeros(B, K)
                p_p = z.new_zeros(B, K)
                p_cmd[:, :n_copy] = prev[:, :n_copy]
                p_land[:, :n_copy] = prev_pred['landing'][:, 0, :n_copy]
                p_tau[:, :n_copy] = prev_pred['tau'][:, 0, :n_copy]
                p_p[:, :n_copy] = prev_pred['p'][:, 0, :n_copy]
                out_cmds = torch.where(kp[:, :, None], p_cmd, out_cmds)
                out_lands = torch.where(kp[:, :, None], p_land, out_lands)
                out_taus = torch.where(kp, p_tau, out_taus)
                out_ps = torch.where(kp, p_p, out_ps)
                out_k = torch.where(keep_prev, prev_pred['k_best'][:, 0].clamp(max=K - 1), out_k)
        return out_cmds, {'tau': out_taus, 'p': out_ps, 'landing': out_lands, 'k_best': out_k}

    @torch.no_grad()
    def plan_verify(self, z, g, prev=None, prev_mask=None):
        """Two-stage Shoot-and-Verify: full-horizon root discovery followed by multi-rollout consensus."""
        c = self.cfg
        B, D = z.shape
        K = max(1, c.n_hops)
        S = max(1, c.beam_root if c.beam_root > 0 else c.samples * c.iters)
        W_ver = min(S, max(1, c.verify_roots))
        M_ver = max(1, c.verify_rollouts)
        max_b = max(1, 16384 // max(1, max(S, W_ver * M_ver)))
        if B > max_b:
            chunks = [
                self.plan_verify(
                    z[i:i + max_b], g[i:i + max_b],
                    None if prev is None else prev[i:i + max_b],
                    None if prev_mask is None else prev_mask[i:i + max_b],
                )
                for i in range(0, B, max_b)
            ]
            return torch.cat([ch[0] for ch in chunks], 0), {k: torch.cat([ch[1][k] for ch in chunks], 0) for k in chunks[0][1]}

        nodes = self._beam_prep(z)
        prev_total = prev_pred = still_prev = None
        if prev is not None and (c.replan_hyst > 0.0 or (M_ver == 1)):
            valid_prev = torch.ones(B, dtype=torch.bool, device=z.device) if prev_mask is None else prev_mask
            if valid_prev.any():
                pc, pp = self.evaluate(z, g, prev[:, None])
                prev_total = torch.where(valid_prev, pc[:, 0], float('inf'))
                prev_pred = pp
                still_prev = valid_prev.clone()

        # Stage 1: S single-pass K-hop rollouts (no greedy depth-0 pruning).
        prev_first = prev[:, 0] if prev is not None else None
        ck0, _ = self._beam_candidates(z, g, S, cyclic_k=True, nodes=nodes,
                                       prev_first=prev_first, include_goal=True)
        zk = z.repeat_interleave(S, 0)
        gg = g.repeat_interleave(S, 0)
        run = torch.zeros(B * S, device=z.device)
        best = torch.full((B * S,), float('inf'), device=z.device)
        k_best = torch.zeros(B * S, dtype=torch.long, device=z.device)
        direct = torch.zeros(B, S, dtype=torch.bool, device=z.device)
        direct[:, 0] = not c.score.startswith('commanded')
        non_direct = ~direct.flatten()

        cmds_s1, lands_s1, taus_s1, ps_s1 = [], [], [], []
        run0_b = stop0_b = land0_b = None
        for d in range(K):
            if d == 0:
                ck = ck0.reshape(B * S, D)
            else:
                ck = gg.clone()
                if non_direct.any():
                    ck[non_direct] = self._beam_candidates(
                        zk[non_direct], gg[non_direct], 1, cyclic_k=False, nodes=nodes, include_goal=False,
                    )[0][:, 0]
            out = self._query_om(zk, ck)
            self.om_rows += len(ck)
            run, total, zk, p = self._step_score(zk, ck, out, gg, run)
            k_best = torch.where(total < best, torch.full_like(k_best, d), k_best)
            best = torch.minimum(best, total)
            cmds_s1.append(ck.view(B, S, D))
            lands_s1.append(zk.view(B, S, D))
            taus_s1.append(out['tau'].view(B, S))
            ps_s1.append(p.view(B, S))
            if d == 0:
                run0_b = run.view(B, S).clone()
                stop0_b = total.view(B, S).clone()
                land0_b = zk.view(B, S, D).clone()

        s1_best = best.view(B, S)
        s1_cmds = torch.stack(cmds_s1, 2)
        s1_lands = torch.stack(lands_s1, 2)
        s1_taus = torch.stack(taus_s1, 2)
        s1_ps = torch.stack(ps_s1, 2)
        s1_kbest = k_best.view(B, S)

        top_r = self._select_beam(s1_best, land0_b, W_ver, c.beam_div)
        M2 = M_ver - 1
        if M2 > 0 and K > 1:
            z_r = land0_b.gather(1, top_r[..., None].expand(-1, -1, D))
            run_r = run0_b.gather(1, top_r)
            stop0_r = stop0_b.gather(1, top_r)
            cmd0_r = s1_cmds[:, :, 0].gather(1, top_r[..., None].expand(-1, -1, D))
            tau0_r = s1_taus[:, :, 0].gather(1, top_r)
            p0_r = s1_ps[:, :, 0].gather(1, top_r)

            N2 = B * W_ver * M2
            zk2 = z_r.unsqueeze(2).expand(B, W_ver, M2, D).reshape(N2, D)
            gg2 = g[:, None, None, :].expand(B, W_ver, M2, D).reshape(N2, D)
            run2 = run_r.unsqueeze(2).expand(B, W_ver, M2).reshape(N2)
            best2 = stop0_r.unsqueeze(2).expand(B, W_ver, M2).reshape(N2).clone()
            k2 = torch.zeros(N2, dtype=torch.long, device=z.device)
            cmds2 = [cmd0_r.unsqueeze(2).expand(B, W_ver, M2, D).reshape(N2, D)]
            lands2 = [zk2.clone()]
            taus2 = [tau0_r.unsqueeze(2).expand(B, W_ver, M2).reshape(N2)]
            ps2 = [p0_r.unsqueeze(2).expand(B, W_ver, M2).reshape(N2)]

            for _d in range(1, K):
                ck2 = self._beam_candidates(zk2, gg2, 1, cyclic_k=False, nodes=nodes, include_goal=False)[0][:, 0]
                out2 = self._query_om(zk2, ck2)
                self.om_rows += len(ck2)
                run2, total2, zk2, p2 = self._step_score(zk2, ck2, out2, gg2, run2)
                k2 = torch.where(total2 < best2, torch.full_like(k2, _d), k2)
                best2 = torch.minimum(best2, total2)
                cmds2.append(ck2)
                lands2.append(zk2)
                taus2.append(out2['tau'])
                ps2.append(p2)

            all_scores = torch.cat([s1_best.gather(1, top_r).unsqueeze(-1), best2.view(B, W_ver, M2)], dim=-1)
            q = min(max(1, c.verify_topq), M_ver)
            root_score = all_scores.topk(q, dim=-1, largest=False).values.mean(dim=-1)
            win_score, win_loc = root_score.min(dim=1)
            ar = torch.arange(B, device=z.device)
            best_m = all_scores[ar, win_loc].argmin(dim=-1)

            all_cmds = torch.cat([s1_cmds.gather(1, top_r[..., None, None].expand(-1, -1, K, D)).unsqueeze(2),
                                  torch.stack(cmds2, 1).view(B, W_ver, M2, K, D)], dim=2)
            all_lands = torch.cat([s1_lands.gather(1, top_r[..., None, None].expand(-1, -1, K, D)).unsqueeze(2),
                                   torch.stack(lands2, 1).view(B, W_ver, M2, K, D)], dim=2)
            all_taus = torch.cat([s1_taus.gather(1, top_r[..., None].expand(-1, -1, K)).unsqueeze(2),
                                  torch.stack(taus2, 1).view(B, W_ver, M2, K)], dim=2)
            all_ps = torch.cat([s1_ps.gather(1, top_r[..., None].expand(-1, -1, K)).unsqueeze(2),
                                torch.stack(ps2, 1).view(B, W_ver, M2, K)], dim=2)
            all_k = torch.cat([s1_kbest.gather(1, top_r).unsqueeze(2), k2.view(B, W_ver, M2)], dim=2)

            out_cmds = all_cmds[ar, win_loc, best_m]
            out_lands = all_lands[ar, win_loc, best_m]
            out_taus = all_taus[ar, win_loc, best_m]
            out_ps = all_ps[ar, win_loc, best_m]
            out_k = all_k[ar, win_loc, best_m]
        else:
            ar = torch.arange(B, device=z.device)
            win_score, win_r = s1_best.min(dim=1)
            out_cmds = s1_cmds[ar, win_r]
            out_lands = s1_lands[ar, win_r]
            out_taus = s1_taus[ar, win_r]
            out_ps = s1_ps[ar, win_r]
            out_k = s1_kbest[ar, win_r]

        if still_prev is not None:
            keep_prev = still_prev & ~(win_score < (prev_total - c.replan_hyst))
            if keep_prev.any():
                kp = keep_prev[:, None]
                out_cmds = torch.where(kp[:, :, None], prev, out_cmds)
                out_lands = torch.where(kp[:, :, None], prev_pred['landing'][:, 0], out_lands)
                out_taus = torch.where(kp, prev_pred['tau'][:, 0], out_taus)
                out_ps = torch.where(kp, prev_pred['p'][:, 0], out_ps)
                out_k = torch.where(keep_prev, prev_pred['k_best'][:, 0], out_k)
        return out_cmds, {'tau': out_taus, 'p': out_ps, 'landing': out_lands, 'k_best': out_k}

    @torch.no_grad()
    def plan_beam(self, z, g, prev=None, prev_mask=None):
        """Multi-hop option-space beam search over FM and/or local stitching bank proposals.

        Expands M0 = max(M, beam_root) candidates at depth 0, then top-W diverse frontier states
        by M candidates per hop in single batched option-model passes. Optionally seeds depth 0
        with shifted previous-plan commands `prev` (B, K, D) and applies replanning hysteresis
        on entries where `prev_mask` is True.
        """
        c = self.cfg
        if c.verify_roots > 0:
            return self.plan_verify(z, g, prev=prev, prev_mask=prev_mask)
        if c.beam_tree_fanout:
            return self.plan_tree(z, g, prev=prev, prev_mask=prev_mask)
        B, D, K = z.size(0), z.size(1), c.n_hops
        W, M = max(1, c.beam_width), max(1, c.beam_branch)
        M0 = max(M, c.beam_root) if c.beam_root > 0 else M
        work_budget = W * M
        max_w = max(W, 4 * W) if c.beam_funnel else W
        max_b = max(1, 16384 // max(1, max(M0, max_w * M)))
        if B > max_b:
            chunks = [
                self.plan_beam(
                    z[i:i + max_b], g[i:i + max_b],
                    None if prev is None else prev[i:i + max_b],
                    None if prev_mask is None else prev_mask[i:i + max_b],
                )
                for i in range(0, B, max_b)
            ]
            cmds = torch.cat([ch[0] for ch in chunks], 0)
            pred = {k: torch.cat([ch[1][k] for ch in chunks], 0) for k in chunks[0][1]}
            return cmds, pred

        nodes = self._beam_prep(z)

        # Beam state: (B, cur_w, ...)
        cur_w = 1
        zk = z[:, None]  # (B, 1, D)
        run = torch.zeros(B, 1, device=z.device)
        cmds_hist = z.new_empty(B, 1, 0, D)
        lands_hist = z.new_empty(B, 1, 0, D)
        taus_hist = z.new_empty(B, 1, 0)
        ps_hist = z.new_empty(B, 1, 0)

        best_total = torch.full((B,), float('inf'), device=z.device)
        best_cmds = g[:, None].expand(B, K, D).clone()
        best_lands = g[:, None].expand(B, K, D).clone()
        best_taus = z.new_zeros(B, K)
        best_ps = z.new_zeros(B, K)
        best_k = torch.zeros(B, dtype=torch.long, device=z.device)

        # Evaluate shifted previous plan from the true closed-loop state `z` so warm-starting
        # keeps closed-loop safety while suppressing noisy replanning flip-flops.
        prev_total = prev_pred = still_prev = None
        if prev is not None:
            valid_prev = torch.ones(B, dtype=torch.bool, device=z.device) if prev_mask is None else prev_mask
            if valid_prev.any():
                prev_cost, prev_pred = self.evaluate(z, g, prev[:, None])
                prev_total = torch.where(valid_prev, prev_cost[:, 0], float('inf'))
                best_total = prev_total.clone()
                if valid_prev.all():
                    best_cmds = prev.clone()
                    best_lands = prev_pred['landing'][:, 0].clone()
                    best_taus = prev_pred['tau'][:, 0].clone()
                    best_ps = prev_pred['p'][:, 0].clone()
                    best_k = prev_pred['k_best'][:, 0].clone()
                else:
                    vm = valid_prev[:, None]
                    best_cmds = torch.where(vm[:, :, None], prev, best_cmds)
                    best_lands = torch.where(vm[:, :, None], prev_pred['landing'][:, 0], best_lands)
                    best_taus = torch.where(vm, prev_pred['tau'][:, 0], best_taus)
                    best_ps = torch.where(vm, prev_pred['p'][:, 0], best_ps)
                    best_k = torch.where(valid_prev, prev_pred['k_best'][:, 0], best_k)
                still_prev = valid_prev.clone()

        for d in range(K):
            branch_d = M0 if d == 0 else (max(2, work_budget // cur_w) if c.beam_funnel else M)
            zf = zk.reshape(B * cur_w, D)
            gf = g[:, None].expand(B, cur_w, D).reshape(B * cur_w, D)
            prev_first = prev[:, 0] if (d == 0 and prev is not None and branch_d >= 2) else None
            ck, k_idx = self._beam_candidates(zf, gf, branch_d, cyclic_k=(d == 0), nodes=nodes,
                                              prev_first=prev_first, include_goal=True)

            ck_flat = ck.reshape(B * cur_w * branch_d, D)
            z_exp = zf[:, None].expand(B * cur_w, branch_d, D).reshape(B * cur_w * branch_d, D)
            g_exp = gf[:, None].expand(B * cur_w, branch_d, D).reshape(B * cur_w * branch_d, D)
            run_exp = run.reshape(B * cur_w, 1).expand(B * cur_w, branch_d).reshape(B * cur_w * branch_d)

            out = self._query_om(z_exp, ck_flat)
            self.om_rows += B * cur_w * branch_d
            new_run, total, new_z, p = self._step_score(z_exp, ck_flat, out, g_exp, run_exp)

            C = cur_w * branch_d
            total_b = total.view(B, C)
            new_run_b = new_run.view(B, C)
            new_z_b = new_z.view(B, C, D)
            ck_b = ck.view(B, C, D)
            tau_b = out['tau'].view(B, C)
            p_b = p.view(B, C)

            # Parent index for each candidate c in 0..C-1 is c // branch_d
            parent_idx = torch.arange(C, device=z.device) // branch_d
            cmds_cand = torch.cat([cmds_hist[:, parent_idx], ck_b[:, :, None]], dim=2)  # (B, C, d+1, D)
            lands_cand = torch.cat([lands_hist[:, parent_idx], new_z_b[:, :, None]], dim=2)
            taus_cand = torch.cat([taus_hist[:, parent_idx], tau_b[:, :, None]], dim=2)
            ps_cand = torch.cat([ps_hist[:, parent_idx], p_b[:, :, None]], dim=2)

            cand_min, cand_idx = total_b.min(dim=1)
            if still_prev is not None:
                cur_margin = torch.where(still_prev, c.replan_hyst, 0.0)
                improved = cand_min < (best_total - cur_margin)
            else:
                improved = cand_min < best_total
            if improved.any():
                ii = torch.nonzero(improved).squeeze(-1)
                wi = cand_idx[ii]
                if still_prev is not None:
                    still_prev[ii] = False
                best_total[ii] = cand_min[ii]
                best_k[ii] = d
                best_cmds[ii, :d + 1] = cmds_cand[ii, wi]
                best_lands[ii, :d + 1] = lands_cand[ii, wi]
                best_taus[ii, :d + 1] = taus_cand[ii, wi]
                best_ps[ii, :d + 1] = ps_cand[ii, wi]
                if d + 1 < K:
                    best_cmds[ii, d + 1:] = g[ii, None, :]

            if d < K - 1:
                if c.beam_funnel:
                    target_w = max(W, 4 * W) if d == 0 else (max(W, 2 * W) if d == 1 else W)
                else:
                    target_w = W
                next_w = min(target_w, C)
                if d == 0 and c.beam_k_strat and self.proposer is not None:
                    top_idx = self._select_k_stratified(total_b, k_idx, next_w, self.proposer.k_max)
                else:
                    top_idx = self._select_beam(total_b, new_z_b, next_w, c.beam_div)  # (B, next_w)
                zk = new_z_b.gather(1, top_idx[..., None].expand(-1, -1, D))
                run = new_run_b.gather(1, top_idx)
                cmds_hist = cmds_cand.gather(1, top_idx[..., None, None].expand(-1, -1, d + 1, D))
                lands_hist = lands_cand.gather(1, top_idx[..., None, None].expand(-1, -1, d + 1, D))
                taus_hist = taus_cand.gather(1, top_idx[..., None].expand(-1, -1, d + 1))
                ps_hist = ps_cand.gather(1, top_idx[..., None].expand(-1, -1, d + 1))
                cur_w = next_w

        return best_cmds, {'tau': best_taus, 'p': best_ps, 'landing': best_lands, 'k_best': best_k}

    @torch.no_grad()
    def _search(self, z, g, demo=None, prev=None, prev_mask=None):
        c = self.cfg
        if c.search == 'restricted':
            return self.plan_restricted(z, g)
        if c.search == 'demo':
            return self.plan_demo(z, g, demo)
        if c.search == 'learned':
            return self.plan_learned(z, g)
        if c.search == 'beam':
            return self.plan_beam(z, g, prev=prev, prev_mask=prev_mask)
        if self.bank is None or self.std is None:
            raise ValueError(f'search={c.search!r} requires a latent bank')
        B, D, S, K = z.size(0), z.size(1), c.samples, c.n_hops
        sup = self._support(z, g)  # (B, m, D)
        m = sup.size(1)
        pick = torch.randint(m, (B, S, K), device=z.device)
        cmds = sup.gather(1, pick.view(B, S * K, 1).expand(-1, -1, D)).view(B, S, K, D)
        for it in range(c.iters):
            cost, pred = self.evaluate(z, g, cmds)
            top = cost.topk(c.elites, dim=1, largest=False).indices
            el = cmds.gather(1, top[..., None, None].expand(-1, -1, K, D))
            if it == c.iters - 1:
                break
            # refine around elites, keep some fresh support draws
            n_ref = S - c.elites
            src = el[:, torch.randint(c.elites, (n_ref,), device=z.device)]
            src = src + c.noise * self.std * torch.randn_like(src)
            n_fresh = n_ref // 4
            pick = torch.randint(m, (B, n_fresh, K), device=z.device)
            src[:, :n_fresh] = sup.gather(1, pick.view(B, -1, 1).expand(-1, -1, D)).view(B, n_fresh, K, D)
            cmds = torch.cat([el, src], 1)
        b = top[:, 0]
        ar = torch.arange(B, device=z.device)
        best_pred = {k: v[ar, b] for k, v in pred.items()}
        return cmds[ar, b], best_pred

    @torch.no_grad()
    def plan(self, z, g, demo=None, prev=None, prev_mask=None):
        c = self.cfg
        self.calls += 1
        B, K, D = z.size(0), c.n_hops, z.size(1)
        if (c.p_direct > 0.0 or c.goal_snap) and not c.score.startswith('commanded'):
            out = self._query_om(z, g)
            self.om_rows += B
            p = self._eff_p(out)
            direct = p >= c.p_direct if c.p_direct > 0.0 else torch.zeros(B, dtype=torch.bool, device=z.device)
            if c.goal_snap:
                direct = direct | ((z - g).norm(dim=-1) < c.eps)
            self.last_direct = direct
            self.direct_hops += int(direct.sum())
            if direct.any():
                cmds = g[:, None].expand(B, K, D).clone()
                pred = {
                    'tau': out['tau'][:, None].expand(B, K).clone(),
                    'p': p[:, None].expand(B, K).clone(),
                    'landing': out['landing'][:, None].expand(B, K, D).clone(),
                    'k_best': torch.zeros(B, dtype=torch.long, device=z.device),
                }
                if direct.all():
                    return cmds, pred
                sub_demo = None if demo is None else demo[~direct]
                sub_prev = None if prev is None else prev[~direct]
                sub_pm = None if prev_mask is None else prev_mask[~direct]
                sub_cmds, sub_pred = self._search(z[~direct], g[~direct], sub_demo, sub_prev, sub_pm)
                cmds[~direct] = sub_cmds
                for k in pred:
                    pred[k][~direct] = sub_pred[k]
                return cmds, pred
        else:
            self.last_direct = torch.zeros(B, dtype=torch.bool, device=z.device)
        return self._search(z, g, demo, prev, prev_mask)


class HierAgent:
    """Search over commands, certify the first one, execute it with pi,
    monitor, revise, and log every real hop."""

    def __init__(self, lowlevel, controller, option_model, planner: CommandPlanner,
                 fallback=None, uncertainty=None, proposal=None, pairs=None, route_pi=None):
        self.ll = lowlevel
        self.pi = controller
        self.om = option_model
        self.planner = planner
        self.cfg = planner.cfg
        self.fallback = fallback  # ModelCEMController seeded by pi, for tier 3
        self.uncertainty = uncertainty
        self.proposal = proposal  # CommandProposal to feed planner commands back
        self.pairs = pairs  # PairPool: (state, command) where the search went
        self.route_pi = route_pi  # upgraded controller for epistemic uncertainty routing

    def reset(self, B, device, oracle: torch.Tensor = None):
        self.B, self.dev = B, device
        self.demo = oracle  # (B, L, D) demo latents, the only commands under search='demo'
        f = lambda *s, **k: torch.zeros(*s, device=device, **k)
        self.active = f(B, dtype=torch.bool)
        self.cmd = self.pred_land = self.z_start = None
        self.pred_tau = f(B)
        self.pred_p = f(B)
        self.steps = f(B, dtype=torch.long)
        self.mode = f(B, dtype=torch.long)  # 0 pi, 1 fallback search
        # hops closed at the latest act() and which of those arrived (for evaluate --trace)
        self.last_closed = f(B, dtype=torch.bool)
        self.last_arrived = f(B, dtype=torch.bool)
        self.hops = []
        self.hop_preds = []  # (pred_p, pred_tau) per closed hop, for real calibration
        self.plan = None  # cfg.commit: the current plan's commands and predictions, per env
        self.plan_next = f(B, dtype=torch.long)
        self.plan_len = f(B, dtype=torch.long)
        self.prev_tail = None  # shifted previous-plan continuation for closed-loop MPC warm-starting
        self.has_prev = f(B, dtype=torch.bool)
        self.counts = {k: 0 for k in (
            'plans', 'hops', 'direct', 'committed', 'routed', 'tier_certified', 'tier_imagined', 'tier_search',
            'arrived', 'timeout', 'surprise', 'uncertain')}
        if oracle is not None:  # where along the demo each command sits, vs the previous one
            self.demo_j = torch.zeros(B, dtype=torch.long, device=device)
            self.counts.update(demo_back=0, demo_stay=0, demo_ahead=0, demo_frames_ahead=0)

    def _alloc(self, z):
        if self.cmd is None:
            self.cmd = torch.zeros_like(z)
            self.pred_land = torch.zeros_like(z)
            self.z_start = torch.zeros_like(z)

    def _close(self, rows, z, arrived):
        c = self.cfg
        if not rows.any():
            return
        self.counts['arrived'] += int((rows & arrived).sum())
        self.counts['timeout'] += int((rows & ~arrived).sum())
        err = (z - self.pred_land).norm(dim=-1)
        self.counts['surprise'] += int((rows & (err > c.surprise)).sum())
        if self.prev_tail is not None:
            # Drop warm-start continuation after timeouts or landing surprises so stalled
            # plans never carry forward under hysteresis.
            self.has_prev &= ~(rows & (~arrived | (err > c.surprise)))
        self.hops.append(Hops(
            self.z_start[rows].clone(), self.cmd[rows].clone(), z[rows].clone(),
            self.steps[rows].float(), arrived[rows].clone(),
            torch.zeros(int(rows.sum()), device=z.device),
        ))
        self.hop_preds.append(torch.stack([self.pred_p[rows], self.pred_tau[rows]], 1))
        self.active &= ~rows

    def _track_demo(self, idx, cmd):
        if self.demo is None:
            return
        j = (self.demo[idx] - cmd[:, None]).norm(dim=-1).argmin(1)
        step = j - self.demo_j[idx]
        self.counts['demo_back'] += int((step < 0).sum())
        self.counts['demo_stay'] += int((step == 0).sum())
        self.counts['demo_ahead'] += int((step > 0).sum())
        self.counts['demo_frames_ahead'] += int(step.clamp(min=0).sum())
        self.demo_j[idx] = j

    def _start(self, idx, z, cmd, landing, tau, p, mode):
        self.cmd[idx] = cmd
        self.pred_land[idx] = landing
        self.pred_tau[idx] = tau
        self.pred_p[idx] = p
        self.z_start[idx] = z[idx]
        self.steps[idx] = 0
        self.mode[idx] = mode
        self.active[idx] = True

    @torch.no_grad()
    def act(self, window, goal, done=None, **kwargs):
        c = self.cfg
        z = window.last
        self._alloc(z)
        if done is not None:
            done_t = torch.as_tensor(done, device=z.device, dtype=torch.bool)
            self.active &= ~done_t
        arrived = (z - self.cmd).norm(dim=-1) < c.eps
        if c.hop_timeout > 0:
            limit = torch.full_like(self.pred_tau, c.hop_timeout).long()
        elif c.hop_timeout == -1:
            limit = torch.ceil(self.pred_tau).long() + c.margin
        else:
            limit = torch.full_like(self.pred_tau, c.T_max).long()
        closed = self.active & (arrived | (self.steps >= limit))
        if done is not None:
            closed &= ~done_t
        self.last_closed, self.last_arrived = closed, closed & arrived
        self._close(closed, z, arrived)

        # cfg.commit: an arrived hop hands pi the plan's next command, no replanning
        if c.commit and self.plan is not None:
            nxt = closed & arrived & (self.plan_next < self.plan_len)
            if done is not None:
                nxt &= ~done_t
            if nxt.any():
                r = torch.nonzero(nxt).squeeze(-1)
                k = self.plan_next[r]
                self._start(r, z, self.plan['cmd'][r, k], self.plan['landing'][r, k],
                            self.plan['tau'][r, k], self.plan['p'][r, k], 0)
                self._track_demo(r, self.plan['cmd'][r, k])
                self.plan_next[r] += 1
                self.counts['committed'] += len(r)
                self.counts['hops'] += len(r)

        need = ~self.active
        if done is not None:
            need &= ~done_t
        if need.any():
            idx = torch.nonzero(need).squeeze(-1)
            prev_sub = prev_mask_sub = None
            if self.prev_tail is not None and c.search == 'beam':
                # Also drop warm-start near the goal so hysteresis never holds back terminal alignment.
                near_g = (z[idx] - goal[idx]).norm(dim=-1) < 1.5 * c.eps
                self.has_prev[idx] &= ~near_g
                if self.has_prev[idx].any():
                    prev_sub = self.prev_tail[idx]
                    prev_mask_sub = self.has_prev[idx]
            cmds, pred = self.planner.plan(z[idx], goal[idx],
                                           None if self.demo is None else self.demo[idx],
                                           prev=prev_sub, prev_mask=prev_mask_sub)
            self.counts['plans'] += 1
            self.counts['hops'] += len(idx)
            if c.search == 'beam':
                if self.prev_tail is None:
                    self.prev_tail = cmds.new_zeros(self.B, cmds.size(1), cmds.size(2))
                if cmds.size(1) > 1:
                    self.prev_tail[idx, :-1] = cmds[:, 1:]
                self.prev_tail[idx, -1] = goal[idx]
                self.has_prev[idx] = True
            if self.proposal is not None:
                self.proposal.add_planner_commands(cmds.flatten(0, 1))
            if self.pairs is not None:
                self.pairs.add(window.select(idx), cmds)
            if c.commit:
                if self.plan is None:
                    self.plan = {'cmd': cmds.new_zeros(self.B, *cmds.shape[1:]),
                                 'landing': cmds.new_zeros(self.B, *cmds.shape[1:]),
                                 'tau': cmds.new_zeros(self.B, cmds.size(1)),
                                 'p': cmds.new_zeros(self.B, cmds.size(1))}
                self.plan['cmd'][idx] = cmds
                for k in ('landing', 'tau', 'p'):
                    self.plan[k][idx] = pred[k]
                self.plan_len[idx] = pred['k_best'] + 1
                self.plan_next[idx] = 1
            cmd, p = cmds[:, 0], pred['p'][:, 0]
            direct = self.planner.last_direct
            if direct is not None:
                self.counts['direct'] += int(direct.sum())
            self._track_demo(idx, cmd)
            mode = torch.zeros(len(idx), dtype=torch.long, device=z.device)
            cert = p >= c.p_hi
            if direct is not None:
                cert = cert | direct
            mid = (p >= c.p_lo) & ~cert
            self.counts['tier_certified'] += int(cert.sum())
            if mid.any():
                w = window.select(idx[mid])
                _, _, ok, _ = imagine(self.ll, self.pi, w, cmd[mid], c.T_max, c.eps)
                self.counts['tier_imagined'] += int(ok.sum())
                mode[torch.nonzero(mid).squeeze(-1)[~ok]] = 1
            low = ~cert & ~mid
            mode[low] = 1
            if self.fallback is None:
                mode[:] = 0
            self.counts['tier_search'] += int((mode == 1).sum())
            if self.route_pi is not None and (c.route_unc > 0.0 or c.route_p > 0.0 or c.route_random > 0.0):
                routed = torch.zeros(len(idx), dtype=torch.bool, device=z.device)
                if c.route_random > 0.0:
                    routed = torch.rand(len(idx), device=z.device) < c.route_random
                else:
                    if c.route_p > 0.0:
                        routed = routed | (p < c.route_p)
                    if c.route_unc > 0.0:
                        u_out = self.planner._query_om(z[idx], cmd)
                        if 'unc' in u_out:
                            routed = routed | (u_out['unc'] > c.route_unc)
                routed = routed & (mode == 0)
                mode[routed] = 2
                self.counts['routed'] += int(routed.sum())
            self._start(idx, z, cmd, pred['landing'][:, 0], pred['tau'][:, 0], p, mode)

        a = torch.zeros(self.B, self.ll.action_dim, device=z.device)
        for m, ctrl in ((0, self.pi), (1, self.fallback), (2, self.route_pi)):
            if ctrl is None:
                continue
            rows = self.active & (self.mode == m)
            if rows.any():
                a[rows] = ctrl(window.select(rows), self.cmd[rows])
        if self.uncertainty is not None and c.u_max < float('inf'):
            u = self.uncertainty(z, a)
            spike = self.active & (u > c.u_max)
            self.counts['uncertain'] += int(spike.sum())
            self.active &= ~spike  # replan next block
        self.steps[self.active] += 1
        return a

    def real_hops(self) -> Hops | None:
        if not self.hops:
            return None
        out = self.hops[0]
        for h in self.hops[1:]:
            out = out.cat(h)
        return out

    def real_calibration(self) -> dict:
        """Predicted vs real success, duration, and epistemic uncertainty of executed hops."""
        from leom.metrics import auroc, reliability

        h = self.real_hops()
        if h is None:
            return {}
        pred = torch.cat(self.hop_preds)
        ok = h.success.bool()
        p = pred[:, 0].contiguous()
        row = {
            'real_hops': len(h),
            'real_hop_success': ok.float().mean().item(),
            'real_ece': reliability(p, ok)[0],
            'real_tau_mae': (pred[ok, 1] - h.tau[ok]).abs().mean().item() if ok.any() else float('nan'),
            'steps_per_hop': h.tau.mean().item(),
            'real_p_ok': p[ok].mean().item() if ok.any() else float('nan'),
            'real_p_fail': p[~ok].mean().item() if (~ok).any() else float('nan'),
            'real_fail_auroc': auroc(1.0 - p, ~ok),
        }
        params = list(self.om.parameters()) if hasattr(self.om, 'parameters') else []
        dev = params[0].device if params else h.z0.device
        uncs = []
        with torch.no_grad():
            for i in range(0, len(h), 4096):
                out = self.om(h.z0[i:i + 4096].to(dev), h.command[i:i + 4096].to(dev))
                if 'unc' in out:
                    uncs.append(out['unc'].cpu())
        if uncs:
            ok_cpu = ok.cpu()
            unc = torch.cat(uncs)
            row['real_unc_ok'] = unc[ok_cpu].mean().item() if ok_cpu.any() else float('nan')
            row['real_unc_fail'] = unc[~ok_cpu].mean().item() if (~ok_cpu).any() else float('nan')
            row['real_unc_auroc'] = auroc(unc, ~ok_cpu)
        return row


class FlatAgent:
    """A controller aimed straight at the goal: the amortized flat arm (pi)
    or flat search (ModelCEMController with a ladder cost)."""

    def __init__(self, controller):
        self.ctrl = controller

    def reset(self, B, device):
        self.counts = {}

    def act(self, window, goal, done=None, **kwargs):
        return self.ctrl(window, goal)


class OracleAgent:
    """Phase 0 ceiling: subgoals are the encoded true future frames of the
    demonstration, every `spacing` blocks, tracked by `controller`."""

    def __init__(self, controller, spacing: int, eps: float, margin: int = 2):
        self.ctrl, self.spacing, self.eps, self.margin = controller, spacing, eps, margin

    def reset(self, B, device, oracle: torch.Tensor = None):
        self.oracle = oracle  # (B, L, D) demo latents at block stride, goal last
        self.j = torch.full((B,), min(self.spacing, oracle.size(1) - 1), device=device)
        self.t = torch.zeros(B, dtype=torch.long, device=device)
        self.counts = {'arrived': 0, 'timeout': 0}  # how intermediate subgoals were left

    def act(self, window, goal, done=None, **kwargs):
        z = window.last
        ar = torch.arange(len(z), device=z.device)
        sub = self.oracle[ar, self.j]
        hit = (z - sub).norm(dim=-1) < self.eps
        adv = hit | (self.t >= self.spacing + self.margin)
        last = self.oracle.size(1) - 1
        live = self.j < last
        if done is not None:
            done_t = torch.as_tensor(done, device=z.device, dtype=torch.bool)
            live &= ~done_t
        self.counts['arrived'] += int((hit & live).sum())
        self.counts['timeout'] += int((adv & ~hit & live).sum())
        self.j = torch.where(adv, (self.j + self.spacing).clamp(max=last), self.j)
        self.t = torch.where(adv, torch.zeros_like(self.t), self.t + 1)
        return self.ctrl(window, self.oracle[ar, self.j])


class ProposerAgent:
    """Pure subgoal proposer baseline (HIQL / SAGE generator arm):
    queries SubgoalHead directly without option model scoring or candidate search."""

    def __init__(self, controller, proposer, k_step: int = 2, T_max: int = 8, eps: float = 8.8,
                 snap: int = 0, buffer=None):
        self.ctrl = controller
        self.proposer = proposer
        self.k_step = k_step
        self.T_max = T_max
        self.eps = eps
        self.snap = snap
        self.buffer = buffer

    def reset(self, B, device, **kw):
        self.B, self.dev = B, device
        self.cmd = None
        self.steps = torch.zeros(B, dtype=torch.long, device=device)
        self.active = torch.zeros(B, dtype=torch.bool, device=device)
        self.counts = {'proposals': 0, 'arrived': 0, 'timeout': 0}

    @torch.no_grad()
    def act(self, window, goal, done=None, **kwargs):
        z = window.last
        if self.cmd is None:
            self.cmd = torch.zeros_like(z)
        if done is not None:
            done_t = torch.as_tensor(done, device=z.device, dtype=torch.bool)
            self.active &= ~done_t
        arrived = (z - self.cmd).norm(dim=-1) < self.eps
        timeout = self.steps >= self.T_max
        closed = self.active & (arrived | timeout)
        if done is not None:
            closed &= ~done_t
        self.counts['arrived'] += int((closed & arrived).sum())
        self.counts['timeout'] += int((closed & timeout & ~arrived).sum())
        self.active &= ~closed

        need = ~self.active
        if done is not None:
            need &= ~done_t
        if need.any():
            idx = torch.nonzero(need).squeeze(-1)
            k = torch.full((len(idx),), self.k_step, dtype=torch.long, device=z.device)
            try:
                c_prop = self.proposer(z[idx], goal[idx], k)
            except TypeError:
                c_prop = self.proposer(z[idx], goal[idx])
            if self.snap > 0 and self.buffer is not None:
                c_prop = snap_to(c_prop, self.buffer.z, self.snap)
            self.cmd[idx] = c_prop
            self.steps[idx] = 0
            self.active[idx] = True
            self.counts['proposals'] += len(idx)

        a = self.ctrl(window, self.cmd)
        self.steps[self.active] += 1
        return a


@torch.no_grad()
def imagined_episodes(lowlevel, agent, buffer, n, steps, gen=None, goal_k=(10, 40),
                      return_traj: bool = False):
    """Run `agent` inside the frozen model from dataset windows toward
    dataset goals (a later frame of the same episode or a random frame), with
    no environment. The agent's PairPool / CommandProposal hooks record where
    its search went; returns the fraction that got within eps of the goal
    (or `(success_rate, traj_z, traj_unc)` when `return_traj=True`)."""
    rows = buffer.sample_rows(n, buffer.history, buffer.history - 1, gen)
    window, start = buffer.window(rows)
    k = torch.randint(goal_k[0], goal_k[1] + 1, (n,), generator=gen).to(rows.device)
    g_rows = buffer.future(start, k)
    rnd = torch.rand(n, generator=gen).to(rows.device) < 0.5
    g_rows = torch.where(rnd, buffer.random_rows(n, gen), g_rows)
    goal = buffer.z[g_rows]
    agent.reset(n, rows.device)
    done = torch.zeros(n, dtype=torch.bool, device=rows.device)
    traj_z = [window.last.clone()] if return_traj else None
    traj_u = [] if return_traj else None
    unc_fn = getattr(agent, 'uncertainty', None)
    for _ in range(steps):
        a = agent.act(window, goal)
        if return_traj:
            u = unc_fn(window.last, a) if unc_fn is not None else torch.zeros(n, device=rows.device)
            traj_u.append(u)
        window = lowlevel.step(window, a)
        if return_traj:
            traj_z.append(window.last.clone())
        done |= (window.last - goal).norm(dim=-1) < agent.cfg.eps
    rate = done.float().mean().item()
    if return_traj:
        return rate, torch.stack(traj_z, 1), torch.stack(traj_u, 1)
    return rate


@torch.no_grad()
def propose_candidates(proposer, window, goal, generator):
    """One anchor, fixed direct slot and seven exchangeable FM horizons."""
    if len(goal) != 1 or proposer.k_max < 7:
        raise ValueError('expected one anchor and at least seven horizons')
    k = torch.randperm(proposer.k_max, generator=generator, device=generator.device)[:7].to(goal.device) + 1
    proposed = proposer.sample(window.last.expand(7, -1), goal.expand(7, -1), k, gen=generator)
    return torch.cat((goal, proposed)), torch.cat((k.new_zeros(1), k))


@torch.no_grad()
def score_candidates(planner, window, goal, commands):
    """Score exactly the supplied one-hop pool, including duplicates."""
    return planner.evaluate(window.last, goal, commands[None, :, None, :])
