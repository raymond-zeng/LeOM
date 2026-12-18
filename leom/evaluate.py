"""Closed-loop evaluation in stable-worldmodel environments.

    uv run python -m leom.evaluate --task pusht --method hier \
        --latents latents/pusht.pt --heads runs/pusht/heads.pt \
        --option runs/pusht/option.pt --goal-offset 100 --budget 200

Methods (one agent interface, see planner.py):
  hier    ours: command search scored on predicted landings, certified hops
  pi      the controller aimed straight at the goal (amortized flat arm)
  cem     flat CEM in the world model toward the goal, ladder terminal cost
  oracle  Phase 0 ceiling: true future latents as subgoals every --spacing blocks
  hops    single-hop probe: pi commanded --goal-offset steps ahead with budget
          offset + margin blocks; with --option, reports the option model's
          calibration against simulator resets (Phase 2 measure)

Episodes start from dataset states, goal = the state --goal-offset env steps
later (LeWM's protocol). Perturbations: --action-noise (fraction of action
std, every step) and --displace T:M (PushT: block moved M units at step T).
Results append to results/<task>/eval.csv; executed hops can be saved for
real-hop fine-tuning with --save-hops.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from leom.data import add_split_args, resolve_split, read_manifest, verify_population
from leom.common import CSVLog, fmt, pick_device, results_dir, seed_all
from leom.controller import HeadController, HomingFinisher, ModelCEMController, Weakened, make_controller
from leom.data import LatentBuffer, episode_split
from leom.distance import make_cost
from leom.heads import ResidualOptionWrapper
from leom.lowlevel import Window, load_lewm
from leom.planner import CommandPlanner, FlatAgent, HierAgent, OracleAgent, ProposerAgent, PlannerConfig
from leom.stage2 import finetune_on_real_hops
from leom.tasks import TASKS
from leom.train_heads import load_heads
from leom.train_odom import load_odom
from leom.train_option import load_option
from leom.train_subgoal import load_subgoal


def make_fallback(lowlevel, pi, controller='head', no_fallback=False, strong=False):
    """The hierarchy's tier-3 search and what to call it in the results row.

    A weakened pi stands for a weak actuator, so the search acts through the
    same handicap: it is seeded by the un-weakened pi and filters every action
    it rolls out or returns, once. `strong` restores the old behaviour, where
    only pi was weakened and the search undid the handicap on the hops it took
    over."""
    if no_fallback:
        return None, 'none'
    kw = dict(horizon=3, samples=64, iters=3)
    if isinstance(pi, Weakened) and not strong:
        seed = None if controller == 'cem' else pi.base
        return ModelCEMController(lowlevel, proposal=seed, act_filter=pi.apply, **kw), 'handicapped'
    seed = None if controller == 'cem' else pi
    return ModelCEMController(lowlevel, proposal=seed, **kw), 'unhandicapped' if isinstance(pi, Weakened) else 'search'


def _maybe_weaken(ctrl, args, buf):
    if ctrl is not None and (args.weak_cap is not None or args.weak_disable or args.weak_aniso_scale < 1.0):
        dims = [int(d) for d in args.weak_disable.split(',') if d]
        return Weakened(ctrl, buf.frameskip, buf.action.size(1), args.weak_cap, dims,
                        buf.action_mean, buf.action_std,
                        aniso_dim=args.weak_aniso_dim, aniso_scale=args.weak_aniso_scale,
                        aniso_sign=args.weak_aniso_sign)
    return ctrl


class LatentPolicy:
    """stable-worldmodel policy: encodes frames, keeps the predictor window,
    asks the agent for one action block every `frameskip` env steps and
    replays it in raw units."""

    type = 'leom'

    def __init__(self, lowlevel, agent, action_mean, action_std, device,
                 reset_kw=None, action_noise=0.0, displace=None, seed=0,
                 finetune=None, trace=False, finisher=None):
        self.ll, self.agent, self.dev = lowlevel, agent, device
        self.mean, self.std = action_mean.cpu().numpy(), action_std.cpu().numpy()
        self.fs = lowlevel.frameskip
        self.reset_kw = reset_kw or {}
        self.action_noise = action_noise
        self.displace = displace
        self.rng = np.random.default_rng(seed)
        self.finetune = finetune
        self.finisher = finisher  # HomingFinisher: overrides the agent's block near the goal
        self.homing = None  # (n,) rows the finisher took over this block
        self.homing_blocks = 0
        self.trace = {} if trace else None  # --trace: per-block, per-env lists, see _record
        self.encoded = 0
        self.env = None

    def set_env(self, env):
        self.env = env
        self.n = env.num_envs
        self.window = None
        self.t = 0
        self.done = np.zeros(self.n, dtype=bool)

    def set_world(self, world):
        self.world = world

    def _encode(self, pix):
        self.encoded += len(pix)
        return self.ll.encode(np.ascontiguousarray(pix))

    def get_action(self, info, **kw):
        n, a_dim = self.n, len(self.mean)
        if hasattr(self, 'world') and self.world is not None:
            term = getattr(self.world, 'terminateds', None)
            if term is not None:
                self.done = self.done | np.asarray(term, dtype=bool)
        if self.window is None:
            self.window = Window.single(self._encode(info['pixels'][:, -1]), self.ll.action_dim)
            self.z_first = self.window.last
            self.goal = self._encode(info['goal'][:, -1])
            self.agent.reset(n, self.dev, **self.reset_kw)
        elif self.t % self.fs == 0:
            z = self._encode(info['pixels'][:, -1])
            self.window = self.window.push(self.block, z, self.ll.history_size)
        if self.t % self.fs == 0:
            with torch.no_grad():
                self.block = self.agent.act(self.window, self.goal, done=self.done)
                if self.finisher is not None:
                    self.block, self.homing = self.finisher(self.window, self.goal, self.block)
                    self.homing_blocks += int((self.homing.cpu() & ~torch.as_tensor(self.done)).sum())
            if self.trace is not None:
                self._record()
            raw = self.block.view(n, self.fs, a_dim).cpu().numpy() * self.std + self.mean
            self.raw = raw
            if self.finetune is not None:
                self.finetune(self.agent)
        a = self.raw[:, self.t % self.fs].copy()
        if self.action_noise:
            a += self.action_noise * self.std * self.rng.standard_normal(a.shape)
        if self.displace and self.t == self.displace[0]:
            displace_pusht(self.env, self.displace[1], self.rng)
        self.t += 1
        return a.astype(np.float32).reshape(self.env.action_space.shape)


    def _record(self):
        """One row per action block, one column per env, taken right after the
        agent chose the block: where the episode is (latent and, on PushT, true
        state error to the goal) and what the hierarchy was doing."""
        z, ag = self.window.last, self.agent
        raw = self.block.view(self.n, self.fs, -1).cpu() * torch.as_tensor(self.std) + torch.as_tensor(self.mean)
        row = {'d_goal': (z - self.goal).norm(dim=-1), 'done': torch.as_tensor(self.done.copy()),
               'cmd': raw.sum(1)}  # the block's summed raw actions (PushT: the agent displacement commanded)
        if self.homing is not None:
            row['homing'] = self.homing
        if isinstance(ag, HierAgent):
            row.update(
                d_cmd=(z - ag.cmd).norm(dim=-1), d_cmd_goal=(ag.cmd - self.goal).norm(dim=-1),
                new_hop=ag.active & (ag.steps == 1),  # a command issued this block
                closed=ag.last_closed, arrived=ag.last_arrived,  # how the previous hop ended
                pred_p=ag.pred_p, pred_tau=ag.pred_tau, mode=ag.mode)
        elif isinstance(ag, OracleAgent):
            row['oracle_j'] = ag.j
        err = pusht_state_error(self.env)
        if err is not None:
            row.update({k: torch.as_tensor(v) for k, v in err.items()})
        for k, v in row.items():
            self.trace.setdefault(k, []).append(v.detach().cpu().clone())

    def trace_arrays(self):
        """(blocks, envs) arrays of everything _record collected."""
        return {k: torch.stack(v).numpy() for k, v in (self.trace or {}).items()}


def pusht_state_error(envpool):
    """True-state error to the goal per env, split the way PushT's success test
    is (eval_state: agent+block position error < 20 and block angle error < pi/9).
    None for envs without PushT's state layout."""
    out = {'err_pos': [], 'err_agent': [], 'err_block': [], 'err_angle': []}
    for e in getattr(envpool, 'envs', ()):
        u = e.unwrapped
        goal = getattr(u, 'goal_state', None)
        if goal is None or not hasattr(u, '_get_obs') or not hasattr(u, 'block'):
            return None
        d = np.asarray(goal, dtype=np.float64)[:5] - u._get_obs()[:5]
        ang = abs(d[4]) % (2 * np.pi)
        out['err_pos'].append(np.linalg.norm(d[:4]))
        out['err_agent'].append(np.linalg.norm(d[:2]))
        out['err_block'].append(np.linalg.norm(d[2:4]))
        out['err_angle'].append(min(ang, 2 * np.pi - ang))
    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()} if out['err_pos'] else None


def displace_pusht(envpool, magnitude, rng):
    for e in envpool.envs:
        u = e.unwrapped
        st = u._get_obs()
        ang = rng.uniform(0, 2 * np.pi)
        st[2:4] += magnitude * np.array([np.cos(ang), np.sin(ang)])
        u._set_state(st)


def eval_starts(dataset, n, goal_offset, seed, split='val', val_frac=0.05, frac=1.0, *, split_seed=0, manifest=None):
    """Sample start states strictly from held-out validation episodes (default),
    or across all episodes if split='all'."""
    names = set(dataset.column_names) | set(getattr(dataset, '_schema_names', ()))
    col = 'episode_idx' if 'episode_idx' in names else 'ep_idx'
    ep = np.asarray(dataset.get_col_data(col))
    step = np.asarray(dataset.get_col_data('step_idx'))
    ids, inv = np.unique(ep, return_inverse=True)
    if manifest is not None:
        m = read_manifest(manifest, frac=frac, val_frac=val_frac, split_seed=split_seed)
        verify_population(m, ep, step)
    length = np.zeros(len(ids), dtype=int)
    np.maximum.at(length, inv, step + 1)

    if split in ('val', 'train'):
        sp = episode_split(ids, frac=frac, val_frac=val_frac, seed=split_seed)
        target_ids = m[split+'_ids'] if manifest is not None else getattr(sp, split)
        in_split = np.isin(ep, list(target_ids))
        valid = np.nonzero(in_split & (step <= length[inv] - goal_offset - 1))[0]
    else:
        valid = np.nonzero(step <= length[inv] - goal_offset - 1)[0]

    rng = np.random.default_rng(seed)
    replace = len(valid) < n
    pick = rng.choice(len(valid), size=n, replace=replace)
    pick = np.sort(valid[pick])
    return ep[pick].tolist(), step[pick].tolist()


def cross_episode_pairs(dataset, n, seed, split='val', val_frac=0.05, frac=1.0, min_rem=1, *, split_seed=0, manifest=None):
    """Sample (init, goal) pairs from distinct episodes within the target split."""
    ep_init, step_init = eval_starts(dataset, n, min_rem, seed, split=split, val_frac=val_frac, frac=frac,
                                      split_seed=split_seed, manifest=manifest)
    names = set(dataset.column_names) | set(getattr(dataset, '_schema_names', ()))
    col = 'episode_idx' if 'episode_idx' in names else 'ep_idx'
    ep = np.asarray(dataset.get_col_data(col))
    step = np.asarray(dataset.get_col_data('step_idx'))
    ids, inv = np.unique(ep, return_inverse=True)
    length = np.zeros(len(ids), dtype=int)
    np.maximum.at(length, inv, step + 1)
    if split in ('val', 'train'):
        sp = episode_split(ids, frac=frac, val_frac=val_frac, seed=split_seed)
        target_ids = read_manifest(manifest)[split+'_ids'] if manifest is not None else getattr(sp, split)
        pool_mask = np.isin(ep, target_ids)
    else:
        pool_mask = np.ones(len(ep), dtype=bool)
    pool_idx = np.nonzero(pool_mask & (step <= length[inv] - min_rem - 1))[0]
    if len(np.unique(ep[pool_idx])) < 2:
        raise ValueError('Need at least 2 episodes in split for --cross-episode')

    rng = np.random.default_rng(seed + 1009)
    goal_ep, goal_step = [], []
    for ei in ep_init:
        cand = pool_idx[ep[pool_idx] != ei]
        pick = int(cand[rng.integers(len(cand))])
        goal_ep.append(int(ep[pick]))
        goal_step.append(int(step[pick]))
    return ep_init, step_init, goal_ep, goal_step


class CrossEpisodeDataset:
    """Thin dataset wrapper serving 2-frame [init, goal] chunks for World.evaluate."""

    def __init__(self, dataset, ep_init, step_init, ep_goal, step_goal, frameskip=1):
        self.dataset = dataset
        self.ep_init = np.asarray(ep_init, dtype=np.int64)
        self.step_init = np.asarray(step_init, dtype=np.int64)
        self.ep_goal = np.asarray(ep_goal, dtype=np.int64)
        self.step_goal = np.asarray(step_goal, dtype=np.int64)
        self.frameskip = int(frameskip)
        self.column_names = dataset.column_names

    def load_chunk(self, episodes_idx, start_steps, end_steps):
        idx = np.asarray(episodes_idx, dtype=np.int64)
        fs = self.frameskip
        inits = self.dataset.load_chunk(self.ep_init[idx], self.step_init[idx], self.step_init[idx] + fs)
        goals = self.dataset.load_chunk(self.ep_goal[idx], self.step_goal[idx], self.step_goal[idx] + fs)
        out = []
        for ic, gc in zip(inits, goals):
            merged = {}
            for k, v in ic.items():
                gv = gc[k]
                if isinstance(v, torch.Tensor):
                    merged[k] = torch.cat([v[:1], gv[:1]], dim=0)
                elif isinstance(v, np.ndarray):
                    merged[k] = np.concatenate([v[:1], gv[:1]], axis=0)
                else:
                    merged[k] = v
            out.append(merged)
        return out


@torch.no_grad()
def oracle_latents(lowlevel, dataset, episodes, starts, goal_offset):
    chunk = dataset.load_chunk(np.array(episodes), np.array(starts),
                               np.array(starts) + goal_offset + 1)
    out = []
    for c in chunk:
        pix = c['pixels'][::lowlevel.frameskip]
        if (len(c['pixels']) - 1) % lowlevel.frameskip:
            pix = torch.cat([torch.as_tensor(pix), torch.as_tensor(c['pixels'][-1:])])
        out.append(lowlevel.encode(pix))
    L = min(len(o) for o in out)
    return torch.stack([o[:L] for o in out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--method', default='hier', choices=('hier', 'pi', 'cem', 'oracle', 'hops', 'proposer'))
    ap.add_argument('--eval-split', default='val', choices=('val', 'train', 'all'),
                    help="eval episode split: 'val' (strictly held-out), 'train', or 'all'")
    ap.add_argument('--cross-episode', action='store_true',
                    help='sample each goal from a different episode in --eval-split than its start')
    ap.add_argument('--hop-timeout', type=int, default=0,
                    help="hop deadline in env steps (0: align with T_max; -1: ceil(pred_tau) + margin)")
    ap.add_argument('--lewm')
    ap.add_argument('--dataset')
    ap.add_argument('--latents', required=True, help='for action stats and the command bank')
    ap.add_argument('--frac', type=float, default=None,
                    help='data fraction the models were trained on; bank and NGC graph use the same episodes')
    ap.add_argument('--heads', help='train_heads checkpoint (pi, d_psi, hilbert)')
    ap.add_argument('--option', help='train_option checkpoint (or comma-separated ensemble)')
    ap.add_argument('--num-eval', type=int, default=50)
    ap.add_argument('--goal-offset', type=int, default=25, help='env steps')
    ap.add_argument('--budget', type=int, default=50, help='env steps')
    ap.add_argument('--seed', type=int, default=0)
    # planning
    # hilbert until d_H ranks reliably (PushT offset 100: 45% with hilbert vs 4% with dH)
    ap.add_argument('--cost', default='hilbert',
                    choices=('l2', 'qrl', 'hilbert', 'hilbert_linear', 'dH', 'dH_linear', 'ngc'))
    ap.add_argument('--score', default='landing', choices=('landing', 'commanded', 'commanded_wfail', 'progress'))
    ap.add_argument('--p-min', type=float, default=PlannerConfig.p_min,
                    help='reachability constraint for --score progress (0: unconstrained)')
    ap.add_argument('--search', default='unconstrained',
                    choices=('unconstrained', 'restricted', 'demo', 'learned', 'beam'),
                    help='restricted: commands from dataset continuations only (Phase 2 gate partner); '
                         "demo: only this episode's demonstration latents (diagnostic); "
                         'learned: open-loop proposals from --subgoal; '
                         'beam: multi-hop option-space beam search over --subgoal / local stitching bank')
    ap.add_argument('--beam-width', type=int, default=PlannerConfig.beam_width,
                    help='search=beam: number of frontier states kept per hop')
    ap.add_argument('--beam-branch', type=int, default=PlannerConfig.beam_branch,
                    help='search=beam: candidate subgoals expanded per frontier state')
    ap.add_argument('--beam-root', type=int, default=PlannerConfig.beam_root,
                    help='search=beam: depth-0 candidate fan-out before pruning to beam-width')
    ap.add_argument('--beam-div', type=float, default=PlannerConfig.beam_div,
                    help='search=beam: min latent separation between kept frontier landings (0: off)')
    ap.add_argument('--beam-k-strat', action='store_true', default=PlannerConfig.beam_k_strat,
                    help='search=beam: preserve balanced depth-0 frontier across proposer horizons k')
    ap.add_argument('--beam-funnel', action='store_true', default=PlannerConfig.beam_funnel,
                    help='search=beam: wide-to-narrow frontier (4W -> 2W -> W) at constant W*M work')
    ap.add_argument('--beam-softmin', type=float, default=PlannerConfig.beam_softmin,
                    help='search=beam: softmin Bellman backup inverse temperature (>0 for tree backup)')
    ap.add_argument('--beam-tree-fanout', default=PlannerConfig.beam_tree_fanout,
                    help='search=beam: comma-separated branching factors per depth for exact tree backup')
    ap.add_argument('--verify-roots', type=int, default=PlannerConfig.verify_roots,
                    help='search=beam: Stage-2 root verification count after full-K rollout (0: off)')
    ap.add_argument('--verify-rollouts', type=int, default=PlannerConfig.verify_rollouts,
                    help='search=beam: continuations evaluated per verified root')
    ap.add_argument('--verify-topq', type=int, default=PlannerConfig.verify_topq,
                    help='search=beam: score verified root by mean of its best topq continuations')
    ap.add_argument('--replan-hyst', type=float, default=PlannerConfig.replan_hyst,
                    help='search=beam: MPC hysteresis margin to keep shifted previous plan')
    ap.add_argument('--local-bank-k', type=int, default=PlannerConfig.local_bank_k,
                    help='search=beam: local reachable bank neighborhood size when mix-bank > 0')
    ap.add_argument('--bank-filter', default=PlannerConfig.bank_filter, choices=('l2', 'reach'),
                    help='bank support filtering: l2 (default) or reach (cost-reachability filter then progress)')
    ap.add_argument('--subgoal', help='train_subgoal checkpoint, for --search learned')
    ap.add_argument('--snap', type=int, default=PlannerConfig.snap,
                    help='learned: snap proposals to one of their n nearest bank latents (0: raw, no bank)')
    ap.add_argument('--mix-bank', type=float, default=PlannerConfig.mix_bank,
                    help='learned: fraction of candidate sequences sampled from support bank (0: proposer only)')
    ap.add_argument('--flow-steps', type=int, default=0,
                    help='override FlowMatchingSubgoalHead Euler steps (0: model default)')
    ap.add_argument('--flow-temp', type=float, default=0.0,
                    help='override FlowMatchingSubgoalHead sampling temp (0: model default)')
    ap.add_argument('--guide-scale', type=float, default=PlannerConfig.guide_scale,
                    help='option-guided flow sampling scale (0: off)')
    ap.add_argument('--guide-every', type=int, default=PlannerConfig.guide_every,
                    help='apply option guidance every N Euler steps')
    ap.add_argument('--guide-clip', type=float, default=PlannerConfig.guide_clip,
                    help='per-sample RMS clip for option guidance gradient')
    ap.add_argument('--goal-snap', action='store_true',
                    help='inside the arrival radius of the final goal, command the goal itself (no subgoal search)')
    ap.add_argument('--p-direct', type=float, default=PlannerConfig.p_direct,
                    help='direct-goal gate: command goal directly when om gives p >= p_direct (0: off)')
    ap.add_argument('--min-hop-dist', type=float, default=PlannerConfig.min_hop_dist,
                    help='reject/penalize candidate subgoals with ||c - z|| < min_hop_dist')
    ap.add_argument('--n-hops', type=int, default=PlannerConfig.n_hops)
    # plan score: sum_k (w_tau tau_k - w_fail log p_k) + w_dist cost(landing_k, goal)
    ap.add_argument('--w-tau', type=float, default=PlannerConfig.w_tau)
    ap.add_argument('--w-dist', type=float, default=PlannerConfig.w_dist)
    ap.add_argument('--w-fail', type=float, default=PlannerConfig.w_fail)
    ap.add_argument('--w-unc', type=float, default=PlannerConfig.w_unc,
                    help='epistemic uncertainty penalty on OptionEnsemble out[unc] (0: off)')
    ap.add_argument('--p-lcb', type=float, default=PlannerConfig.p_lcb,
                    help='lower confidence bound multiplier on OptionEnsemble out[unc_p] (0: off)')
    ap.add_argument('--om-samples', type=int, default=PlannerConfig.om_samples,
                    help='FlowOptionModel landing samples per candidate for dispersion & risk scoring')
    ap.add_argument('--cvar-alpha', type=float, default=PlannerConfig.cvar_alpha,
                    help='0: mean terminal cost; in (0, 1]: upper-tail CVaR alpha over om-samples')
    ap.add_argument('--route-mode', default='none', choices=('none', 'head+cem', 'cem', 'flow_m'),
                    help='controller to escalate uncertain/low-p hops to')
    ap.add_argument('--route-m', type=int, default=8,
                    help='FlowActionHead best-of-M samples when --route-mode flow_m')
    ap.add_argument('--route-unc', type=float, default=PlannerConfig.route_unc,
                    help='escalate hop to --route-mode controller when unc >= threshold (0: off)')
    ap.add_argument('--route-p', type=float, default=PlannerConfig.route_p,
                    help='escalate hop to --route-mode controller when p_succ < threshold (0: off)')
    ap.add_argument('--route-random', type=float, default=PlannerConfig.route_random,
                    help='control: randomly escalate hops with probability q (0: off)')
    ap.add_argument('--commit', action='store_true',
                    help="execute the plan's hops in order; replan only on timeout, uncertainty or the plan's end")
    ap.add_argument('--samples', type=int, default=256)
    # unconstrained candidate pool: bank latents scored per query, and the refinement noise
    # around elites (latent-std units; 0 keeps every command a dataset latent)
    ap.add_argument('--bank-sample', type=int, default=PlannerConfig.bank_sample)
    ap.add_argument('--noise', type=float, default=PlannerConfig.noise)
    ap.add_argument('--p-hi', type=float, default=0.8)
    ap.add_argument('--p-lo', type=float, default=0.4)
    ap.add_argument('--no-fallback', action='store_true', help='pi only, no tier-3 search')
    ap.add_argument('--weak-fallback', action='store_true',
                    help='accepted for old scripts; now the default: with a weakened pi the tier-3 search '
                         'acts through the same handicap')
    ap.add_argument('--strong-fallback', action='store_true',
                    help='controller swap: leave the tier-3 search un-handicapped while pi is weakened. Only to '
                         'reproduce rows from before this was fixed: the search then undoes the handicap on the '
                         'hops it takes over, which confounds any comparison of option models')
    ap.add_argument('--controller', default='head', choices=('head', 'cem', 'head+cem'),
                    help='low-level controller class pi: BC head, short-horizon CEM, or head-initialized CEM')
    ap.add_argument('--pi-samples', type=int, default=1,
                    help='FlowActionHead best-of-M 1-step world-model selection (1: single sample, >1: model-selected)')
    ap.add_argument('--pi-select-radius', type=float, default=0.0,
                    help='if > 0, apply --pi-samples selection only when ||command - z|| < radius (0: always)')
    ap.add_argument('--om-temp', type=float, default=None,
                    help='override FlowOptionModel sampling temperature at eval time (e.g. 0.0 for deterministic mean flow)')
    ap.add_argument('--cem-horizon', type=int, default=5)
    ap.add_argument('--cem-samples', type=int, default=300)
    ap.add_argument('--cem-iters', type=int, help="default: the task's (LeWM: 30 on PushT, 10 elsewhere)")
    ap.add_argument('--weak-cap', type=float, default=None, help='controller swap: weakened pi')
    ap.add_argument('--weak-disable', default='')
    ap.add_argument('--weak-aniso-dim', type=int, default=None, help='anisotropic controller swap: action dim to throttle')
    ap.add_argument('--weak-aniso-scale', type=float, default=1.0, help='anisotropic throttle factor (< 1.0)')
    ap.add_argument('--weak-aniso-sign', type=int, default=-1, help='direction to throttle (-1 for negative actions, +1 for positive)')
    ap.add_argument('--spacing', type=int, default=2, help='oracle subgoal spacing, blocks')
    ap.add_argument('--margin', type=int, default=2)
    ap.add_argument('--eps', type=float,
                    help="arrival radius in latent units (default: the option checkpoint's, else data.EPS_SCALE x median block gap)")
    # perturbations, fine-tuning, outputs
    ap.add_argument('--action-noise', type=float, default=0.0)
    ap.add_argument('--displace', help='T:M, PushT only')
    ap.add_argument('--online-finetune', type=int, default=0,
                    help='fine-tune the option model on real hops every N plans')
    ap.add_argument('--online-residual', action='store_true',
                    help='freeze base option model and learn only a zero-init residual delta online')
    ap.add_argument('--online-reg', type=float, default=1e-3,
                    help='L2 shrinkage weight on ResidualOptionWrapper deltas during online finetuning')
    ap.add_argument('--online-steps', type=int, default=50,
                    help='gradient steps per --online-finetune trigger')
    ap.add_argument('--online-lr', type=float, default=3e-4,
                    help='learning rate for online option-model finetuning')
    ap.add_argument('--save-hops')
    ap.add_argument('--plan-seed', type=int,
                    help="reseed the agent's random draws (proposals, search) just before the rollout; "
                         '--pair-seed controls window sampling independently')
    ap.add_argument('--odom', help='train_odom checkpoint: turns on the homing finisher (once the latent is '
                                   'within --finish-radius of the goal, move the agent the displacement it still owes)')
    ap.add_argument('--finish-radius', type=float,
                    help='latent radius around the goal inside which the finisher acts (default: eps)')
    ap.add_argument('--finish-check', default='none', choices=('none', 'model'),
                    help="model: home only where the frozen model predicts the homing block lands closer to "
                         "the goal than the agent's own block")
    ap.add_argument('--trace', action='store_true',
                    help='save a per-block, per-episode trace next to the episodes JSON (*.trace.npz)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--device', default='auto')
    add_split_args(ap)
    ap.add_argument('--pair-seed', type=int)
    args = ap.parse_args()
    split_kw = resolve_split(args, args.dataset or TASKS[args.task]['dataset'])

    if 'MUJOCO_GL' not in os.environ and torch.cuda.is_available():
        os.environ['MUJOCO_GL'] = 'egl'
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')  # headless pygame (PushT)
    import stable_worldmodel as swm

    seed_all(args.seed)
    dev = pick_device(args.device)
    task = TASKS[args.task]
    ll = load_lewm(args.lewm or task['lewm'], task['frameskip'], dev)
    # same episode subset (and seed) the heads / option model were trained on
    buf = LatentBuffer.load(args.latents, dev, 'train', **split_kw)
    heads = load_heads(args.heads, dev)[0] if args.heads else {}
    om = dH = ocfg = None
    if args.option:
        om, dH, ocfg = load_option(args.option, dev)
        if args.om_temp is not None:
            for m in getattr(om, 'members', [om]):
                if hasattr(m, 'temp'):
                    m.temp = args.om_temp
        heads['dH'] = dH
    needed_head = ('hilbert' if args.cost in ('hilbert', 'hilbert_linear')
                   else 'dH' if args.cost in ('dH', 'dH_linear') else args.cost)
    if (args.method in ('hier', 'cem')
            and args.cost in ('qrl', 'hilbert', 'hilbert_linear', 'dH', 'dH_linear')
            and needed_head not in heads):
        raise SystemExit(f'--cost {args.cost} needs its head: pass --heads (qrl, hilbert) or --option (dH)')
    eps = args.eps or (ocfg['eps'] if ocfg else buf.default_eps())
    if args.controller == 'head':
        pi = (HeadController(heads['controller'],
                             lowlevel=ll if args.pi_samples > 1 else None,
                             n_samples=args.pi_samples,
                             select_radius=args.pi_select_radius)
              if 'controller' in heads else None)
    else:
        pi = make_controller(
            args.controller, ll, heads.get('controller'),
            samples=args.cem_samples, iters=args.cem_iters or 2, horizon=args.cem_horizon,
        )
    pi = _maybe_weaken(pi, args, buf)
    cost_gamma = ocfg.get('dH_gamma', 0.99) if (args.cost == 'dH_linear' and ocfg) else 0.99
    cost = make_cost(args.cost, heads, buf, gamma=cost_gamma) if args.method in ('hier', 'cem') else None

    reset_kw, finetune, agent, bank = {}, None, None, None
    dataset = swm.data.load_dataset(args.dataset or task['dataset'])
    if args.pair_seed is None:
        args.pair_seed = args.seed
    if args.cross_episode:
        if args.method == 'oracle' or (args.method == 'hier' and args.search == 'demo'):
            raise SystemExit('--cross-episode is incompatible with --method oracle / --search demo')
        episodes, starts, goal_episodes, goal_starts = cross_episode_pairs(
            dataset, args.num_eval, args.pair_seed, split=args.eval_split,
            min_rem=ll.frameskip, **split_kw)
        eval_ds = CrossEpisodeDataset(dataset, episodes, starts, goal_episodes, goal_starts,
                                      frameskip=ll.frameskip)
        eval_eps, eval_starts_arg, eval_offset = list(range(len(episodes))), [0] * len(episodes), 1
    else:
        episodes, starts = eval_starts(dataset, args.num_eval, args.goal_offset, args.pair_seed,
                                       split=args.eval_split, **split_kw)
        goal_episodes, goal_starts = None, None
        eval_ds, eval_eps, eval_starts_arg, eval_offset = dataset, episodes, starts, args.goal_offset
    if args.method == 'hier':
        if args.online_finetune and args.online_residual:
            om = ResidualOptionWrapper(om).to(dev)
        cfg = PlannerConfig(n_hops=args.n_hops, samples=args.samples, score=args.score, p_min=args.p_min,
                            w_tau=args.w_tau, w_dist=args.w_dist, w_fail=args.w_fail,
                            w_unc=args.w_unc, p_lcb=args.p_lcb, commit=args.commit,
                            om_samples=args.om_samples, cvar_alpha=args.cvar_alpha,
                            route_unc=args.route_unc, route_p=args.route_p, route_random=args.route_random,
                            bank_sample=args.bank_sample, noise=args.noise, snap=args.snap,
                            mix_bank=args.mix_bank, beam_width=args.beam_width, beam_branch=args.beam_branch,
                            beam_root=args.beam_root, beam_div=args.beam_div,
                            beam_k_strat=args.beam_k_strat, beam_funnel=args.beam_funnel,
                            beam_softmin=args.beam_softmin, beam_tree_fanout=args.beam_tree_fanout,
                            verify_roots=args.verify_roots, verify_rollouts=args.verify_rollouts,
                            verify_topq=args.verify_topq,
                            replan_hyst=args.replan_hyst,
                            local_bank_k=args.local_bank_k, bank_filter=args.bank_filter,
                            flow_steps=args.flow_steps, flow_temp=args.flow_temp,
                            guide_scale=args.guide_scale, guide_every=args.guide_every, guide_clip=args.guide_clip,
                            p_direct=args.p_direct, goal_snap=args.goal_snap, min_hop_dist=args.min_hop_dist,
                            search=args.search, p_hi=args.p_hi, p_lo=args.p_lo,
                            T_max=ocfg['T_max'], eps=eps, margin=args.margin,
                            hop_timeout=args.hop_timeout,
                            u_max=ocfg.get('u_max', float('inf')))
        if args.search in ('learned', 'beam') and args.mix_bank < 1.0 and not args.subgoal:
            raise SystemExit(f'--search {args.search} needs --subgoal (train it with leom.train_subgoal)')
        proposer = load_subgoal(args.subgoal, dev) if args.subgoal else None
        need_bank = (args.search in ('unconstrained', 'restricted')
                     or (args.search in ('learned', 'beam') and (args.snap > 0 or args.mix_bank > 0.0))
                     or args.cost == 'ngc')
        bank = buf.z if need_bank else None
        planner = CommandPlanner(om, cost, bank, cfg, buffer=buf if need_bank else None, proposer=proposer,
                                 support_cost=make_cost('l2') if args.cost == 'ngc' else None)
        if (args.weak_fallback or args.strong_fallback) and not isinstance(pi, Weakened):
            raise SystemExit('--weak-fallback / --strong-fallback need a weakened pi (--weak-cap / --weak-disable / --weak-aniso-*)')
        if args.weak_fallback and args.strong_fallback:
            raise SystemExit('--weak-fallback and --strong-fallback are opposites')
        fallback, fallback_kind = make_fallback(ll, pi, args.controller, args.no_fallback, args.strong_fallback)
        route_pi = None
        if args.route_mode != 'none':
            if args.route_mode == 'flow_m':
                if 'controller' not in heads:
                    raise SystemExit('--route-mode flow_m needs --heads with a controller')
                route_pi = HeadController(heads['controller'], lowlevel=ll,
                                          n_samples=args.route_m, select_radius=0.0)
                if not args.strong_fallback:
                    route_pi = _maybe_weaken(route_pi, args, buf)
            else:
                if args.route_mode == 'head+cem' and 'controller' not in heads:
                    raise SystemExit('--route-mode head+cem needs --heads with a controller')
                extra = {'act_filter': pi.apply} if (isinstance(pi, Weakened) and not args.strong_fallback) else {}
                route_pi = make_controller(
                    args.route_mode, ll, heads.get('controller'),
                    samples=args.cem_samples, iters=args.cem_iters or 2, horizon=args.cem_horizon, **extra,
                )
        ens = heads.get('ensemble')
        agent = HierAgent(ll, pi, om, planner, fallback, route_pi=route_pi,
                          uncertainty=ens.disagreement if ens is not None else None)
        if args.search == 'demo':
            reset_kw = {'oracle': oracle_latents(ll, dataset, episodes, starts, args.goal_offset)}
        if args.online_finetune:
            params = [p for p in om.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=args.online_lr)
            seen = {'plans': 0}

            def finetune(ag):
                if ag.counts['plans'] - seen['plans'] >= args.online_finetune and ag.hops:
                    seen['plans'] = ag.counts['plans']
                    om.train()
                    with torch.enable_grad():
                        finetune_on_real_hops(om, opt, ag.real_hops(), steps=args.online_steps,
                                              batch=256, reg_l2=args.online_reg)
                    om.eval()
    elif args.method in ('proposer', 'proposer_only'):
        if not args.subgoal:
            raise SystemExit('--method proposer needs --subgoal (train it with leom.train_subgoal)')
        proposer = load_subgoal(args.subgoal, dev)
        if args.flow_steps and hasattr(proposer, 'n_steps'):
            proposer.n_steps = args.flow_steps
        if args.flow_temp and hasattr(proposer, 'temp'):
            proposer.temp = args.flow_temp
        agent = ProposerAgent(pi, proposer, T_max=ocfg['T_max'] if ocfg else 8,
                              eps=eps, snap=args.snap, buffer=buf if args.snap > 0 else None)
    elif args.method == 'pi':
        agent = FlatAgent(pi)
    elif args.method == 'cem':
        term = cost
        agent = FlatAgent(ModelCEMController(
            ll, horizon=args.cem_horizon, samples=args.cem_samples, elites=30,
            iters=args.cem_iters or task['cem_iters'], cost=lambda z, c: term(z, c)))
    elif args.method == 'oracle':
        agent = OracleAgent(pi, args.spacing, eps, args.margin)
        reset_kw = {'oracle': oracle_latents(ll, dataset, episodes, starts, args.goal_offset)}
    elif args.method == 'hops':
        agent = FlatAgent(pi)

    displace = tuple(float(x) for x in args.displace.split(':')) if args.displace else None
    if displace and task['displace'] != 'pusht':
        raise SystemExit('--displace is implemented for pusht only')
    finisher = None
    if args.odom:
        if isinstance(pi, Weakened):
            raise SystemExit('--odom with a weakened pi: the finisher would act around the handicap')
        odom, ock = load_odom(args.odom, dev)
        finisher = HomingFinisher(odom, buf.action_mean, buf.action_std, ll.frameskip,
                                  args.finish_radius or eps, ock['step_max'],
                                  lowlevel=ll if args.finish_check == 'model' else None)
    policy = LatentPolicy(ll, agent, buf.action_mean, buf.action_std, dev, reset_kw,
                          args.action_noise, (int(displace[0]), displace[1]) if displace else None,
                          args.seed, finetune, trace=args.trace, finisher=finisher)
    if task['env_name'] == 'leom/OGBAntMaze-v0':
        from leom.antmaze_env import register_antmaze
        register_antmaze()
    world = swm.World(task['env_name'], num_envs=args.num_eval,
                      image_shape=task.get('image_shape', (224, 224)),
                      max_episode_steps=2 * args.budget, **task['env_kwargs'])
    policy.set_world(world)
    world.set_policy(policy)

    if args.plan_seed is not None:
        torch.manual_seed(args.plan_seed)
    t0 = time.time()
    res = world.evaluate(dataset=eval_ds, episodes_idx=eval_eps, start_steps=eval_starts_arg,
                         goal_offset=eval_offset, eval_budget=args.budget,
                         callables=task['callables'])
    wall = time.time() - t0

    row = {
        'method': args.method, 'controller': args.controller, 'cost': args.cost if cost else '',
        'score': args.score,
        'goal_offset': args.goal_offset, 'budget': args.budget, 'num_eval': args.num_eval,
        'seed': args.seed, 'action_noise': args.action_noise, 'displace': args.displace or '',
        'option': args.option or '', 'tag': args.tag, 'frac': args.frac,
        'search': args.search if args.method == 'hier' else '',
        **({'n_hops_plan': args.n_hops, 'w_tau': args.w_tau, 'w_dist': args.w_dist, 'w_fail': args.w_fail,
            'w_unc': args.w_unc, 'p_lcb': args.p_lcb, 'bank_filter': args.bank_filter,
            'p_min': args.p_min, 'min_hop_dist': args.min_hop_dist, 'p_direct': args.p_direct,
            'goal_snap': int(args.goal_snap),
            'commit': int(args.commit), 'bank_sample': args.bank_sample, 'noise': args.noise,
            'subgoal': args.subgoal or '', 'snap': args.snap, 'mix_bank': args.mix_bank,
            'beam_width': args.beam_width if args.search == 'beam' else '',
            'beam_branch': args.beam_branch if args.search == 'beam' else '',
            'flow_steps': args.flow_steps, 'flow_temp': args.flow_temp,
            'guide_scale': args.guide_scale, 'guide_every': args.guide_every,
            'om_samples': args.om_samples, 'cvar_alpha': args.cvar_alpha,
            'route_mode': args.route_mode, 'route_unc': args.route_unc,
            'route_p': args.route_p, 'route_random': args.route_random,
            'online_residual': int(args.online_residual)}
           if args.method == 'hier' else {}),
        'success_rate': float(res['success_rate']), 'eval_wall_s': wall, 'eps': eps,
        'predictor_rows': ll.calls, 'predictor_flops': ll.flops, 'frames_encoded': policy.encoded,
        # test-time memory: dataset latents the planner keeps (command bank), NGC graph nodes
        'bank_rows': len(bank) if (args.method == 'hier' and bank is not None) else 0,
        'ngc_nodes': len(cost.nodes) if hasattr(cost, 'nodes') else 0,
        'eval_split': args.eval_split, 'pair_seed': args.pair_seed,
        'split_seed': args.split_seed, 'split_sha256': args.split_sha256 or '',
        'cross_episode': int(args.cross_episode),
    }
    if args.plan_seed is not None:
        row['plan_seed'] = args.plan_seed
    if isinstance(pi, Weakened):  # which handicap, and whether the tier-3 search shared it
        row['handicap'] = ' '.join(
            ([f'cap{args.weak_cap:g}'] if args.weak_cap is not None else [])
            + ([f'off{args.weak_disable}'] if args.weak_disable else [])
            + ([f'aniso{args.weak_aniso_dim}x{args.weak_aniso_scale:g}{"-" if args.weak_aniso_sign < 0 else "+"}']
               if args.weak_aniso_scale < 1.0 else []))
    if args.method == 'hier':
        row['fallback'] = fallback_kind
    if finisher is not None:
        row.update(odom=args.odom, finish_radius=finisher.radius, finish_check=args.finish_check,
                   homing_blocks=policy.homing_blocks)
    if isinstance(agent, (HierAgent, OracleAgent, ProposerAgent)):
        row.update({f'n_{k}': v for k, v in agent.counts.items()})
    if isinstance(agent, ProposerAgent):
        row['subgoal'] = args.subgoal or ''
        row['snap'] = args.snap
    if isinstance(agent, HierAgent):
        row['om_rows'] = agent.planner.om_rows
        row.update(agent.real_calibration())
        if args.save_hops and agent.real_hops() is not None:
            h = agent.real_hops()
            d = {k: getattr(h, k) for k in h.__dataclass_fields__}
            if hasattr(agent, 'hop_preds') and agent.hop_preds:
                preds = torch.cat(agent.hop_preds)
                d['pred_p'] = preds[:, 0]
                d['pred_tau'] = preds[:, 1]
            torch.save(d, args.save_hops)
    if args.method == 'hops' and om is not None:
        from leom.metrics import reliability

        with torch.no_grad():
            p = torch.sigmoid(om(policy.z_first, policy.goal)['p_logit'])
        y = torch.as_tensor(res['episode_successes'], device=p.device)
        row['sim_ece'] = reliability(p, y)[0]
        row['pred_success'] = p.mean().item()
    print(fmt(row))
    CSVLog(results_dir(args.task) / 'eval.csv').write(**row)
    out = results_dir(args.task) / 'episodes'
    out.mkdir(exist_ok=True)
    (out / f'{args.method}_{args.tag or "run"}_s{args.seed}.json').write_text(json.dumps({
        'row': row, 'episode_successes': np.asarray(res['episode_successes']).astype(int).tolist(),
        'episodes': episodes, 'starts': starts,
        **({'goal_episodes': goal_episodes, 'goal_starts': goal_starts}
           if goal_episodes is not None else {}),
    }, indent=1))
    if args.trace:
        np.savez_compressed(
            out / f'{args.method}_{args.tag or "run"}_s{args.seed}.trace.npz',
            success=np.asarray(res['episode_successes']).astype(bool),
            episodes=np.asarray(episodes), starts=np.asarray(starts),
            eps=eps, frameskip=ll.frameskip, **policy.trace_arrays())


if __name__ == '__main__':
    main()
