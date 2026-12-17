"""Evaluate LeOM agents on OGBench's official 5 evaluation tasks (e.g. visual-antmaze-medium-v0).

    python -m leom.eval_ogbench_tasks --env visual-antmaze-medium-v0 --task antmaze-medium \
        --lewm runs/antmaze_medium/lewm_s0 --latents latents/antmaze_medium.pt \
        --heads runs/antmaze_medium/heads_flow_pi_s0.pt --method hier \
        --option runs/antmaze_medium/option_flow_om_T16_s0.pt \
        --subgoal runs/antmaze_medium/subgoal_fm_k16_s0.pt --cost dH_linear \
        --om-temp 0.0 --goal-snap --episodes-per-task 30 --budget 1000

Uses the exact official OGBench gym env (task_id=1..5, info['goal'] rendered by OGBench)
so results are directly comparable to H-JEPA / OGBench baselines.
"""

import argparse
import sys
import time
import types

import gymnasium
import numpy as np
import ogbench  # noqa: F401 - registers visual-antmaze-* envs
import torch

from leom.common import CSVLog, pick_device, results_dir, seed_all
from leom.controller import HeadController
from leom.data import LatentBuffer
from leom.distance import make_cost
from leom.lowlevel import Window, load_lewm
from leom.planner import CommandPlanner, FlatAgent, HierAgent, PlannerConfig, ProposerAgent
from leom.tasks import TASKS
from leom.train_heads import load_heads
from leom.train_option import load_option
from leom.train_subgoal import load_subgoal


def build_agent(args, ll, buf, dev):
    heads = load_heads(args.heads, dev)[0] if args.heads else {}
    om = dH = ocfg = None
    if args.option:
        om, dH, ocfg = load_option(args.option, dev)
        if args.om_temp >= 0.0:
            for m in getattr(om, 'members', [om]):
                if hasattr(m, 'temp'):
                    m.temp = args.om_temp
        heads['dH'] = dH

    eps = args.eps or (ocfg['eps'] if ocfg else buf.default_eps())
    pi = HeadController(
        heads['controller'],
        lowlevel=ll if args.pi_samples > 1 else None,
        n_samples=args.pi_samples,
    )

    if args.method == 'pi':
        return FlatAgent(pi), eps
    if args.method == 'proposer':
        prop = load_subgoal(args.subgoal, dev)
        return ProposerAgent(pi, prop, T_max=ocfg['T_max'] if ocfg else 16, eps=eps, snap=0), eps
    if args.method == 'hier':
        cost_gamma = ocfg.get('dH_gamma', 0.99) if (args.cost == 'dH_linear' and ocfg) else 0.99
        cost = make_cost(args.cost, heads, buf, gamma=cost_gamma)
        cfg = PlannerConfig(
            n_hops=args.n_hops, samples=4096, score='landing',
            w_tau=args.w_tau, w_dist=args.w_dist, w_fail=args.w_fail,
            snap=0, mix_bank=0.0,
            p_direct=args.p_direct, goal_snap=args.goal_snap, min_hop_dist=args.min_hop_dist,
            search='learned',
            T_max=ocfg['T_max'], eps=eps,
            u_max=ocfg.get('u_max', float('inf')),
        )
        proposer = load_subgoal(args.subgoal, dev)
        planner = CommandPlanner(om, cost, None, cfg, proposer=proposer)
        ens = heads.get('ensemble')
        agent = HierAgent(
            ll, pi, om, planner, None,
            uncertainty=ens.disagreement if ens is not None else None,
        )
        return agent, eps
    raise ValueError(f'Unsupported method: {args.method}')


def run_task(envs, task_id, agent, ll, mean, std, budget, seed, dev):
    n = len(envs)
    fs = ll.frameskip
    a_dim = len(mean)
    obs_list, goal_list = [], []
    for i, env in enumerate(envs):
        obs, info = env.reset(
            seed=seed * 10000 + task_id * 1000 + i,
            options={'task_id': task_id},
        )
        obs_list.append(obs)
        goal_list.append(info['goal'])

    z0 = ll.encode(np.ascontiguousarray(np.stack(obs_list)))
    zg = ll.encode(np.ascontiguousarray(np.stack(goal_list)))
    window = Window.single(z0, ll.action_dim)
    agent.reset(n, dev)

    done = np.zeros(n, dtype=bool)
    success = np.zeros(n, dtype=bool)
    raw = None
    block = None

    for t in range(budget):
        if t > 0 and t % fs == 0:
            z = ll.encode(np.ascontiguousarray(np.stack(obs_list)))
            window = window.push(block, z, ll.history_size)
        if t % fs == 0:
            with torch.no_grad():
                block = agent.act(window, zg, done=done)
            raw = block.view(n, fs, a_dim).cpu().numpy() * std + mean

        acts = raw[:, t % fs].astype(np.float32)
        for i, env in enumerate(envs):
            if done[i]:
                continue
            obs, _rew, term, trunc, info = env.step(acts[i])
            obs_list[i] = obs
            if term or float(info.get('success', 0.0)) > 0.5:
                success[i] = True
                done[i] = True
            elif trunc:
                done[i] = True
        if done.all():
            break

    return success


def load_hjepa_trajs(path: str):
    for mod in ('sklearn', 'sklearn.preprocessing', 'sklearn.preprocessing._data'):
        if mod not in sys.modules:
            m = types.ModuleType(mod)
            class _Dummy:
                def __setstate__(self, st):
                    self.__dict__.update(st)
            m.StandardScaler = _Dummy
            sys.modules[mod] = m
    return torch.load(path, map_location='cpu', weights_only=False)['data']


def run_hjepa_trajs(envs, trajs, agent, ll, mean, std, budget, seed, dev):
    n = len(trajs)
    fs = ll.frameskip
    a_dim = len(mean)
    obs_list, goal_list = [], []
    for i, (env, ep) in enumerate(zip(envs, trajs)):
        env.reset(seed=seed * 1000 + i)
        u = env.unwrapped
        qpos = np.asarray(ep['qpos'][0], dtype=np.float64)
        qvel = np.asarray(ep['qvel'][0], dtype=np.float64)
        goal_xy = np.asarray(ep['goal_xy'][0], dtype=np.float64)
        u.set_goal(goal_xy=goal_xy)
        u.set_state(qpos, qvel)
        obs = u.get_ob()
        g_img = np.asarray(ep['goal'][0], dtype=np.uint8)
        if g_img.ndim == 3 and g_img.shape[0] == 3:
            g_img = np.transpose(g_img, (1, 2, 0))
        if i == 0:
            p_img = np.asarray(ep['pixels'][0], dtype=np.uint8)
            if p_img.ndim == 3 and p_img.shape[0] == 3:
                p_img = np.transpose(p_img, (1, 2, 0))
            mae = float(np.abs(obs.astype(np.float32) - p_img.astype(np.float32)).mean())
            print(f'[hjepa_eval] ep0 render vs hjepa pixels MAE={mae:.2f}/255', flush=True)
        obs_list.append(obs)
        goal_list.append(g_img)

    z0 = ll.encode(np.ascontiguousarray(np.stack(obs_list)))
    zg = ll.encode(np.ascontiguousarray(np.stack(goal_list)))
    window = Window.single(z0, ll.action_dim)
    agent.reset(n, dev)

    done = np.zeros(n, dtype=bool)
    success = np.zeros(n, dtype=bool)
    raw = None
    block = None

    for t in range(budget):
        if t > 0 and t % fs == 0:
            z = ll.encode(np.ascontiguousarray(np.stack(obs_list)))
            window = window.push(block, z, ll.history_size)
        if t % fs == 0:
            with torch.no_grad():
                block = agent.act(window, zg, done=done)
            raw = block.view(n, fs, a_dim).cpu().numpy() * std + mean

        acts = raw[:, t % fs].astype(np.float32)
        for i, env in enumerate(envs):
            if done[i]:
                continue
            obs, _rew, term, trunc, info = env.step(acts[i])
            obs_list[i] = obs
            if term or float(info.get('success', 0.0)) > 0.5:
                success[i] = True
                done[i] = True
            elif trunc:
                done[i] = True
        if done.all():
            break

    return success


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='visual-antmaze-medium-v0')
    ap.add_argument('--task', default='antmaze-medium', choices=sorted(TASKS))
    ap.add_argument('--lewm', required=True)
    ap.add_argument('--latents', required=True)
    ap.add_argument('--heads', required=True)
    ap.add_argument('--method', required=True, choices=('pi', 'proposer', 'hier'))
    ap.add_argument('--option', default='')
    ap.add_argument('--subgoal', default='')
    ap.add_argument('--cost', default='hilbert')
    ap.add_argument('--n-hops', type=int, default=5)
    ap.add_argument('--w-tau', type=float, default=1.0)
    ap.add_argument('--w-dist', type=float, default=4.0)
    ap.add_argument('--w-fail', type=float, default=5.0)
    ap.add_argument('--p-direct', type=float, default=0.0)
    ap.add_argument('--min-hop-dist', type=float, default=5.0)
    ap.add_argument('--goal-snap', action='store_true')
    ap.add_argument('--eps', type=float, default=0.0)
    ap.add_argument('--pi-samples', type=int, default=1)
    ap.add_argument('--om-temp', type=float, default=-1.0)
    ap.add_argument('--episodes-per-task', type=int, default=30)
    ap.add_argument('--budget', type=int, default=1000)
    ap.add_argument('--hjepa-trajs', default='', help='path to H-JEPA eval_trajs .pt file')
    ap.add_argument('--seeds', default='', help='comma-separated seeds for --hjepa-trajs (default: --seed)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    seed_all(args.seed)
    dev = pick_device(args.device)
    task = TASKS[args.task]
    ll = load_lewm(args.lewm, task['frameskip'], dev)
    buf = LatentBuffer.load(args.latents, dev, 'train', seed=args.seed)
    mean = buf.action_mean.cpu().numpy()
    std = buf.action_std.cpu().numpy()
    agent, eps = build_agent(args, ll, buf, dev)

    if args.hjepa_trajs:
        trajs = load_hjepa_trajs(args.hjepa_trajs)
        seeds = [int(s) for s in args.seeds.split(',') if s] if args.seeds else [args.seed]
        envs = [gymnasium.make(args.env, max_episode_steps=args.budget) for _ in range(len(trajs))]
        t0 = time.time()
        seed_rates = []
        for s in seeds:
            seed_all(s)
            succ = run_hjepa_trajs(envs, trajs, agent, ll, mean, std, args.budget, s, dev)
            rate = 100.0 * float(succ.mean())
            seed_rates.append(rate)
            print(f'[hjepa_eval {args.tag or args.method}] seed={s}: {rate:.1f}% ({int(succ.sum())}/{len(succ)})', flush=True)
        for env in envs:
            env.close()
        mean_r = float(np.mean(seed_rates))
        std_r = float(np.std(seed_rates))
        wall = time.time() - t0
        print(f'[hjepa_eval {args.tag or args.method}] MEAN={mean_r:.1f}% +- {std_r:.1f}% (n={len(trajs)}x{len(seeds)}) wall={wall:.1f}s', flush=True)
        CSVLog(results_dir(args.task) / 'hjepa_d3_eval.csv').write(
            env=args.env, trajs=args.hjepa_trajs, method=args.method,
            cost=args.cost if args.method == 'hier' else '',
            goal_snap=int(args.goal_snap), budget=args.budget, seeds=','.join(map(str, seeds)),
            eps=eps, tag=args.tag, mean_success=mean_r, std_success=std_r, wall_s=wall,
        )
        return

    envs = [gymnasium.make(args.env, max_episode_steps=args.budget) for _ in range(args.episodes_per_task)]
    t0 = time.time()
    per_task = {}
    all_succ = []
    for tid in range(1, 6):
        succ = run_task(envs, tid, agent, ll, mean, std, args.budget, args.seed, dev)
        rate = 100.0 * float(succ.mean())
        per_task[f'task{tid}'] = rate
        all_succ.append(succ)
        print(f'[ogbench5 {args.tag or args.method}] task{tid}: {rate:.1f}% ({int(succ.sum())}/{len(succ)})', flush=True)
    for env in envs:
        env.close()

    overall = 100.0 * float(np.concatenate(all_succ).mean())
    wall = time.time() - t0
    row = {
        'env': args.env, 'method': args.method, 'cost': args.cost if args.method == 'hier' else '',
        'goal_snap': int(args.goal_snap), 'episodes_per_task': args.episodes_per_task,
        'budget': args.budget, 'seed': args.seed, 'eps': eps, 'tag': args.tag,
        'overall': overall, **per_task, 'wall_s': wall,
    }
    print(f'[ogbench5 {args.tag or args.method}] OVERALL={overall:.1f}% wall={wall:.1f}s', flush=True)
    CSVLog(results_dir(args.task) / 'ogbench_5tasks.csv').write(**row)


if __name__ == '__main__':
    main()
