"""Run one preregistered PushT factorial arm, or print the matrix with --list."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import numpy as np
import torch

from leom.common import pick_device, seed_all
from leom.controller import HeadController
from leom.collect_branches import sha
from scripts.phase1_check import rows
from leom.data import read_manifest
from leom.evaluate import eval_starts
from leom.factorial import FactorialAgent, FactorialPolicy, coefficients, matrix, summaries
from leom.lowlevel import load_lewm
from leom.planner import CommandPlanner, PlannerConfig
from leom.tasks import TASKS
from leom.train_heads import load_heads
from leom.train_option import load_option
from leom.train_subgoal import load_subgoal


def paired_world(swm):
    class PairedWorld(swm.World):
        def reset(self, seed=None, options=None):
            seeds = [0] * self.num_envs if seed is None else [int(x) for x in seed]
            return super().reset(seed=seeds, options=options)

    return PairedWorld


def audit_folds(fit, anchors, episodes):
    ids = [str(x['episode']) for x in anchors]
    if len(set(ids)) != len(ids) or len(ids) != 200:
        raise ValueError('geometry requires 200 distinct source episodes')
    folds = np.random.default_rng(409).permutation(len(ids)) % 5
    expected = dict(zip(ids, folds.tolist()))
    if expected != fit['folds']:
        raise ValueError('geometry folds differ from the original fit')
    return dict(
        coefficients=fit['coefficients'],
        fold_by_lane=[expected.get(str(ep), -1) for ep in episodes],
        external_rule='-1 is the average of five fits excluding this unseen episode',
        coefficient_order=['outside', 'inside'],
    )


def main():
    from scripts import phase2, phase3
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list', action='store_true')
    mode.add_argument('--arm', type=int)
    mode.add_argument('--fit-cross', action='store_true')
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--phase2', action='store_true')
    phase.add_argument('--phase3', action='store_true')
    parser.add_argument('--split-manifest', default='splits/pusht-v1.json')
    parser.add_argument('--plan-seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    arms = phase2.batch() if args.phase2 else [('', a) for a in matrix()]
    runs = phase3.batch()
    if args.phase3:
        for original, name, changes in [('cross_single', 'cross_zero', dict(weight=0.)),
                                         ('full_k5', 'raw_k5', dict(transform='raw'))]:
            base = next(r for r in runs if r.name == original)
            runs.append(replace(base, name=name, **changes))
    if args.fit_cross and not args.phase3:
        parser.error('--fit-cross requires --phase3')
    if args.phase3:
        arms = [('cross' if r.cross else 'nominal', r.arm) for r in runs]
    if args.list:
        for j, (group, arm) in enumerate(arms):
            if args.phase3:
                print(j, runs[j].name, arm.tag, runs[j].rows, 'rows/search')
            else:
                print(j, group, arm.tag)
        return
    import stable_worldmodel as swm

    seed_all(0)
    if args.fit_cross:
        args.arm = next(i for i,r in enumerate(runs) if r.name == 'cross_ensemble_cal')
    if not 0 <= args.arm < len(arms):
        parser.error('invalid arm')
    group, arm = arms[args.arm]
    run = runs[args.arm] if args.phase3 else None
    out = args.output or Path('phase3' if run else ('phase2' if group else 'phase1/stage1'))
    cross = group in ('cross', 'stitched')
    if group == 'stitched':
        subgoal = 'phase2/cross.pt'
    task = TASKS['pusht']
    manifest = read_manifest(args.split_manifest, split_seed=0, dataset_id=task['dataset'])
    cohort = json.loads(Path('phase1/cohort/run.json').read_text())
    if manifest['split_sha256'] != cohort['preflight']['split_sha256']:
        raise ValueError('split mismatch')
    dataset = swm.data.load_dataset(task['dataset'])
    dev = pick_device('cuda')
    fit = Path('results/phase1/geometry-folds.json')
    geometry = json.loads(fit.read_text())
    goal_episodes = goal_starts = None
    if cross:
        dataset, (episodes, starts, goal_episodes, goal_starts) = phase2.cross_data(
            dataset, manifest, geometry, n=1000 if run else 500)
    else:
        episodes, starts = eval_starts(dataset, 1000, 150, 0, manifest=manifest)
        archive = json.loads(Path('phase1/eval/adapted/pusht/episodes/hier_adapted_s0.json').read_text())
        if episodes != archive['episodes'] or starts != archive['starts']:
            raise ValueError('ordered evaluation pairs changed')
    data = [episodes, starts, goal_episodes, goal_starts]
    if run and cross:
        phase3.check_cross(data)
    if run:
        phase3.checked_pool(data, manifest, cross)
    metadata = audit_folds(geometry, rows(Path('phase1/cohort/anchors.jsonl')), episodes)
    coeff = coefficients(geometry, episodes, dev)
    if group != 'stitched':
        subgoal = cohort['proposer']
    source = {'ens_land': 'ens', 'ens_cost': 'ens', 'cal': 'matched', 'lcb': 'ens'}.get(arm.model, arm.model)
    reference = {
        'adapted': cohort['options']['adapted'],
        'ens': 'phase1/models/ens.pt',
        'matched': 'phase1/models/matched.pt',
        'proposer': None,
    }[source]
    paths = [subgoal, cohort['flow_heads'], cohort['latents']] + (
        [reference] if reference else []
    )
    swap = arm.model in ('ens_land', 'ens_cost') or args.fit_cross
    if swap:
        paths.append('phase1/models/matched.pt')
    hashes = {p: sha(p) for p in paths}
    for p, v in hashes.items():
        if p in cohort['hashes'] and cohort['hashes'][p] != v:
            raise ValueError(f'checkpoint changed: {p}')
    for model in (['ens', 'matched'] if swap else [source] if source in ('matched', 'ens') else []):
        markers = Path('phase1/cohort/exports', model)
        marker = next(markers.glob('*/*/complete.json'))
        if json.loads(marker.read_text())['checkpoint_sha256'] != hashes[f'phase1/models/{model}.pt']:
            raise ValueError('checkpoint differs from Phase 1 export')
    cache = torch.load(cohort['latents'], map_location='cpu', weights_only=False)
    ll = load_lewm(task['lewm'], 5, dev)
    heads = load_heads(cohort['flow_heads'], dev)[0]
    ctrl = HeadController(heads['controller'], ll, 8, 12.0)
    proposer = load_subgoal(subgoal, dev)
    if proposer.k_max != 8:
        raise ValueError('expected k_max=8')
    option = load_option(reference, dev)[0] if reference else None
    calibration = {}
    if source == 'ens':
        calibration = {k: float(getattr(option, k)) for k in ('logit_scale','logit_bias','unc_alpha')}
    if args.fit_cross:
        models = dict(ens=option.eval(), matched=load_option('phase1/models/matched.pt', dev)[0].eval())
        result = phase3.fit_both(models, cohort['latents'], manifest, dev, ll, ctrl, data, hashes)
        out.mkdir(exist_ok=True, parents=True)
        with (out/'cross_fit.json').open('x') as f:
            json.dump(result, f, allow_nan=False)
        return
    if run and run.transform != 'raw':
        option, calibration = phase3.apply(run, option, dev, data, manifest, hashes, out)
    if swap:
        single = load_option('phase1/models/matched.pt', dev)[0]
        option = phase2.Swap(option, single) if arm.model == 'ens_land' else phase2.Swap(single, option)
    if arm.model == 'cal':
        before = ll.calls
        option, calibration = phase2.calibrate(option.eval(), cohort['latents'], manifest, dev, ll, ctrl, episodes)
        ll.calls = before
    if option is not None:
        option.eval().requires_grad_(False)
    cfg = PlannerConfig(
        search='learned',
        n_hops=arm.depth,
        samples=arm.width,
        iters=1,
        T_max=8,
        eps=10.21,
        p_direct=0.0,
        goal_snap=True,
        min_hop_dist=5.0,
        w_fail=run.weight if run else 5.0,
        w_tau=1.0,
        p_lcb=float(arm.model == 'lcb'),
        w_dist=4.0,
    )
    planner = CommandPlanner(option, heads['hilbert'], None, cfg, proposer=proposer)
    if arm.terminal == 'retrieve':
        planner.retrieve = phase2.retrieval(cohort['latents'], manifest, dev)
    keys = list(zip(episodes, starts, goal_episodes, goal_starts)) if cross else list(zip(episodes, starts))
    if args.plan_seed:
        keys = [(*key, 'plan', args.plan_seed) for key in keys]
    agent = FactorialAgent(arm, planner, ctrl, keys, coeff,
                           mode=(run.mode or "observe") if run and arm.width > 1 else None, horizon=run.horizon if run else 8)
    policy = FactorialPolicy(ll, agent, cache['action_mean'], cache['action_std'], dev, trace=True)
    world = paired_world(swm)(
        task['env_name'], num_envs=len(episodes), image_shape=(224, 224), max_episode_steps=600
    )
    try:
        policy.set_world(world)
        world.set_policy(policy)
        res = world.evaluate(
            dataset=dataset,
            episodes_idx=list(range(len(episodes))) if cross else episodes,
            start_steps=[0]*len(episodes) if cross else starts,
            goal_offset=1 if cross else 150,
            eval_budget=300,
            callables=task['callables'],
            reset_mode='wait',
        )
        trace = policy.trace_arrays()
        hops = policy.finish(res['episode_successes'])
    finally:
        world.close()
    if run and planner.om_rows != run.rows * int((hops['slot'] >= 0).sum()):
        raise ValueError('unexpected option row count')
    output = out / group / (run.name if run else arm.tag)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'trace.npz', **trace, episodes=episodes, starts=starts)
    np.savez_compressed(output / 'hops.npz', **hops)
    summary = dict(
        arm=asdict(arm), run=asdict(run) if run else None,
        plan_seed=args.plan_seed, gpu=torch.cuda.get_device_name(dev),
        group=group, goal_episodes=goal_episodes, goal_starts=goal_starts,
        calibration=calibration, subgoal=subgoal,
        cfg=dict(asdict(cfg), u_max=None, score=arm.terminal),
        geometry=metadata,
        reference=reference,
        code={
            p: sha(p)
            for p in (
                'scripts/stage1.py',
                'scripts/phase2.py',
                'scripts/phase3.py',
                'leom/planner.py',
                'leom/factorial.py',
                'leom/controller.py',
                'leom/heads.py',
            )
        },
        hashes=hashes,
        geometry_sha256=sha(fit),
        split_sha256=manifest['split_sha256'],
        episodes=episodes,
        starts=starts,
        episode_successes=np.asarray(res['episode_successes'], int).tolist(),
        metrics=list(summaries(trace)),
        predictor_rows=ll.calls,
        option_rows=planner.om_rows,
    )
    (output / 'episodes.json').write_text(json.dumps(summary, allow_nan=False))
    print(arm.tag, res['success_rate'], flush=True)


if __name__ == '__main__':
    main()
