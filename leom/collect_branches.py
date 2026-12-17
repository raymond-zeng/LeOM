"""Collect one atomic PushT smoke shard per anchor."""

import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from leom.branch_replay import (
    Anchor,
    bodies,
    digest,
    execute_hop,
    make_env,
    precise,
    reset,
    separation,
    seed,
    verify_replay,
)
from leom.controller import HeadController
from leom.planner import propose_candidates


@dataclass
class Models:
    ll: object
    mse: object
    flow: object
    proposer: object
    mean: torch.Tensor
    std: torch.Tensor
    costs: dict
    options: dict


def json_file(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False) + '\n')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def validate_shard(path, run_id):
    marker = json.loads((path / 'complete.json').read_text())
    if marker['run_id'] != run_id or marker['anchor_id'] != path.name:
        raise ValueError('shard identity mismatch')
    for name, expected in marker['files'].items():
        if sha(path / name) != expected:
            raise ValueError(f'corrupt shard file {name}')


def save_costs(folder, models, z, goal, commands, endpoints, valid, eps):
    predicted = {}
    for name, model in models.options.items():
        from leom.heads import FlowOptionModel

        kw = {'n_samples': 4} if isinstance(model, FlowOptionModel) else {}
        out = model(z.expand_as(commands), commands, **kw)
        lands = out['landings']
        weights = out['mode_logits'].softmax(-1)
        predicted[name] = lands, weights
        fields = {}
        ensemble = len(getattr(model, 'models', [])) > 1
        for key, src in [('unc_land', 'unc'), ('unc_tau', 'unc_tau'), ('unc_p', 'unc_p')]:
            ok = ensemble and src in out
            fields[key] = out[src].cpu().numpy() if ok else np.zeros(8, np.float32)
            fields[key + '_valid'] = np.full(8, ok)
        ok = not ensemble and lands.size(1) > 1
        mu = (lands * weights[..., None]).sum(1)
        fields['unc_aleatoric'] = (
            ((lands - mu[:, None]).square().sum(-1) * weights).sum(1).sqrt().cpu().numpy()
        )
        fields['unc_aleatoric_valid'] = np.full(8, ok)
        (folder / 'predictions').mkdir(exist_ok=True)
        np.savez(
            folder / 'predictions' / f'{name}.npz',
            landing_samples=lands.cpu().numpy(),
            weights=weights.cpu().numpy(),
            tau_blocks=out['tau'].cpu().numpy(),
            p_arrive=out['p_logit'].sigmoid().cpu().numpy(),
            **fields,
        )
    delta = z - commands
    shift = delta * (eps / delta.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp_max(1)
    grid = z.new_tensor([0.25, 0.5, 0.75, 1.0])
    geometry = commands[None] + grid[:, None, None] * shift
    for key, cost in models.costs.items():
        dest = folder / 'costs' / key
        dest.mkdir(parents=True)

        def values(x):
            flat = x.reshape(-1, z.shape[-1])
            return cost(flat, goal.expand_as(flat)).reshape(x.shape[:-1])

        if endpoints is not None:
            actual = values(torch.as_tensor(endpoints, device=z.device)).cpu().numpy()
            actual[~valid] = np.nan
            np.savez(
                dest / 'actual.npz',
                start=values(z)[0].cpu().numpy(),
                command=values(commands).cpu().numpy(),
                lambdas=grid.cpu().numpy(),
                geometric=values(geometry).cpu().numpy(),
                actual_endpoint=actual,
                valid=valid,
            )
        for name, (lands, weights) in predicted.items():
            v = values(lands)
            ordered, idx = v.sort(descending=True)
            mass = weights.gather(1, idx)
            tail = (0.5 - (mass.cumsum(1) - mass)).clamp_min(0).minimum(mass)
            np.savez(
                dest / f'{name}.npz',
                sample_cost=v.cpu().numpy(),
                mean_endpoint=values((lands * weights[..., None]).sum(1)).cpu().numpy(),
                mean_cost=(v * weights).sum(1).cpu().numpy(),
                upper_tail_cost=(ordered * tail).sum(1).mul(2).cpu().numpy(),
            )


@torch.inference_mode()
def collect_anchor(
    root,
    anchor,
    models,
    run_id,
    *,
    eps=10.21,
    blocks=8,
    radius=12.0,
    reverse=False,
    hier_batch=0,
    reuse_mse=False,
    execution_seed=0,
    proposal_seed=0,
    continuation_seed=0,
):
    target = Path(root) / 'anchors' / anchor.key
    if target.exists():
        validate_shard(target, run_id)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    ll, mean, std = models.ll, models.mean, models.std
    start = time.perf_counter()
    w, report, state, frames, ref = verify_replay(anchor, ll, mean, std)
    goal = ll.encode(anchor.goal_rgb[None])
    pseed = seed(proposal_seed, anchor.key, 'pool')
    commands, k = propose_candidates(models.proposer, w, goal, torch.Generator().manual_seed(pseed))
    controllers = dict(
        mse=HeadController(models.mse),
        m1=HeadController(models.flow),
        m8=HeadController(models.flow, ll, 8, radius),
    )
    jobs = list(itertools.product(range(8), controllers, range(4)))
    n, d = len(jobs), goal.size(1)
    arrays = dict(
        landing=np.zeros((n, d), np.float32),
        valid=np.zeros(n, bool),
        bodies=np.zeros((n, 2, 6)),
        raw_actions=np.zeros((n, 5 * blocks, 2), np.float32),
        action_count=np.zeros(n, np.int32),
        normalized_blocks=np.zeros((n, blocks, 10), np.float32),
        full_blocks=np.zeros(n, np.int32),
        z_blocks=np.zeros((n, blocks, d), np.float32),
    )
    rows, continuations = [None] * n, [None] * n
    cached_mse = {}
    env = make_env()
    try:
        for i in reversed(range(n)) if reverse else range(n):
            slot, arm, draw = jobs[i]
            c = commands[slot : slot + 1]
            dist = float((w.last - c).norm())
            key = digest(run_id, anchor.key, slot, arm, draw)
            rng = seed(execution_seed, anchor.key, slot, 'mse' if arm == 'mse' else 'paired_flow', draw)
            reset(env, anchor)
            for a in anchor.prefix:
                _, _, hit, truncated, _ = env.step(a)
                if hit or truncated:
                    raise ValueError('prefix ended unexpectedly')
            if np.max(abs(bodies(env) - state)) >= 1e-6:
                raise ValueError('branch state mismatch')
            t = time.perf_counter()
            calls = ll.calls
            if reuse_mse and arm == 'mse' and slot in cached_mse:
                end, label, raw, norm, zs, expected = cached_mse[slot]
                row = dict(label, reused_mse=True)
                for j, action in enumerate(raw, 1):
                    _, _, hit, trunc, _ = env.step(action)
                    if bool(hit) != (row['first_hit_step'] == j) or bool(trunc) != (
                        row['truncated'] and j == len(raw)
                    ):
                        raise ValueError('MSE replay flag mismatch')
                if not np.max(abs(bodies(env) - expected)) < 1e-6:
                    raise ValueError('MSE replay mismatch')
            else:
                end, row, raw, norm, zs = execute_hop(
                    env,
                    ll,
                    controllers[arm],
                    w,
                    c,
                    mean,
                    std,
                    eps=eps,
                    blocks=blocks,
                    remaining=anchor.remaining,
                    rng=rng,
                )
                row['reused_mse'] = False
                if reuse_mse and arm == 'mse':
                    cached_mse[slot] = (end, dict(row), raw, norm, zs, bodies(env))
            row.update(
                branch_id=key,
                row=i,
                candidate=slot,
                controller=arm,
                draw=draw,
                execution_seed=rng,
                start_command_norm=dist,
                started_inside_eps=dist < eps,
                predictor_rows=ll.calls - calls,
                elapsed_ms=1000 * (time.perf_counter() - t),
            )
            rows[i] = row
            arrays['bodies'][i] = bodies(env)
            for label, body in [('start', state), ('end', arrays['bodies'][i])]:
                delta = body[:, :2].flatten() - anchor.goal[:4]
                row['err_pos_' + label] = float(np.linalg.norm(delta))
                row['err_agent_' + label] = float(np.linalg.norm(delta[:2]))
                row['err_block_' + label] = float(np.linalg.norm(delta[2:]))
                row['err_angle_' + label] = float(
                    abs((body[1, 4] - anchor.goal[4] + np.pi) % (2 * np.pi) - np.pi)
                )
            arrays['raw_actions'][i, : len(raw)] = raw
            arrays['action_count'][i] = len(raw)
            arrays['full_blocks'][i] = len(zs)
            if zs:
                arrays['normalized_blocks'][i, : len(zs)] = norm
                arrays['z_blocks'][i, : len(zs)] = zs
            if row['endpoint_valid']:
                arrays['landing'][i] = zs[-1]
                arrays['valid'][i] = True
            left = anchor.remaining - len(raw)
            hit = row['first_hit_step']
            censored = row['truncated'] and not hit
            crng = seed(continuation_seed, anchor.key, draw, 'continuation')
            extra = 0
            t = time.perf_counter()
            if left and not hit and not censored:
                _, cont, *_ = execute_hop(
                    env,
                    ll,
                    controllers['m1'],
                    end,
                    goal,
                    mean,
                    std,
                    eps=0.0,
                    blocks=(left + 4) // 5,
                    remaining=left,
                    rng=crng,
                )
                extra = cont['steps']
                if cont['first_hit_step']:
                    hit = len(raw) + extra
                censored = cont['truncated'] and not hit
            continuations[i] = dict(
                branch_id=key,
                policy_id='m1',
                seed=crng,
                success=None if censored else bool(hit),
                first_hit_step=hit,
                censored=bool(censored),
                extra_steps=extra,
                predictor_rows=0,
                elapsed_ms=1000 * (time.perf_counter() - t),
            )
    finally:
        env.close()
    with TemporaryDirectory(dir=target.parent, prefix='.partial-') as tmp:
        folder = Path(tmp) / anchor.key
        folder.mkdir()
        cmd = commands.cpu().numpy()
        dup = [next((j for j in range(i) if np.array_equal(cmd[j], cmd[i])), -1) for i in range(8)]
        np.savez(
            folder / 'candidates.npz',
            command=cmd,
            k=k.cpu().numpy().astype('int32'),
            duplicate_of=np.int32(dup),
            source=np.int8([0] + [1] * 7),
            pool_seed=np.uint64(pseed),
        )
        np.savez(
            folder / 'anchor.npz',
            reset_state=anchor.state,
            goal_state=anchor.goal,
            prefix_raw=anchor.prefix,
            initial_rgb=anchor.initial_rgb,
            goal_rgb=anchor.goal_rgb,
            anchor_rgb=frames[-1],
            bodies=state,
            goal_z=goal[0].cpu().numpy(),
            window_z=w.z[0].cpu().numpy(),
            window_a=w.a[0].cpu().numpy(),
            reference_raw=anchor.reference[: len(ref)],
            reference_bodies=np.stack([x[0] for x in ref]),
            reference_rgb=np.stack([x[1] for x in ref]),
            reference_done=np.array([x[2] or x[3] for x in ref]),
        )
        np.savez(folder / 'endpoints.npz', **arrays)
        for name, data in [('branches', rows), ('continuations', continuations)]:
            (folder / f'{name}.jsonl').write_text(
                ''.join(json.dumps(r, allow_nan=False) + '\n' for r in data)
            )
        with torch.random.fork_rng(devices=[goal.device.index] if goal.is_cuda else []):
            torch.manual_seed(seed(run_id, anchor.key, 'models'))
            save_costs(folder, models, w.last, goal, commands, arrays['landing'], arrays['valid'], eps)
        if hier_batch:
            from leom.branch_hier import make_agent, continue_batch

            agent = make_agent(models, eps, radius, blocks)
            records, report['hier'] = continue_batch(
                anchor, models, w, goal, rows, arrays, agent, hier_batch, continuation_seed
            )
            (folder / 'hier.jsonl').write_text(
                ''.join(json.dumps(r, allow_nan=False) + '\n' for r in records)
            )
        json_file(
            folder / 'reset.json',
            dict(
                report,
                reset_seed=anchor.reset_seed,
                remaining=anchor.remaining,
                elapsed_s=time.perf_counter() - start,
            ),
        )
        files = {str(f.relative_to(folder)): sha(f) for f in folder.rglob('*') if f.is_file()}
        json_file(
            folder / 'complete.json', dict(run_id=run_id, anchor_id=anchor.key, files=files, rows=n)
        )
        folder.rename(target)
    return target


@torch.inference_mode()
@precise()
def capture_smoke(ds, manifest, cfg, models, count):
    """Find startup, free motion and two active pushes from distinct validation episodes."""
    from stable_worldmodel.world.world import _extract_init_goal
    from leom.evaluate import eval_starts
    from leom.lowlevel import Window

    ll = models.ll
    pi = HeadController(models.flow)
    pairs = eval_starts(ds, 1000, cfg['goal_offset'], cfg['pair_seed'], manifest=manifest)
    order = np.random.default_rng(cfg['anchor_seed']).permutation(len(pairs[0]))
    selected, used = [], set()
    env = make_env()
    try:
        for index in order:
            ep, step = (int(col[index]) for col in pairs)
            if ep in used:
                continue
            init, goal, _ = _extract_init_goal(ds, [ep], [step], cfg['goal_offset'])
            s = int(np.asarray(init.get('seed', [0])).flatten()[0])
            anchor = Anchor(
                '',
                s,
                init['state'][0],
                goal['goal_state'][0],
                init['pixels'][0],
                goal['goal'][0],
                None,
                None,
                0,
            )
            reset(env, anchor)
            w = Window.single(ll.encode(anchor.initial_rgb[None]), 10)
            g = ll.encode(anchor.goal_rgb[None])
            prefix = []
            active = False
            for t in range(0, cfg['budget_steps'] - 79, 5):
                wanted = len(selected)
                if (
                    wanted == 0
                    or (wanted == 1 and t == 5 and not active and separation(env) > 0)
                    or (wanted >= 2 and t >= 10 and active)
                ):
                    anchor.prefix = np.asarray(prefix, np.float32).reshape(-1, 2)
                    anchor.captured_z = w.z.cpu().numpy().copy()
                    anchor.captured_a = w.a.cpu().numpy().copy()
                    anchor.captured_state = bodies(env)
                    anchor.captured_rgb = env.render().copy()
                    anchor.remaining = cfg['budget_steps'] - t
                    anchor.key = digest(
                        manifest['dataset_revision'], ep, step, t, anchor.prefix.tobytes().hex()
                    )
                    # A fixed probe is used only for restoration checks.
                    anchor.reference = np.tile(np.float32([0.12, 0]), (10, 1))
                    selected.append((anchor, ep, step))
                    used.add(ep)
                    break
                if wanted == 1 and t >= 5:
                    break
                gen = torch.Generator().manual_seed(seed(cfg['anchor_seed'], ep, step, t))
                block = pi(w, g, gen=gen)
                raw = (block.reshape(5, 2) * models.std + models.mean).cpu().numpy()
                env.unwrapped.branch_contacts = 0
                for action in raw:
                    _, _, hit, trunc, _ = env.step(action)
                    if hit or trunc:
                        break
                    prefix.append(action.copy())
                if hit or trunc:
                    break
                active = env.unwrapped.branch_contacts > 0
                w = w.push(block, ll.encode(env.render()[None]), 3)
            if len(selected) == count:
                return selected
        raise ValueError('not enough eligible smoke anchors')
    finally:
        env.close()


@torch.inference_mode()
def predict_only(root, options, dev, limit=None):
    """Append independent model exports without touching the signed physics shards."""
    from leom.distance import make_cost
    from leom.train_heads import load_heads
    from leom.train_option import load_option

    run = json.loads((root / 'run.json').read_text())
    for path in (run['mse_heads'], run['options']['stale']):
        if sha(path) != run['hashes'][path]:
            raise ValueError('reference cost checkpoint changed')
    heads = load_heads(run['mse_heads'], dev)[0]
    _, heads['dH'], meta = load_option(run['options']['stale'], dev)
    costs = {
        k: make_cost(k, heads, gamma=meta.get('dH_gamma', 0.99))
        for k in ('hilbert', 'l2', 'dH', 'dH_linear')
    }
    paths = sorted(p for p in (root / 'anchors').iterdir() if p.is_dir() and not p.name.startswith('.'))
    if not paths or (limit and len(paths) < limit):
        raise ValueError('missing published anchors')
    for path in paths[:limit]:
        validate_shard(path, run['run_id'])
    for name, checkpoint in options.items():
        if not name or not all(ch.isalnum() or ch in '_-' for ch in name) or name == 'actual':
            raise ValueError('unsafe or reserved model ID')
        model = load_option(checkpoint, dev)[0]
        export_id = digest(run['run_id'], sha(checkpoint), sha(Path(__file__)), name, str(dev))
        models = Models(None, None, None, None, None, None, costs, {name: model})
        for path in paths[:limit]:
            dest = root / 'exports' / name / export_id / path.name
            if dest.exists():
                validate_shard(dest, export_id)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with np.load(path / 'anchor.npz') as a, np.load(path / 'candidates.npz') as c:
                z = torch.as_tensor(a['window_z'][-1:], device=dev)
                g = torch.as_tensor(a['goal_z'][None], device=dev)
                commands = torch.as_tensor(c['command'], device=dev)
            with TemporaryDirectory(dir=dest.parent) as temp:
                folder = Path(temp) / path.name
                folder.mkdir()
                torch.manual_seed(seed(run['run_id'], path.name, 'models', name))
                save_costs(folder, models, z, g, commands, None, None, run['eps'])
                files = {str(f.relative_to(folder)): sha(f) for f in folder.rglob('*') if f.is_file()}
                json_file(
                    folder / 'complete.json',
                    dict(
                        run_id=export_id,
                        anchor_id=path.name,
                        source_run_id=run['run_id'],
                        source_manifest=sha(path / 'complete.json'),
                        model=name,
                        checkpoint_sha256=sha(checkpoint),
                        files=files,
                    ),
                )
                folder.rename(dest)
            print(dest)


def main():
    from leom.common import pick_device
    from leom.data import read_manifest
    from leom.distance import make_cost
    from leom.lowlevel import load_lewm, resolve_checkpoint
    from leom.train_heads import load_heads
    from leom.train_option import load_option
    from leom.train_subgoal import load_subgoal
    from scripts.audit_pusht_split import audit_split
    import stable_worldmodel as swm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stage', choices=('anchors', 'verify', 'run', 'predict'), required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    root = Path(cfg['output_root'])
    dev = pick_device(cfg['device'])
    if args.stage == 'predict':
        if args.limit is not None and args.limit < 1:
            parser.error('positive limit required')
        return predict_only(root, cfg['options'], dev, args.limit)
    production = 'n_anchors' in cfg
    if not 0 <= args.shard_index < args.num_shards or (args.stage == 'anchors' and args.num_shards != 1):
        parser.error('invalid sharding or sharded sampling')
    if production and args.limit is not None:
        parser.error('production sample size comes from config')
    if args.limit is None:
        args.limit = cfg.get('n_anchors', 4)
    if not production and args.limit not in range(1, 5):
        parser.error('smoke collection requires 1–4 anchors')
    manifest = read_manifest(cfg['split_manifest'])
    weights = resolve_checkpoint(cfg['lewm'])
    paths = [
        weights,
        weights.parent / 'config.json',
        cfg['latents'],
        cfg['mse_heads'],
        cfg['flow_heads'],
        cfg['proposer'],
        *cfg['options'].values(),
    ]
    hashes = {str(p): sha(p) for p in paths}
    code_hashes = {
        name: sha(Path(__file__).parent / name)
        for name in (
            'branch_replay.py',
            'branch_hier.py',
            'branch_cohort.py',
            'collect_branches.py',
            'planner.py',
            'controller.py',
            'heads.py',
            'lowlevel.py',
        )
    }
    run_id = digest(cfg, manifest['split_sha256'], hashes, code_hashes, args.limit)
    cache = torch.load(cfg['latents'], map_location='cpu', weights_only=False)
    ll = load_lewm(str(weights), device=dev)
    mse = load_heads(cfg['mse_heads'], dev)[0]
    flow = load_heads(cfg['flow_heads'], dev)[0]
    opts = {k: load_option(v, dev) for k, v in cfg['options'].items()}
    heads = dict(mse, dH=opts['stale'][1])
    costs = {
        k: make_cost(k, heads, gamma=opts['stale'][2].get('dH_gamma', 0.99))
        for k in ('hilbert', 'l2', 'dH', 'dH_linear')
    }
    models = Models(
        ll,
        mse['controller'],
        flow['controller'],
        load_subgoal(cfg['proposer'], dev),
        cache['action_mean'].to(dev),
        cache['action_std'].to(dev),
        costs,
        {k: o[0] for k, o in opts.items()},
    )
    pool = root / 'inputs'
    if args.stage == 'anchors':
        ds = swm.data.load_dataset(manifest['dataset_id'])
        preflight = audit_split(
            ds, manifest, cache, Path('results/om_ablation/pusht/episodes').glob('*.json')
        )
        if not production:
            selected = capture_smoke(ds, manifest, cfg, models, args.limit)
        pool.mkdir(parents=True, exist_ok=False)
        json_file(
            root / 'run.json',
            dict(
                cfg,
                run_id=run_id,
                hashes=hashes,
                code_hashes=code_hashes,
                preflight=preflight,
                contact='minimum polygon distance minus circle radius and per-step agent-block post_solve',
                tail_fraction=0.5,
                action_mean=models.mean.tolist(),
                action_std=models.std.tolist(),
                torch_version=str(torch.__version__),
                device=str(dev),
                cost_source='stale dH and mse Hilbert',
            ),
        )
        if production:
            from leom.branch_cohort import capture_production

            capture_production(ds, manifest, cfg, models, root)
            return
        with (root / 'anchors.jsonl').open('w') as f:
            for a, ep, step in selected:
                np.savez(pool / f'{a.key}.npz', **vars(a))
                print(
                    json.dumps(
                        dict(
                            anchor_id=a.key,
                            episode=ep,
                            start=step,
                            t=len(a.prefix),
                            remaining=a.remaining,
                            sha256=sha(pool / f'{a.key}.npz'),
                        )
                    ),
                    file=f,
                )
        return
    if json.loads((root / 'run.json').read_text())['run_id'] != run_id:
        raise ValueError('configuration or checkpoint changed')
    entries = (root / 'anchors.jsonl').read_text().splitlines()
    if len(entries) != args.limit:
        raise ValueError('incomplete anchor set')
    for line in entries[args.shard_index :: args.num_shards]:
        meta = json.loads(line)
        path = pool / (meta['anchor_id'] + '.npz')
        if sha(path) != meta['sha256']:
            raise ValueError('input checksum mismatch')
        with np.load(path) as data:
            a = Anchor(**{k: v.item() if v.ndim == 0 else v for k, v in data.items()})
        gate = pool / f'{a.key}.verified.json'
        if args.stage == 'verify':
            report = verify_replay(a, ll, models.mean, models.std)[1]
            print(a.key, report)
            json_file(gate, dict(report, run_id=run_id))
        else:
            if json.loads(gate.read_text())['run_id'] != run_id:
                raise ValueError('verification mismatch')
            print(
                collect_anchor(
                    root,
                    a,
                    models,
                    run_id,
                    eps=cfg['eps'],
                    blocks=cfg['t_max_blocks'],
                    radius=cfg['radius'],
                    proposal_seed=cfg['proposal_seed'],
                    execution_seed=cfg['execution_seed'],
                    continuation_seed=cfg['continuation_seed'],
                    reuse_mse=production,
                    hier_batch=cfg['hier_batch'] if meta.get('hier_subset') else 0,
                )
            )


if __name__ == '__main__':
    main()
