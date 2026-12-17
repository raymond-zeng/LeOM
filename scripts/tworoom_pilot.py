"""Five paired TwoRoom CEM-swap arms with one shared imagined calibration fit."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from leom.branch_replay import seed
from leom.collect_branches import sha
from leom.common import pick_device, seed_all
from leom.controller import ModelCEMController
from leom.data import LatentBuffer, build_manifest, episode_columns
from leom.evaluate import eval_starts
from leom.factorial import Arm, FactorialAgent, FactorialPolicy
from leom.heads import OptionEnsemble
from leom.hops import CommandProposal, generate_hops
from leom.lowlevel import load_lewm
from leom.planner import CommandPlanner, PlannerConfig
from leom.tasks import TASKS
from leom.train_heads import load_heads
from leom.train_option import load_option
from leom.train_subgoal import load_subgoal
from scripts.phase2 import exclude_evaluation
from scripts.stage1 import paired_world

OUT = Path('pilot')
ARCHIVE = Path('results/paper_controls/tworoom/episodes/pi_cem_swap_2r_flat_off75_b75_s0_s0.json')
CACHE = 'latents/tworoom.pt'
OM = 'runs/tworoom/option_cem_smdp_s0.pt'
HEADS = 'runs/tworoom/heads_s0.pt'
FM = 'runs/tworoom/subgoal_fm_s0.pt'
ARMS = ['fit', 'uniform', 'raw1', 'raw5', 'cal1', 'cal5']


class PairedCEM(ModelCEMController):
    block = 0

    def __call__(self, window, command, noise=None):
        # Imagined calibration uses the ordinary global stream. During evaluation
        # replace the agent's Flow draws with block-seeded CEM sequences.
        if noise is None:
            return super().__call__(window, command)
        with torch.random.fork_rng(devices=[window.z.device.index] if window.z.is_cuda else []):
            torch.manual_seed(seed('control', self.block))
            self.block += 1
            return super().__call__(window, command)


class RoomPolicy(FactorialPolicy):
    def _record(self):
        for key, value in self.agent.record.items():
            self.trace.setdefault(key, []).append(value.detach().cpu().clone())


def main(name):
    import stable_worldmodel as swm
    seed_all(0)
    task = TASKS['tworoom']
    ds = swm.data.load_dataset(task['dataset'])
    manifest = build_manifest(*episode_columns(ds), 'tworoom', task['dataset'], sha(CACHE))
    episodes, starts = eval_starts(ds, 500, 75, 0, manifest=manifest)
    archive = json.loads(ARCHIVE.read_text())
    if episodes != archive['episodes'] or starts != archive['starts']:
        raise ValueError('ordered pairs differ from archived off75')
    dev = pick_device('cuda')
    val = exclude_evaluation(LatentBuffer.load(CACHE, dev, 'val', manifest=manifest), episodes)
    ids = val.episodes().tolist()
    assert ids and not set(ids).intersection(episodes)
    option, _, cfg = load_option(OM, dev)
    eps = cfg['eps']
    print(len(set(episodes)), 'evaluation episodes,', len(ids), 'calibration episodes', cfg)
    assert cfg['T_max'] == 8
    provenance = dict(split=manifest['split_sha256'], calibration_ids=ids,
                      hashes={p: sha(p) for p in (HEADS, FM, OM, CACHE)}, eps=eps)
    ll = load_lewm(task['lewm'], 5, dev)
    ctrl = PairedCEM(ll, horizon=4, samples=32, iters=2, elites=32)
    fit_path = OUT/'fit.json'
    if name == 'fit':
        seed_all(913)
        proposal = CommandProposal(val, 8, weights={**CommandProposal.DEFAULT_WEIGHTS, 'planner': 0})
        hops = generate_hops(ll, ctrl, val, proposal, 8192, 8, eps, gen=torch.Generator().manual_seed(913))
        model = OptionEnsemble([option]).to(dev)
        stats = model.fit_calibration(hops.z0, hops.command, hops.success, fit_uncertainty=False)
        print(stats)
        with fit_path.open('x') as f:
            json.dump(dict(provenance=provenance, stats=stats, scale=float(model.logit_scale),
                           bias=float(model.logit_bias), n=len(hops.z0)), f, allow_nan=False)
        return
    if name.startswith('cal'):
        fit = json.loads(fit_path.read_text())
        assert fit['provenance'] == provenance and fit['n'] == 8192
        option = OptionEnsemble([option]).to(dev)
        option.logit_scale.fill_(fit['scale'])
        option.logit_bias.fill_(fit['bias'])
    uniform = name == 'uniform'
    arm = Arm(1, 1, 'uniform', 'none', 'proposer') if uniform else Arm(768, int(name[-1]), 'om', 'om', 'matched')
    proposer = load_subgoal(FM, dev)
    assert proposer.k_max == 8
    pc = PlannerConfig(search='learned', n_hops=arm.depth, samples=arm.width, iters=1,
                       T_max=8, eps=eps, p_direct=0., goal_snap=True, min_hop_dist=5.,
                       w_fail=5., w_tau=1., w_dist=4.)
    planner = CommandPlanner(None if uniform else option.eval(), load_heads(HEADS, dev)[0]['hilbert'],
                             None, pc, proposer=proposer)
    agent = FactorialAgent(arm, planner, ctrl, list(zip(episodes, starts)),
                           torch.zeros((500, 2), device=dev), mode=None if uniform else 'observe')
    policy = RoomPolicy(ll, agent, val.action_mean.cpu(), val.action_std.cpu(), dev, trace=True)
    world = paired_world(swm)(task['env_name'], num_envs=500, image_shape=(224,224), max_episode_steps=150)
    try:
        policy.set_world(world)
        world.set_policy(policy)
        res = world.evaluate(dataset=ds, episodes_idx=episodes, start_steps=starts, goal_offset=75,
                             eval_budget=75, callables=task['callables'], reset_mode='wait')
        success = np.asarray(res['episode_successes'], dtype=int)
        hops = policy.finish(success)
    finally:
        world.close()
    assert planner.om_rows == int((hops['slot'] >= 0).sum()) * arm.width * arm.depth
    print(name, success.mean(), planner.om_rows)
    np.savez_compressed(OUT/f'{name}.npz', **hops)
    with (OUT/f'{name}.json').open('x') as f:
        json.dump(dict(name=name, provenance=provenance, episodes=episodes, starts=starts,
                       success=success.tolist(), rows=planner.om_rows,
                       fit=sha(fit_path) if name.startswith('cal') else None), f)


if __name__ == '__main__':
    main(ARMS[int(sys.argv[1])])
