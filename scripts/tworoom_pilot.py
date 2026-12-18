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


class UtilityPolicy(RoomPolicy):
    """Record the common initial decision and follow the physical trajectory."""
    def get_action(self, info, **kw):
        if self.t == 0:
            self.xy, self.zs = [], []
            envs = [e.unwrapped for e in self.env.envs]
            self.targets = np.stack([e.target_position.numpy() for e in envs])
            self.geometry = np.array([
                [e.IMG_SIZE, e.BORDER_SIZE, e.WALL_CENTER, e.wall_axis, e.wall_thickness,
                 float(e.variation_space['agent']['radius'].value.item()), e.num_doors,
                 *e.door_positions.tolist(), *e.door_sizes.tolist()] for e in envs])
        if self.t <= 40:
            self.xy.append(np.stack([e.unwrapped.agent_position.numpy() for e in self.env.envs]))
        return super().get_action(info, **kw)

    @torch.no_grad()
    def _record(self):
        super()._record()
        if self.t <= 40:
            self.zs.append(self.window.last.cpu().numpy())
        if self.t == 0:
            self.first_command = self.agent.cmd.cpu().numpy()
            self.goal_z = self.goal.cpu().numpy()
            om = self.agent.planner.om
            if om is not None:
                self.pred = om(self.window.last, self.agent.cmd)['landing'].cpu().numpy()
            else:
                self.pred = np.full_like(self.first_command, np.nan)
            if self.shared:
                # Switch only when each lane next needs a command.
                self.agent.arm = Arm(1, 1, 'flat', 'none', 'proposer')
                self.agent.mode = None


UTILITY = (['uniform','raw1','raw5','cal1','cal5','zero1','zero5']
           + ['elite8_'+a for a in ('uniform','raw1','raw5')]
           + ['shared_'+a for a in ('raw1','raw5','zero1','zero5')]
           + ['elite8_zero1','elite8_zero5'])


def main(name, *, utility=False):
    tag = name
    elite = 8 if name.startswith('elite8_') else 32
    shared = name.startswith('shared_')
    name = name.split('_')[-1]
    budget = 225 if utility else 75
    dest = Path('utility') if utility else OUT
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
    ctrl = PairedCEM(ll, horizon=4, samples=32, iters=2, elites=elite)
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
                       w_fail=0. if name.startswith("zero") else 5., w_tau=1., w_dist=4.)
    planner = CommandPlanner(None if uniform else option.eval(), load_heads(HEADS, dev)[0]['hilbert'],
                             None, pc, proposer=proposer)
    agent = FactorialAgent(arm, planner, ctrl, list(zip(episodes, starts)),
                           torch.zeros((500, 2), device=dev), mode=None if uniform else 'observe')
    policy = (UtilityPolicy if utility else RoomPolicy)(ll, agent, val.action_mean.cpu(), val.action_std.cpu(), dev, trace=True)
    policy.shared = shared
    world = paired_world(swm)(task['env_name'], num_envs=500, image_shape=(224,224), max_episode_steps=budget*2)
    try:
        policy.set_world(world)
        world.set_policy(policy)
        res = world.evaluate(dataset=ds, episodes_idx=episodes, start_steps=starts, goal_offset=75,
                             eval_budget=budget, callables=task['callables'], reset_mode='wait')
        success = np.asarray(res['episode_successes'], dtype=int)
        hops = policy.finish(success)
    finally:
        world.close()
    assert planner.om_rows == int((hops['slot'] >= 0).sum()) * arm.width * arm.depth
    if utility:
        assert policy.t == budget and len(policy.xy) == 41
        np.savez_compressed(dest/f'{tag}_first.npz', xy=policy.xy, targets=policy.targets,
                            geometry=policy.geometry, z=policy.zs, pred=policy.pred, goal=policy.goal_z,
                            command=policy.first_command, hit=policy.hit_step)
    print(name, success.mean(), planner.om_rows)
    np.savez_compressed(dest/f'{tag}.npz', **hops)
    with (dest/f'{tag}.json').open('x') as f:
        json.dump(dict(name=tag, provenance=provenance, episodes=episodes, starts=starts,
                       success=success.tolist(), rows=planner.om_rows,
                       fit=sha(fit_path) if name.startswith('cal') else None), f)


if __name__ == '__main__':
    utility = '--utility' in sys.argv
    main((UTILITY if utility else ARMS)[int(sys.argv[1])], utility=utility)
