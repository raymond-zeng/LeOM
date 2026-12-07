"""The evaluation adapter against a real stable-worldmodel PushT env."""

import numpy as np
import pytest
import torch

from leom.evaluate import LatentPolicy, displace_pusht
from leom.planner import FlatAgent


class ZeroController:
    def __call__(self, window, command):
        return torch.zeros(window.z.size(0), 10)


def test_latent_policy_drives_pusht(small_lewm):
    pytest.importorskip('pymunk')
    import stable_worldmodel as swm

    ll, _ = small_lewm
    world = swm.World('swm/PushT-v1', num_envs=2, image_shape=(224, 224), max_episode_steps=12)
    agent = FlatAgent(ZeroController())
    policy = LatentPolicy(ll, agent, torch.zeros(2), torch.ones(2), 'cpu', displace=(3, 10.0))
    world.set_policy(policy)
    res = world.evaluate(episodes=2, seed=0)
    assert 'success_rate' in res
    # one block per frameskip env steps; the window history filled to 3
    assert policy.t >= 10 and policy.window.z.size(1) == 3
    assert policy.encoded >= 2 + 2 * (10 // 5)


def test_trace_records_one_row_per_block(small_lewm):
    pytest.importorskip('pymunk')
    import stable_worldmodel as swm

    ll, _ = small_lewm
    world = swm.World('swm/PushT-v1', num_envs=2, image_shape=(224, 224), max_episode_steps=12)
    policy = LatentPolicy(ll, FlatAgent(ZeroController()), torch.zeros(2), torch.ones(2), 'cpu', trace=True)
    world.set_policy(policy)
    world.evaluate(episodes=2, seed=0)
    tr = policy.trace_arrays()
    blocks = -(-policy.t // policy.fs)  # one row per action block
    assert tr['d_goal'].shape == (blocks, 2) and tr['done'].shape == (blocks, 2)
    # PushT's success test, split by term; the joint position error bounds both parts
    for k in ('err_pos', 'err_agent', 'err_block', 'err_angle'):
        assert tr[k].shape == (blocks, 2) and np.isfinite(tr[k]).all()
    assert (tr['err_pos'] >= tr['err_agent'] - 1e-4).all() and (tr['err_pos'] >= tr['err_block'] - 1e-4).all()
    assert (tr['err_angle'] <= np.pi + 1e-6).all()
    # off by default: nothing is collected
    assert LatentPolicy(ll, FlatAgent(ZeroController()), torch.zeros(2), torch.ones(2), 'cpu').trace_arrays() == {}


def test_finisher_overrides_the_block_and_is_traced(small_lewm):
    pytest.importorskip('pymunk')
    import stable_worldmodel as swm

    ll, _ = small_lewm

    class Always:  # a finisher that takes every row and pushes right
        def __call__(self, window, goal, block):
            return torch.ones_like(block), torch.ones(len(block), dtype=torch.bool)

    world = swm.World('swm/PushT-v1', num_envs=2, image_shape=(224, 224), max_episode_steps=12)
    policy = LatentPolicy(ll, FlatAgent(ZeroController()), torch.zeros(2), torch.ones(2), 'cpu',
                          trace=True, finisher=Always())
    world.set_policy(policy)
    world.evaluate(episodes=2, seed=0)
    tr = policy.trace_arrays()
    assert tr['homing'].shape == tr['d_goal'].shape and tr['homing'].all()
    assert (policy.raw == 1.0).all()  # the finisher's block is what reaches the env
    assert 0 < policy.homing_blocks <= tr['homing'].size


def test_displace_moves_block():
    pytest.importorskip('pymunk')
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401  registers swm/*

    env = gym.make('swm/PushT-v1')
    env.reset(seed=0)

    class Pool:
        envs = [env]

    before = env.unwrapped._get_obs()[2:4].copy()
    displace_pusht(Pool, 20.0, np.random.default_rng(0))
    after = env.unwrapped._get_obs()[2:4]
    assert np.linalg.norm(after - before) == pytest.approx(20.0, abs=1.0)
