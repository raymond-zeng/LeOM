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
