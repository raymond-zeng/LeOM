"""Diagnostic-only matched reset and goal-image interventions for PushT."""

import os
import numpy as np
import torch

from leom import evaluate


def render_pose(env, goal):
    u = env.unwrapped
    u._set_goal_state(goal.copy())
    # Render the exact target pose without an extra physics step.
    u.agent.position = tuple(goal[:2])
    u.block.angle = float(goal[4])
    u.block.position = tuple(goal[2:4])
    # debug_draw reads cached world-space shapes after a manual pose change.
    for body in (u.agent, u.block):
        u.space.reindex_shapes_for_body(body)
    return env.render().copy()


def main():
    import stable_worldmodel as swm
    import stable_worldmodel.world.world as driver
    from leom.branch_replay import make_env

    extract = driver._extract_init_goal
    original = swm.World.reset

    def seeded(self, seed=None, options=None):
        return original(self, seed=[0] * self.num_envs, options=options)

    def intervention(*args):
        init, goal, video = extract(*args)
        env = make_env()
        try:
            env.reset(seed=0)
            goal['goal'] = np.stack([render_pose(env, state) for state in goal['goal_state']])
        finally:
            env.close()
        return init, goal, video

    try:
        swm.World.reset = seeded
        if os.environ['ARM'] in ('render', 'render_fixed'):
            driver._extract_init_goal = intervention
        evaluate.main()
    finally:
        driver._extract_init_goal = extract
        swm.World.reset = original


if __name__ == '__main__':
    main()
