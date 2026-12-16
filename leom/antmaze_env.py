"""OGBench Visual AntMaze wrapper preserving OGBench's pixel floor encoding.

`stable_worldmodel`'s `swm/OGBMaze-v0` defaults `variation_space['floor']['pixel_encoding']`
to `0`, which wipes out OGBench's position-encoding floor gradient on the first `reset()`.
This thin subclass restores `init_value = 1` so live eval renders match official OGBench
`visual-antmaze-*` datasets.
"""

from gymnasium.envs import registration
from stable_worldmodel.envs.ogbench.maze_env import MazeEnv


class OGBAntMazeEnv(MazeEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.env._ob_type == 'pixels':
            pe = self.variation_space['floor']['pixel_encoding']
            pe.init_value = 1
            pe.value = 1


def register_antmaze():
    env_id = 'leom/OGBAntMaze-v0'
    if env_id not in registration.registry:
        registration.register(
            id=env_id,
            entry_point='leom.antmaze_env:OGBAntMazeEnv',
        )
    return env_id
