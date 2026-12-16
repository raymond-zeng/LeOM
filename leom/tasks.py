"""Per-task settings: env id, dataset, released LeWM checkpoint, and the
state-setting callables stable-worldmodel uses for dataset-driven evaluation
(copied from its scripts/plan/config/*.yaml).

'hf' is where `leom.fetch` downloads the dataset from: (HF dataset repo, path
in it), either a .lance folder or a .tar.zst holding the dataset file.

Tasks without a released LeWM ('lewm': None) need `train_lowlevel.py` first,
then `--lewm <run dir>`. The multi-stage and one-way variants the plan calls
for (cube-double/triple, scene, visual stitch/teleport mazes, one-way doors)
need datasets collected with stable-worldmodel's `World.collect`; their
callables follow the cube/maze pattern below.
"""

PUSHT_CALLABLES = [
    {'method': '_set_state', 'args': {'state': {'value': 'state'}}},
    {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_state'}}},
]

CUBE_CALLABLES = [
    {'method': 'set_state', 'args': {'qpos': {'value': 'qpos'}, 'qvel': {'value': 'qvel'}}},
    {'method': 'set_target_pos', 'args': {
        'cube_id': {'value': 0, 'in_dataset': False},
        'target_pos': {'value': 'goal_privileged_block_0_pos'},
        'target_quat': {'value': 'goal_privileged_block_0_quat'},
    }},
]

CUBE_DOUBLE_CALLABLES = [
    {'method': 'set_state', 'args': {'qpos': {'value': 'qpos'}, 'qvel': {'value': 'qvel'}}},
    {'method': 'set_target_pos', 'args': {
        'cube_id': {'value': 0, 'in_dataset': False},
        'target_pos': {'value': 'goal_privileged_block_0_pos'},
        'target_quat': {'value': 'goal_privileged_block_0_quat'},
    }},
    {'method': 'set_target_pos', 'args': {
        'cube_id': {'value': 1, 'in_dataset': False},
        'target_pos': {'value': 'goal_privileged_block_1_pos'},
        'target_quat': {'value': 'goal_privileged_block_1_quat'},
    }},
]

TWOROOM_CALLABLES = [
    {'method': '_set_state', 'args': {'state': {'value': 'pos_agent'}}},
    {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_pos_agent'}}},
]

ANTMAZE_CALLABLES = [
    {'method': 'set_state', 'args': {'qpos': {'value': 'qpos'}, 'qvel': {'value': 'qvel'}}},
    {'method': 'set_goal', 'args': {'goal_xy': {'value': 'goal_pos_agent'}}},
]

TASKS = {
    'pusht': {
        'env_name': 'swm/PushT-v1',
        'env_kwargs': {},
        'dataset': 'pusht_expert_train.lance',
        'hf': ('galilai-group/lewm-pusht', 'pusht_expert_train.lance'),
        'lewm': 'quentinll/lewm-pusht',
        'frameskip': 5,
        'extras': ('state', 'proprio'),
        'callables': PUSHT_CALLABLES,
        'displace': 'pusht',
        'probe': 'state',  # diagnose's state probe
        'cem_iters': 30,  # LeWM's CEM: 30 on PushT, 10 elsewhere
    },
    'cube': {
        'env_name': 'swm/OGBCube-v0',
        'env_kwargs': {'env_type': 'single', 'ob_type': 'states', 'multiview': False,
                       'width': 224, 'height': 224, 'visualize_info': False,
                       'terminate_at_goal': True},
        'dataset': 'ogb_cube_single.lance',
        'hf': ('galilai-group/ogb_cube_single', 'ogb_cube_single.lance'),
        'lewm': 'quentinll/lewm-cube',
        'frameskip': 5,
        'extras': ('observation', 'qpos'),
        'callables': CUBE_CALLABLES,
        'displace': None,
        'probe': 'observation',  # diagnose's state probe
        'cem_iters': 10,  # LeWM's CEM: 30 on PushT, 10 elsewhere
    },
    'cube-double': {
        'env_name': 'swm/OGBCube-v0',
        'env_kwargs': {'env_type': 'double', 'ob_type': 'states', 'multiview': False,
                       'width': 224, 'height': 224, 'visualize_info': False,
                       'terminate_at_goal': True},
        'dataset': 'ogb_cube_double.lance',
        'hf': None,
        'lewm': None,
        'frameskip': 5,
        'extras': ('observation', 'qpos'),
        'callables': CUBE_DOUBLE_CALLABLES,
        'displace': None,
        'probe': 'observation',  # diagnose's state probe
        'cem_iters': 10,  # LeWM's CEM: 30 on PushT, 10 elsewhere
    },
    'antmaze-medium': {
        'env_name': 'leom/OGBAntMaze-v0',
        'env_kwargs': {'loco_env_type': 'ant', 'maze_env_type': 'maze', 'maze_type': 'medium',
                       'ob_type': 'pixels', 'width': 64, 'height': 64, 'camera_name': 'back',
                       'terminate_at_goal': True, 'add_noise_to_goal': False},
        'image_shape': (64, 64),
        'dataset': 'ogb_visual_antmaze_medium.lance',
        'hf': None,
        'lewm': None,
        'frameskip': 5,
        'extras': ('pos_agent', 'qpos'),
        'callables': ANTMAZE_CALLABLES,
        'displace': None,
        'probe': 'pos_agent',
        'cem_iters': 10,
    },
    'tworoom': {
        'env_name': 'swm/TwoRoom-v1',
        'env_kwargs': {},
        'dataset': 'tworoom.h5',
        'hf': ('quentinll/lewm-tworooms', 'tworoom.tar.zst'),
        'lewm': 'quentinll/lewm-tworooms',
        'frameskip': 5,
        'extras': ('proprio', 'pos_agent'),
        'callables': TWOROOM_CALLABLES,
        'displace': None,
        'probe': 'pos_agent',  # diagnose's state probe
        'cem_iters': 10,  # LeWM's CEM: 30 on PushT, 10 elsewhere
    },
}
