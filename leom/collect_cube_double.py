"""Collect the OGBench Cube-Double dataset (ogb_cube_double.lance) via stable-worldmodel.

    python -m leom.collect_cube_double --episodes 5000 --max-episode-steps 200 --num-envs 16

Writes to $STABLEWM_HOME/datasets/ogb_cube_double.lance by default (matching
TASKS['cube-double']['dataset']), using a sibling staging directory and atomic
rename so interrupted runs never leave a partial dataset.
"""

import argparse
import shutil
import time
from pathlib import Path

from leom.fetch import datasets_root
from leom.tasks import TASKS

REQUIRED_COLS = (
    'pixels',
    'action',
    'observation',
    'qpos',
    'qvel',
    'privileged_block_0_pos',
    'privileged_block_0_quat',
    'privileged_block_1_pos',
    'privileged_block_1_quat',
)


class ChunkedLanceWriter:
    """Materialize episodes on the main thread in chunks before handing to LanceWriter.

    LanceDB consumes RecordBatchReader generators on its background asyncio thread,
    which breaks MuJoCo EGL contexts created on the main thread (EGL_BAD_ACCESS on
    env.reset()). Collecting a list of episodes on the main thread first keeps all
    env/EGL calls on one thread while bounding RAM to `chunk_size` episodes.
    """

    def __init__(self, path: Path, chunk_size: int = 64):
        from stable_worldmodel.data.format import get_format

        self._inner = get_format('lance').open_writer(str(path))
        self._chunk_size = max(1, int(chunk_size))

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._inner.__exit__(exc_type, exc, tb)

    def write_episodes(self, episodes) -> None:
        buf = []
        for ep in episodes:
            # Match ogb_cube_single.lance schema (e.g. privileged/block_0_pos -> privileged_block_0_pos)
            buf.append({k.replace('/', '_'): v for k, v in ep.items()})
            if len(buf) >= self._chunk_size:
                self._inner.write_episodes(buf)
                buf.clear()
        if buf:
            self._inner.write_episodes(buf)
            buf.clear()


def collect(
    out: Path,
    episodes: int = 5000,
    max_episode_steps: int = 200,
    num_envs: int = 16,
    policy_type: str = 'markov_oracle',
    action_noise: float = 0.1,
    p_random_action: float = 0.0,
    seed: int = 0,
    overwrite: bool = False,
    chunk_size: int = 64,
) -> Path:
    import stable_worldmodel as swm
    from stable_worldmodel.envs.ogbench.expert_policy import ExpertPolicy

    out = Path(out)
    if out.exists():
        if not overwrite:
            print(f'[collect_cube_double] already exists: {out} (pass --overwrite to replace)')
            verify_dataset(out)
            return out
        shutil.rmtree(out)

    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f'.{out.stem}.tmp.lance'
    if stage.exists():
        shutil.rmtree(stage)

    t = TASKS['cube-double']
    env_kwargs = dict(t['env_kwargs'])
    env_kwargs['mode'] = 'data_collection'
    env_kwargs['terminate_at_goal'] = False

    n_envs = min(num_envs, episodes)
    t0 = time.time()
    print(
        f'[collect_cube_double] collecting {episodes} episodes '
        f'(max_steps={max_episode_steps}, num_envs={n_envs}, '
        f'policy={policy_type}, noise={action_noise}, seed={seed}) -> {out}'
    )
    world = swm.World(
        t['env_name'],
        num_envs=n_envs,
        image_shape=(224, 224),
        max_episode_steps=max_episode_steps,
        goal_conditioned=False,
        **env_kwargs,
    )
    policy = ExpertPolicy(
        policy_type=policy_type,
        action_noise=action_noise,
        p_random_action=p_random_action,
        seed=seed,
    )
    world.set_policy(policy)
    world.collect(
        writer=ChunkedLanceWriter(stage, chunk_size=chunk_size),
        episodes=episodes,
        seed=seed,
        progress=True,
    )
    stage.rename(out)
    dt = time.time() - t0
    print(f'[collect_cube_double] done in {dt / 60:.1f} min -> {out}')
    verify_dataset(out)
    return out


def verify_dataset(path: Path) -> None:
    import stable_worldmodel as swm

    ds = swm.data.LanceDataset(str(path))
    n_ep = len(ds.lengths)
    ep0 = ds.load_episode(0)
    missing = [c for c in REQUIRED_COLS if c not in ep0]
    print(
        f'[collect_cube_double] verified {path}: '
        f'{n_ep} episodes, len[0]={ds.lengths[0]}, '
        f'min_len={min(ds.lengths)}, max_len={max(ds.lengths)}'
    )
    if missing:
        raise RuntimeError(f'Dataset {path} is missing required columns: {missing}')
    print(f'[collect_cube_double] all {len(REQUIRED_COLS)} required columns present.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=None,
                    help='Output .lance path (default: $STABLEWM_HOME/datasets/ogb_cube_double.lance)')
    ap.add_argument('--episodes', type=int, default=5000)
    ap.add_argument('--max-episode-steps', type=int, default=200)
    ap.add_argument('--num-envs', type=int, default=16)
    ap.add_argument('--policy-type', default='markov_oracle',
                    choices=('markov_oracle', 'plan_oracle'))
    ap.add_argument('--action-noise', type=float, default=0.1)
    ap.add_argument('--p-random-action', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    out = args.out or (datasets_root() / TASKS['cube-double']['dataset'])
    collect(
        out=out,
        episodes=args.episodes,
        max_episode_steps=args.max_episode_steps,
        num_envs=args.num_envs,
        policy_type=args.policy_type,
        action_noise=args.action_noise,
        p_random_action=args.p_random_action,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == '__main__':
    main()
