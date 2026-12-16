"""Download official OGBench visual-antmaze dataset and convert to SWM .lance.

    python -m leom.fetch_ogbench_antmaze --dataset visual-antmaze-medium-navigate-v0

Downloads from OGBench's official URL (https://rail.eecs.berkeley.edu/datasets/ogbench)
and writes to $STABLEWM_HOME/datasets/ogb_visual_antmaze_medium.lance by default,
preserving the exact 64x64x3 RGB pixels, 8-D actions, 15-D qpos, 14-D qvel, and
2-D pos_agent (qpos[:, :2]).
"""

import argparse
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np

from leom.fetch import datasets_root
from leom.tasks import TASKS

OGBENCH_URL = 'https://rail.eecs.berkeley.edu/datasets/ogbench'
REQUIRED_COLS = ('pixels', 'action', 'qpos', 'qvel', 'pos_agent')


def download_npz(dataset_name: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f'{dataset_name}.npz'
    if dest.exists():
        print(f'[fetch_antmaze] using cached {dest}')
        return dest
    url = f'{OGBENCH_URL}/{dataset_name}.npz'
    tmp = cache_dir / f'.{dataset_name}.npz.tmp'
    print(f'[fetch_antmaze] downloading {url} -> {dest}')
    t0 = time.time()
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    print(f'[fetch_antmaze] downloaded {dest.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s')
    return dest


def episode_slices(terminals: np.ndarray):
    ends = np.flatnonzero(terminals > 0.5)
    if len(ends) == 0:
        raise RuntimeError('No terminal flags found in OGBench dataset')
    starts = np.concatenate([[0], ends[:-1] + 1])
    return list(zip(starts.tolist(), (ends + 1).tolist()))


def convert_npz_to_lance(
    npz_path: Path,
    out: Path,
    max_episodes: int = 0,
    chunk_size: int = 64,
    overwrite: bool = False,
) -> Path:
    from stable_worldmodel.data.format import get_format

    out = Path(out)
    if out.exists():
        if not overwrite:
            print(f'[fetch_antmaze] already exists: {out} (pass --overwrite to replace)')
            verify_dataset(out)
            return out
        shutil.rmtree(out)

    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f'.{out.stem}.tmp.lance'
    if stage.exists():
        shutil.rmtree(stage)

    t0 = time.time()
    data = np.load(npz_path)
    obs = data['observations']
    act = data['actions'].astype(np.float32, copy=False)
    qpos = data['qpos'].astype(np.float32, copy=False)
    qvel = data['qvel'].astype(np.float32, copy=False)
    slices = episode_slices(data['terminals'])
    if max_episodes > 0:
        slices = slices[:max_episodes]

    print(f'[fetch_antmaze] converting {len(slices)} episodes ({obs.shape[1:]}) -> {out}')
    with get_format('lance').open_writer(str(stage)) as writer:
        buf = []
        for i, (s, e) in enumerate(slices):
            qp = np.ascontiguousarray(qpos[s:e])
            buf.append({
                'pixels': list(np.ascontiguousarray(obs[s:e])),
                'action': list(np.ascontiguousarray(act[s:e])),
                'qpos': list(qp),
                'qvel': list(np.ascontiguousarray(qvel[s:e])),
                'pos_agent': list(np.ascontiguousarray(qp[:, :2])),
            })
            if len(buf) >= chunk_size:
                writer.write_episodes(buf)
                buf.clear()
                if (i + 1) % (chunk_size * 4) == 0 or i + 1 == len(slices):
                    print(f'[fetch_antmaze] wrote {i + 1}/{len(slices)} episodes ({time.time() - t0:.1f}s)')
        if buf:
            writer.write_episodes(buf)
            buf.clear()

    stage.rename(out)
    print(f'[fetch_antmaze] done in {time.time() - t0:.1f}s -> {out}')
    verify_dataset(out)
    return out


def verify_dataset(path: Path) -> None:
    import stable_worldmodel as swm

    ds = swm.data.LanceDataset(str(path))
    ep0 = ds.load_episode(0)
    missing = [c for c in REQUIRED_COLS if c not in ep0]
    print(
        f'[fetch_antmaze] verified {path}: {len(ds.lengths)} episodes, '
        f'len[0]={ds.lengths[0]}, min={min(ds.lengths)}, max={max(ds.lengths)}'
    )
    if missing:
        raise RuntimeError(f'Dataset {path} is missing required columns: {missing}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='visual-antmaze-medium-navigate-v0',
                    help='OGBench dataset name (without .npz)')
    ap.add_argument('--cache-dir', type=Path, default=Path('data/ogbench'))
    ap.add_argument('--out', type=Path, default=None,
                    help='Output .lance path (default: $STABLEWM_HOME/datasets/ogb_visual_antmaze_medium.lance)')
    ap.add_argument('--max-episodes', type=int, default=0, help='limit episodes (smoke tests)')
    ap.add_argument('--chunk-size', type=int, default=64)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    out = args.out or (datasets_root() / TASKS['antmaze-medium']['dataset'])
    npz_path = download_npz(args.dataset, args.cache_dir)
    convert_npz_to_lance(
        npz_path=npz_path,
        out=out,
        max_episodes=args.max_episodes,
        chunk_size=args.chunk_size,
        overwrite=args.overwrite,
    )


if __name__ == '__main__':
    main()
