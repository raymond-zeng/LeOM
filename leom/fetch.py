"""Download a task's dataset and released LeWM checkpoint if they are missing.

    python -m leom.fetch --task pusht

Files land where every entry point looks for them: the dataset at
$STABLEWM_HOME/datasets/<TASKS[task]['dataset']>, the checkpoint under
$STABLEWM_HOME/checkpoints. Downloads go to a staging folder beside the dataset
and are renamed into place only once complete, so a dataset that exists is
whole, and rerunning after an interruption resumes.
"""

import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path

from leom.lowlevel import resolve_checkpoint
from leom.tasks import TASKS


def datasets_root() -> Path:
    from stable_worldmodel.data.utils import get_cache_dir

    return get_cache_dir(None, sub_folder='datasets')


def unpack_zst(archive: Path, out: Path):
    """Extract a .tar.zst with the zstd binary, or the zstandard module."""
    if shutil.which('zstd'):
        proc = subprocess.Popen(['zstd', '-dc', str(archive)], stdout=subprocess.PIPE)
        stream = proc.stdout
    else:
        try:
            import zstandard
        except ImportError:
            raise SystemExit(f'unpacking {archive.name} needs the zstd binary or `pip install zstandard`')
        proc, stream = None, zstandard.ZstdDecompressor().stream_reader(archive.open('rb'))
    with tarfile.open(fileobj=stream, mode='r|') as tar:
        tar.extractall(out, filter='data')
    if proc is not None and proc.wait():
        raise RuntimeError(f'zstd failed on {archive}')


def fetch_dataset(task: str) -> Path:
    t = TASKS[task]
    dest = datasets_root() / t['dataset']
    if dest.exists():
        print(f'[fetch] {task}: have {dest}')
        return dest
    if t['hf'] is None:
        raise SystemExit(f'{task} has no published dataset; collect one with World.collect')
    from huggingface_hub import hf_hub_download, snapshot_download

    repo, path = t['hf']
    stage = dest.parent / f'.download-{repo.replace("/", "--")}'
    print(f'[fetch] {task}: {repo}/{path} -> {dest}')
    if path.endswith('.lance'):
        snapshot_download(repo, repo_type='dataset', allow_patterns=[f'{path}/*'], local_dir=stage)
        (stage / path).rename(dest)
    else:  # an archive holding the dataset file
        archive = Path(hf_hub_download(repo, path, repo_type='dataset', local_dir=stage))
        unpack_zst(archive, stage / 'unpacked')
        (stage / 'unpacked' / t['dataset']).rename(dest)
    shutil.rmtree(stage)
    return dest


def check_dataset(task: str):
    """Open the dataset and confirm it has every column encode and evaluate read."""
    import stable_worldmodel as swm

    t = TASKS[task]
    ds = swm.data.load_dataset(t['dataset'])
    cols = set(ds.column_names)
    need = {'pixels', 'action'}
    for c in t['callables']:
        for arg in c['args'].values():
            if arg.get('in_dataset', True):  # goal_x is column x read at the goal row
                need.add(arg['value'].removeprefix('goal_'))
    if missing := sorted(need - cols):
        raise SystemExit(f'{task}: dataset lacks {missing}; columns: {sorted(cols)}')
    if absent := sorted(set(t['extras']) - cols):
        print(f'[fetch] {task}: warning, no extras {absent} (probes skip them)')
    print(f'[fetch] {task}: {len(ds.lengths)} episodes, {int(sum(ds.lengths))} frames, columns ok')


def fetch_checkpoint(task: str):
    name = TASKS[task]['lewm']
    if name is None:
        print(f'[fetch] {task}: no released LeWM; train one with leom.train_lowlevel')
        return
    print(f'[fetch] {task}: checkpoint {resolve_checkpoint(name)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--no-check', action='store_true', help='skip opening the dataset afterwards')
    args = ap.parse_args()
    fetch_checkpoint(args.task)
    fetch_dataset(args.task)
    if not args.no_check:
        check_dataset(args.task)


if __name__ == '__main__':
    main()
