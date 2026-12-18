"""Write an immutable episode partition from the raw dataset metadata."""
import argparse
import json
from pathlib import Path

from leom.data import build_manifest, episode_columns
from leom.tasks import TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=sorted(TASKS), required=True)
    parser.add_argument('--dataset')
    parser.add_argument('--dataset-revision', required=True, help='Immutable source revision or content digest')
    parser.add_argument('--split-seed', type=int, default=0)
    parser.add_argument('--frac', type=float, default=1.)
    parser.add_argument('--val-frac', type=float, default=.05)
    parser.add_argument('--cal-count', type=int, default=0, help='Length-stratified holdout from non-validation episodes')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import stable_worldmodel as swm

    name = args.dataset or TASKS[args.task]['dataset']
    ds = swm.data.load_dataset(name)
    manifest = build_manifest(*episode_columns(ds), args.task, name, args.dataset_revision,
                              args.split_seed, args.frac, args.val_frac, cal_count=args.cal_count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')
    print(manifest['split_sha256'], 'train', len(manifest['train_ids']), 'cal', args.cal_count, 'val', len(manifest['val_ids']))


if __name__ == '__main__':
    main()
