"""Encode a dataset once with the frozen LeWM encoder (latent cache).

    uv run python -m leom.encode --task pusht --out latents/pusht.pt
    uv run python -m leom.encode --task pusht --lewm runs/pusht/lowlevel_idm --out latents/pusht_idm.pt

Datasets resolve like stable-worldmodel's: a local path, a name under
$STABLEWM_HOME/datasets, or an HF repo id (galilai-group/lewm-pusht).
"""

import argparse
import json
import time

from leom.data import add_split_args, resolve_split
from leom.common import pick_device
from leom.data import encode_dataset
from leom.lowlevel import load_lewm, resolve_checkpoint
from leom.tasks import TASKS


def open_dataset(name, extras=()):
    import stable_worldmodel as swm

    probe = swm.data.load_dataset(name)
    cols = set(probe.column_names)
    keys = [k for k in ('pixels', 'action', *extras) if k in cols]
    missing = [k for k in ('pixels', 'action') if k not in cols]
    if missing:
        raise KeyError(f'{name} has no {missing}; columns: {sorted(cols)}')
    return swm.data.load_dataset(name, keys_to_load=keys), keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='pusht', choices=sorted(TASKS))
    ap.add_argument('--dataset', help='override the task dataset')
    ap.add_argument('--lewm', help='checkpoint: HF repo id or run dir')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-episodes', type=int)
    ap.add_argument('--chunk', type=int, default=512)
    ap.add_argument('--device', default='auto')
    add_split_args(ap, add_frac=True)
    ap.add_argument('--backbone-exposure', choices=['train_only', 'full_dataset', 'unknown'],
                    default='unknown', help='Declared backbone training exposure')
    ap.add_argument('--train-normalization', action='store_true')
    args = ap.parse_args()
    split_kw = resolve_split(args, args.dataset or TASKS[args.task]['dataset'])

    task = TASKS[args.task]
    lewm = args.lewm or task['lewm']
    if lewm is None:
        raise SystemExit(f'{args.task} has no released LeWM; train one with leom.train_lowlevel')
    cfg = json.loads((resolve_checkpoint(lewm).parent / 'config.json').read_text())
    provenance = cfg.get('leom_training')
    if provenance:
        if provenance['split_sha256'] and provenance['split_sha256'] != args.split_sha256:
            raise ValueError('scratch checkpoint requires its training split manifest')
        args.backbone_exposure = provenance['backbone_exposure']
        args.train_normalization = provenance['normalization_provenance'] == 'manifest_train_rows'
    elif args.backbone_exposure == 'train_only':
        raise ValueError('cannot certify a checkpoint without training provenance')
    dev = pick_device(args.device)
    ll = load_lewm(lewm, frameskip=task['frameskip'], device=dev)
    ds, keys = open_dataset(args.dataset or task['dataset'], task['extras'])
    print(f'[encode] {len(ds.lengths)} episodes, keys {keys}, device {dev}')
    t0 = time.time()
    out = encode_dataset(ll, ds, args.out, extra_keys=[k for k in keys if k not in ('pixels', 'action')],
                         max_episodes=args.max_episodes, chunk=args.chunk,
                         manifest=split_kw['manifest'], backbone_exposure=args.backbone_exposure,
                         train_normalization=args.train_normalization)
    print(f'[encode] {len(out["z"])} frames -> {args.out} in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
