"""Verify the entire paired campaign before training or analyzing exported models."""

import json
import sys
from pathlib import Path
from leom.collect_branches import validate_shard, sha

ROOT = Path('phase1/cohort')


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def exports(root):
    cfg = json.loads(Path('configs/branches/phase1-predict.json').read_text())
    paths = {}
    for name, path in cfg['options'].items():
        dirs = list((root / 'exports' / name).glob('*'))
        if len(dirs) != 1:
            raise ValueError(f'ambiguous export for {name}')
        paths[name] = (dirs[0], sha(path))
    return paths


def check(root, models):
    run = json.loads((root / 'run.json').read_text())
    entries = rows(root / 'anchors.jsonl')
    ids = {e['anchor_id'] for e in entries}
    if not len(entries) == len(ids) == len({e['episode'] for e in entries}) == 200 or ids != {
        p.parent.name for p in (root / 'anchors').glob('*/complete.json')
    }:
        raise ValueError('expected 200 published anchors in distinct episodes')
    hier = 0
    for e in entries:
        key = e['anchor_id']
        p = root / 'anchors' / key
        validate_shard(p, run['run_id'])
        b = rows(p / 'branches.jsonl')
        if (
            len(b) != 96
            or sum(r['reused_mse'] for r in b) != 24
            or e['remaining'] < 80
            or not 0 < e['inclusion_probability'] <= 1
        ):
            raise ValueError(key)
        if (p / 'hier.jsonl').exists() != e['hier_subset']:
            raise ValueError(key)
        for arm in ['continuations', 'hier'] if e['hier_subset'] else ['continuations']:
            for r, c in zip(b, rows(p / (arm + '.jsonl')), strict=True):
                if r['branch_id'] != c['branch_id'] or r['steps'] + c['extra_steps'] > e['remaining']:
                    raise ValueError(key)
                hier += int(arm == 'hier')
        for name, (dest, checksum) in models.items():
            validate_shard(dest / key, dest.name)
            m = json.loads((dest / key / 'complete.json').read_text())
            if (m['anchor_id'], m['model'], m['checkpoint_sha256'], m['source_manifest']) != (
                key,
                name,
                checksum,
                sha(p / 'complete.json'),
            ):
                raise ValueError(key)
    if hier != 4800:
        raise ValueError('hierarchical subset incomplete')
    print('verified 200 anchors, 19200 interventions, 4800 hierarchical rows, exports', list(models))


if __name__ == '__main__':
    check(ROOT, exports(ROOT) if '--exports' in sys.argv else {})
