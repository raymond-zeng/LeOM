"""Image-space reset control, exact deterministic replay audit and task eligibility."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from PIL import Image
from leom.branch_replay import Anchor, make_env, reset
from leom.data import read_manifest, episode_columns, verify_population


def main():
    import stable_worldmodel as swm

    m = read_manifest('splits/pusht-v1.json')
    ds = swm.data.load_dataset(m['dataset_id'])
    ep, t = episode_columns(ds)
    verify_population(m, ep, t)
    ids, counts = np.unique(ep[np.isin(ep, m['val_ids'])], return_counts=True)
    source = Path('results/branches/pusht-replica/anchors')
    out = Path('phase1/diagnostics')
    out.mkdir(parents=True, exist_ok=True)
    windows = {int(i): int(n) - 150 for i, n in zip(ids, counts) if n > 150}
    print('eligible', len(windows), 'windows', sum(windows.values()))
    (out / 'windows.json').write_text(json.dumps(windows))
    report = {}
    env = make_env()
    hist = Counter()
    for path in sorted(source.glob('*/complete.json')):
        p = path.parent
        rows = [json.loads(line) for line in (p / 'branches.jsonl').read_text().splitlines()]
        for r in rows:
            if r['controller'] == 'm8' and r['candidate']:
                hist['inside' if r['started_inside_eps'] else 'outside', r['m8_blocks']] += 1
        with np.load(p / 'endpoints.npz') as data:
            mismatch = {}
            for key in data.files:
                for slot in range(8):
                    indices = [
                        r['row'] for r in rows if r['candidate'] == slot and r['controller'] == 'mse'
                    ]
                    x = data[key][indices]
                    if len(x) != 4 or not np.array_equal(x, np.repeat(x[:1], 4, axis=0), equal_nan=True):
                        mismatch.setdefault(key, []).append(slot)
        meta = json.loads((p / 'reset.json').read_text())
        with np.load(p / 'anchor.npz') as data:
            state = data['reset_state'].astype(float)
            env.reset(seed=meta['reset_seed'])
            state[:2] -= state[5:7] * env.unwrapped.dt
            reset(
                env,
                Anchor(p.name, meta['reset_seed'], state, data['goal_state'], None, None, None, None, 0),
            )
            original = data['initial_rgb']
            rendered = env.render()
            diff = rendered.astype(np.int16) - original.astype(np.int16)
            np.savez_compressed(out / (p.name + '.npz'), signed_rgb=diff)
            maps = [np.clip(np.abs(diff[:, :, j]) * 8, 0, 255).astype('uint8') for j in range(3)]
            Image.fromarray(np.hstack(maps)).save(out / (p.name + '.png'))
            report[p.name] = dict(
                mse_mismatch=mismatch,
                l1=float(abs(diff).mean()),
                per_channel=abs(diff).mean((0, 1)).tolist(),
                changed_pixel_fraction=float((diff != 0).any(2).mean()),
            )
    env.close()
    summary = dict(
        anchors=report,
        m8_blocks={k: {i: v for (s, i), v in hist.items() if s == k} for k in ('inside', 'outside')},
    )
    print(json.dumps(summary))
    (out / 'report.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
