"""Run from staging after parity jobs, or locally after downloading eval/."""

import json
from pathlib import Path
import numpy as np
from scripts.review_pairs import compare


def main():
    root = Path('phase1/eval')
    if not root.is_dir():
        root = Path('results/phase1/eval')

    def read(arm):
        (path,) = (root / arm / 'pusht/episodes').glob('*.json')
        data = json.loads(path.read_text())
        if len(data['episode_successes']) != 1000:
            raise ValueError(path)
        return data

    runs = {k: read(k) for k in ['flat1', 'flat8', 'stale', 'adapted', 'control', 'render_fixed']}
    for a, b in [
        ('flat8', 'flat1'),
        ('stale', 'flat8'),
        ('adapted', 'flat8'),
        ('stale', 'adapted'),
        ('control', 'flat1'),
        ('render_fixed', 'control'),
    ]:
        compare(a + ' minus ' + b, runs[a], runs[b])
    # Apply one common pre-action mask to both diagnostic arms.
    (trace,) = (root / 'control/pusht/episodes').glob('*.trace.npz')
    with np.load(trace) as data:
        near = data['d_goal'][0] < 15
        assert np.array_equal(data['episodes'], runs['control']['episodes'])
        assert np.array_equal(data['starts'], runs['control']['starts'])

    def subset(run):
        return {
            k: np.asarray(run[k])[near].tolist() for k in ('episodes', 'starts', 'episode_successes')
        }

    if near.any():
        compare(
            'render minus control initially near', subset(runs['render_fixed']), subset(runs['control'])
        )
    if Path('results/pillars').exists():
        for k, tag in [
            ('flat1', 'pi_exp1_flow_pi_m1'),
            ('stale', 'hier_exp1'),
            ('adapted', 'hier_exp2_adapt_om_flow_pi_m8'),
        ]:
            (path,) = Path('results/pillars/pusht/episodes').glob(tag + '*150*.json')
            compare(k + ' minus archive', runs[k], json.loads(path.read_text()))


if __name__ == '__main__':
    main()
