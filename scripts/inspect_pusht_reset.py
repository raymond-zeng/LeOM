"""Independent reset-only probe on archived starts. No controller is evaluated."""

from dataclasses import replace
import argparse
import json
from pathlib import Path

import numpy as np

from leom.branch_replay import Anchor, inspect_reset, make_env
from leom.common import pick_device
from leom.data import read_manifest
from leom.lowlevel import load_lewm


def main():
    import stable_worldmodel as swm
    from stable_worldmodel.world.world import _extract_init_goal

    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    m = read_manifest(args.manifest)
    ds = swm.data.load_dataset(m['dataset_id'])
    ll = load_lewm('quentinll/lewm-pusht', device=pick_device(args.device))
    (archive,) = Path('results/om_ablation/pusht/episodes').glob('*hilbert_landing_nofb_off150*.json')
    d = json.loads(archive.read_text())
    env = make_env()
    seen = set()
    try:
        for i in np.random.default_rng(0).permutation(len(d['starts'])):
            ep, step = d['episodes'][i], d['starts'][i]
            if ep in seen:
                continue
            if ep not in m['val_ids']:
                raise ValueError('unexpected validation episode')
            seen.add(ep)
            src, goal, _ = _extract_init_goal(ds, [ep], [step], 150)
            a = Anchor(
                str(i),
                int(np.asarray(src.get('seed', [0])).flatten()[0]),
                src['state'][0],
                goal['goal_state'][0],
                src['pixels'][0],
                goal['goal'][0],
                None,
                None,
                300,
            )
            base = inspect_reset(env,a,ll)
            state = a.state.astype(float)
            state[:2] -= state[5:7]*env.unwrapped.dt
            counter = inspect_reset(env,replace(a,state=state),ll)
            print(json.dumps(dict(episode=ep,start=step,reset_seed=a.reset_seed,
                                  compensated_gap=counter['dataset_sim_latent_l2'],
                                  compensated_position_delta=(np.array(counter['initial_bodies'])[:,:2].flatten()-a.state[:4]).tolist(),
                                  **base)),flush=True)
            if len(seen) == 4:
                break
    finally:
        env.close()


if __name__ == '__main__':
    main()
