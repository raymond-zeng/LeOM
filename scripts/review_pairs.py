"""Reproduce exploratory PushT comparisons from archived JSON. Run from repo root."""
import json
from pathlib import Path
import numpy as np


def read(suite, pattern):
    path, = Path('results', suite, 'pusht').glob(pattern)
    return json.loads(path.read_text())


def compare(label, a, b):
    for key in ('episodes', 'starts', 'goal_episodes', 'goal_starts'):
        assert a.get(key) == b.get(key), key
    x, y = [np.asarray(r['episode_successes'], dtype=int) for r in (a, b)]
    _, group, n = np.unique(a['episodes'], return_inverse=True, return_counts=True)
    delta = np.bincount(group, weights=x-y)
    rng = np.random.default_rng(2026)
    draws = []
    for _ in range(100):
        j = rng.integers(len(n), size=(100, len(n)))
        draws.extend(delta[j].sum(1) / n[j].sum(1))
    print(label, len(x), len(n), 'rates, delta, CI, equal-episode delta (percent)',
          np.round(np.r_[x.mean(), y.mean(), (x-y).mean(), np.quantile(draws,[.025,.975]),
                         (delta/n).mean()]*100, 2), 'wins/losses', sum(x>y), sum(x<y))


if __name__ == '__main__':
    flat, global8, stale, adapt, snap, local8, odom = [
        read('pillars', 'episodes/'+tag+'*150*.json') for tag in
        ('pi_exp1_flow_pi_m1','pi_exp1_flow_pi_m8','hier_exp1','hier_exp2_adapt_om_flow_pi_m1',
         'hier_exp2b_adapt_om_flow_pi_m1_gsnap_off','hier_exp2_adapt_om_flow_pi_m8','hier_exp2b*odom')]
    for name, a, b in [('adapt-flat',adapt,flat),('global8-flat',global8,flat),
                       ('snap-adapt',snap,adapt),('local8-snap',local8,snap),
                       ('odom-snap',odom,snap),('stale-local8',stale,local8),
                       ('stale-LeWAM',stale,read('lewam','plan_off150.json'))]:
        compare(name,a,b)
    for h in (100,150):
        land, cmd = [read('om_ablation',f'episodes/*hilbert_{s}_nofb_off{h}*.json')
                     for s in ('landing','commanded_wfail')]
        compare(f'land-cmd{h}',land,cmd)
        print([(r['row']['n_hops_plan'],r['row']['p_direct'],r['row']['real_hop_success']) for r in (land,cmd)])
    trace, = Path('results/pillars/pusht/episodes').glob('*gsnap_off150*.trace.npz')
    with np.load(trace) as t:
        c = t['d_cmd_goal'][:-1]
        gap = t['d_goal'][1:] - c
        ok = t['closed'][1:] & ~t['done'][:-1] & t['arrived'][1:]
        for label, mask in [('all',ok), ('goal',ok & (c<1e-5)), ('other',ok & (c>=1e-5))]:
            v = gap[mask]
            print(label, v.size, v.mean(), np.mean(v>0))
