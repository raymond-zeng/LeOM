"""Paired comparison of LeWAM runs (eval_pairs.py output) against LeOM per-episode JSONs on the same pairs."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

LEWAM = Path(sys.argv[1])
OM = Path("/Users/raymondzeng/Documents/LeOM/results/om_ablation/pusht/episodes")
PREV = Path("/private/tmp/claude-501/-Users-raymondzeng-Documents-LeOM/6c8b3773-e51b-443e-b531-eb10ec080995/scratchpad/prev_eps")


def load(path):
    d = json.loads(Path(path).read_text())
    return np.asarray(d["episodes"]), np.asarray(d["starts"]), np.asarray(d["episode_successes"])


def paired(name_a, a, name_b, b):
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    print(f"  {name_a} {100 * a.mean():.1f} vs {name_b} {100 * b.mean():.1f}: diff {100 * (a.mean() - b.mean()):+.1f}, "
          f"only-{name_a} {only_a}, only-{name_b} {only_b}, both {int((a & b).sum())}, neither {int((~a & ~b).sum())}, p={p:.3g}")


for off in (100, 150):
    print(f"offset {off}")
    refs = {
        "hier": OM / f"hier_ctl_om_fm_hilbert_landing_nofb_off{off}_s0_s0.json",
        "flat_pi": PREV / f"pi_pi_off{off}_s0_s0.json",
        "proposer": PREV / f"proposer_fm_proposer_off{off}_snap0_s0_s0.json",
    }
    ref = {}
    for name, path in refs.items():
        ep, st, su = load(path)
        ref[name] = (ep, st, su.astype(bool))
    runs = {}
    for mode in ("policy", "plan"):
        path = LEWAM / f"{mode}_off{off}.json"
        if not path.exists():
            print(f"  missing {path.name}")
            continue
        d = json.loads(path.read_text())
        done = np.array([s is not None for s in d["episode_successes"]])
        idx = np.asarray(d["idx"])[done]
        su = np.array([bool(s) for s in np.asarray(d["episode_successes"], dtype=object)[done]])
        ep, st = np.asarray(d["episodes"])[done], np.asarray(d["starts"])[done]
        runs[mode] = (idx, ep, st, su)
        print(f"  lewam_{mode}: {100 * su.mean():.1f}% over {len(su)} ({(~done).sum()} not run), wall {d['wall_s']:.0f}s")
    for mode, (idx, ep, st, su) in runs.items():
        for name, (rep, rst, rsu) in ref.items():
            assert (rep[idx] == ep).all() and (rst[idx] == st).all(), (mode, name)
            paired(f"lewam_{mode}", su, name, rsu[idx])
    if len(runs) == 2 and len(runs["policy"][0]) == len(runs["plan"][0]):
        paired("lewam_plan", runs["plan"][3], "lewam_policy", runs["policy"][3])
        either = runs["plan"][3] | ref["hier"][2][runs["plan"][0]]
        print(f"  solved by lewam_plan or hier: {100 * either.mean():.1f}%")
