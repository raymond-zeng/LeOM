"""Compare first commands at matched states before any further PACE runs."""
import json
from pathlib import Path

import numpy as np

from scripts.phase2_report import STAGE, OUT, weights

DEST = Path("results/phase3")


def first(directory):
    with np.load(directory / "hops.npz") as h:
        start = h["block"] == 0
        np.testing.assert_array_equal(h["lane"][start], np.arange(1000))
        use = start & ~h["snap"]
        assert use.sum() == 996 and h["complete"][use].all()
        assert (h["slot"][use] >= 0).all()
        idx = h["lane"][use]
        obs = dict(blocks=h["steps"][use] / 5, predicted_failure_pct=100*h["p_fail"][use],
                   timeout_pct=100*h["timeout"][use], progress=h["realized"][use],
                   progress_error=h["realized_minus_predicted"][use],
                   direct_pct=100*h["direct_selection"][use])
    return json.loads((directory/"episodes.json").read_text()), idx, obs


def main():
    a, i, x = first(OUT / "nominal/ens_s768_k1_om_om")
    b, j, y = first(STAGE / "ens_s768_k5_om_om")
    np.testing.assert_array_equal(i, j)
    for k in ("episodes", "starts", "split_sha256", "hashes"):
        assert a[k] == b[k]
    assert {k:v for k,v in a["cfg"].items() if k!="n_hops"} == {
        k:v for k,v in b["cfg"].items() if k!="n_hops"}
    episodes = np.array(a["episodes"])[i]
    w = weights(episodes)
    report = dict(n=len(i), clusters=len(set(episodes)))
    for k in x:
        d = y[k].astype(float) - x[k]
        report[k] = dict(k1=float(x[k].mean()), k5=float(y[k].mean()),
                         delta=float(d.mean()), ci=np.quantile(w@d, [.025,.975]).tolist())
    report['timeouts_only_k1'] = int(((x['timeout_pct']>0)&(y['timeout_pct']==0)).sum())
    report['timeouts_only_k5'] = int(((y['timeout_pct']>0)&(x['timeout_pct']==0)).sum())
    for name, obs in [('k1',x),('k5',y)]:
        report[name+'_progress_per_block'] = float(obs['progress'].sum()/obs['blocks'].sum())
        report[name+'_block_counts'] = np.bincount(obs['blocks'].astype(int), minlength=9)[1:].tolist()
    result = json.dumps(report, indent=2)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'first.json').write_text(result+'\n')
    print(result)


if __name__ == '__main__':
    main()
