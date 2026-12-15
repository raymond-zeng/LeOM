import json
from pathlib import Path
import numpy as np

EP_DIR = Path("results/lewam_cmp/pusht/episodes")
ALT_HIER100 = Path("results/fail_diag/pusht/episodes/hier_ctl_fail_fm_hilbert_landing_nofb_off100_p1_s0_s0.trace.npz")

RUNS = [
    # Flat
    ("flat_rel_25", EP_DIR / "pi_pi_off25_s0_s0.trace.npz"),
    ("flat_direct_25", EP_DIR / "pi_pidirect_off25_s0.trace.npz"),
    ("flat_checked_25", EP_DIR / "pi_pichecked_off25_s0.trace.npz"),
    ("flat_home_25", EP_DIR / "pi_pi_home_off25_s0.trace.npz"),
    ("flat_homem_25", EP_DIR / "pi_pi_homem_off25_s0.trace.npz"),
    ("flat_rel_50", EP_DIR / "pi_pi_rel_off50_s0.trace.npz"),
    ("flat_direct_50", EP_DIR / "pi_pidirect_off50_s0.trace.npz"),
    ("flat_direct_100", EP_DIR / "pi_pidirect_off100_s0.trace.npz"),
    ("flat_checked_100", EP_DIR / "pi_pichecked_off100_s0.trace.npz"),
    ("flat_home_100", EP_DIR / "pi_pi_home_off100_s0.trace.npz"),
    ("flat_homem_100", EP_DIR / "pi_pi_homem_off100_s0.trace.npz"),
    ("flat_direct_150", EP_DIR / "pi_pidirect_off150_s0.trace.npz"),
    ("flat_home_150", EP_DIR / "pi_pi_home_off150_s0.trace.npz"),
    # Hier
    ("hier_rel_25", EP_DIR / "hier_hier_rel_off25_s0.trace.npz"),
    ("hier_direct_25", EP_DIR / "hier_hier_pidirect_off25_s0.trace.npz"),
    ("hier_rel_50", EP_DIR / "hier_hier_rel_off50_s0.trace.npz"),
    ("hier_direct_50", EP_DIR / "hier_hier_pidirect_off50_s0.trace.npz"),
    ("hier_rel_100_p1", ALT_HIER100),
    ("hier_direct_100", EP_DIR / "hier_hier_pidirect_off100_s0.trace.npz"),
    ("hier_home_100", EP_DIR / "hier_hier_home_off100_s0.trace.npz"),
    ("hier_homem_100", EP_DIR / "hier_hier_homem_off100_s0.trace.npz"),
    ("hier_direct_150", EP_DIR / "hier_hier_pidirect_off150_s0.trace.npz"),
    ("hier_home_150", EP_DIR / "hier_hier_home_off150_s0.trace.npz"),
]

print(f"{'name':18s} {'T':>3s} {'N':>4s} {'SR%':>6s} {'fail':>4s} | {'blk_ok_end':>10s} {'blk_ever_ok':>11s} {'blk_never':>9s} | {'d_goal<eps_ever':>15s} {'d_goal<eps_fail':>15s} | {'has_cmd':>7s} {'eps':>6s}")
print("-" * 125)

for name, path in RUNS:
    if not path.exists():
        print(f"{name:18s} MISSING")
        continue
    d = np.load(path)
    succ = d["success"].astype(bool)
    T, N = d["d_goal"].shape
    eps = float(d["eps"])
    err_b = d["err_block"]
    err_ang = d["err_angle"]
    err_a = d["err_agent"]
    d_goal = d["d_goal"]
    done = d["done"].astype(bool)

    # Block placed: err_block < 20 and err_angle < pi/9 (20 deg)
    blk_ok = (err_b < 20.0) & (err_ang < np.pi / 9.0)
    # Note: in failed episodes, done is False throughout (or maybe at the very end? let's check)
    fail = ~succ
    blk_ok_end = blk_ok[-1, fail].sum()
    blk_ever_ok = blk_ok[:, fail].any(axis=0).sum()
    blk_never = fail.sum() - blk_ever_ok
    near_ever = (d_goal < eps).any(axis=0).mean() * 100
    near_fail = (d_goal[:, fail] < eps).any(axis=0).mean() * 100 if fail.any() else 0.0
    has_cmd = "cmd" in d.files
    print(f"{name:18s} {T:3d} {N:4d} {succ.mean()*100:6.1f} {fail.sum():4d} | {blk_ok_end:10d} {blk_ever_ok:11d} {blk_never:9d} | {near_ever:14.1f}% {near_fail:14.1f}% | {str(has_cmd):>7s} {eps:6.2f}")

# Check pairing at each offset
print("\nPairing check:")
for off, names in [
    (25, ["flat_rel_25", "flat_direct_25", "flat_home_25", "hier_rel_25", "hier_direct_25"]),
    (50, ["flat_rel_50", "flat_direct_50", "hier_rel_50", "hier_direct_50"]),
    (100, ["flat_direct_100", "flat_home_100", "hier_rel_100_p1", "hier_direct_100", "hier_home_100"]),
]:
    paths = dict(RUNS)
    ref = np.load(paths[names[0]])
    for nm in names[1:]:
        cur = np.load(paths[nm])
        eq_ep = np.array_equal(ref["episodes"], cur["episodes"])
        eq_st = np.array_equal(ref["starts"], cur["starts"])
        if not (eq_ep and eq_st):
            print(f"  off {off}: {names[0]} vs {nm} MISMATCH (ep={eq_ep}, st={eq_st})")
    print(f"  off {off}: checked {names}")
