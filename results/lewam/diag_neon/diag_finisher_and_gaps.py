import json
from pathlib import Path
import numpy as np

EP = Path("results/lewam_cmp/pusht/episodes")
PPU = 40.3

def load(name):
    return np.load(EP / f"{name}.trace.npz")

print("=== 1. CHECK RUN CONFIGS (p_direct, finisher, etc.) FROM JSON ===")
for nm in ["hier_hier_rel_off25_s0", "hier_hier_pidirect_off25_s0", "hier_hier_pidirect_off100_s0", "hier_hier_home_off100_s0", "pi_pi_home_off100_s0", "pi_pidirect_off100_s0"]:
    with open(EP / f"{nm}.json") as f:
        row = json.load(f)["row"]
    keep = {k: row[k] for k in row if k in ("method", "goal_offset", "budget", "success_rate", "p_direct", "score", "search", "homing_blocks", "finisher", "odom", "heads", "direct", "hops", "arrived", "timeout")}
    print(f"  {nm}: {keep}")

print("\n=== 2. DISSECTING blk_ever_ok FAILURES (THE FINISHER BUG IN GENERAL!) ===")
for nm in [
    "pi_pi_off25_s0_s0", "pi_pidirect_off25_s0", "pi_pi_home_off25_s0", "pi_pi_homem_off25_s0",
    "pi_pidirect_off100_s0", "pi_pichecked_off100_s0", "pi_pi_home_off100_s0", "pi_pi_homem_off100_s0",
    "hier_hier_rel_off25_s0", "hier_hier_pidirect_off25_s0",
    "hier_hier_pidirect_off100_s0", "hier_hier_home_off100_s0", "hier_hier_homem_off100_s0",
]:
    d = load(nm)
    eps = float(d["eps"])
    succ = d["success"].astype(bool)
    fail = ~succ
    eb, eang, ea, dg = d["err_block"], d["err_angle"], d["err_agent"], d["d_goal"]
    blk_ok = (eb < 20.0) & (eang < np.pi / 9.0)
    ever_ok = blk_ok.any(axis=0)
    f_ok = fail & ever_ok
    if f_ok.sum() == 0:
        continue
    # At the FIRST block where blk_ok holds in these failed episodes:
    t_first = blk_ok[:, f_ok].argmax(axis=0)
    idx = np.nonzero(f_ok)[0]
    T = dg.shape[0]
    rem_blocks = T - 1 - t_first
    dg_first = dg[t_first, idx]
    ea_first = ea[t_first, idx]
    # At the END of episode:
    ok_end = blk_ok[-1, idx]
    dg_end = dg[-1, idx]
    ea_end = ea[-1, idx]
    eb_end = eb[-1, idx]
    # Ever inside eps AFTER t_first?
    in_eps_after = np.array([(dg[tf:, i] < eps).any() for tf, i in zip(t_first, idx)])
    # Homing active after t_first?
    hom_frac = np.nan
    if "homing" in d.files:
        hom = d["homing"].astype(bool)
        hom_frac = np.mean([hom[tf:, i].any() for tf, i in zip(t_first, idx)]) * 100
    # Min err_agent reached while blk_ok holds:
    min_ea_while_ok = np.array([ea[blk_ok[:, i], i].min() for i in idx])
    # Min err_pos reached:
    min_ep = d["err_pos"][:, idx].min(axis=0)
    # Categorize f_ok failures:
    # (1) Knocked block back out (~ok_end)
    # (2) Still ok_end, NEVER entered d_goal < eps after t_first
    # (3) Still ok_end, entered d_goal < eps, ran out of time (rem_blocks <= 2)
    # (4) Still ok_end, entered d_goal < eps, had >= 3 blocks left, still ea_end >= 20
    c_knocked = (~ok_end).sum()
    c_out_eps = (ok_end & (~in_eps_after)).sum()
    c_late = (ok_end & in_eps_after & (rem_blocks <= 2)).sum()
    c_stalled = (ok_end & in_eps_after & (rem_blocks >= 3)).sum()
    print(f"  {nm:29s} | f_ok={f_ok.sum():3d}: knocked={c_knocked:2d}, ok_end&dg>=eps={c_out_eps:2d}, late(<=2blk)={c_late:2d}, stalled(>=3blk&dg<e)={c_stalled:2d} | "
          f"ea_end_med(ok)={np.median(ea_end[ok_end]) if ok_end.any() else np.nan:4.1f}px | hom_any={hom_frac:4.0f}%")

print("\n=== 3. WHY DOES HOMING GAIN DIFFER: flat_home vs flat_direct vs flat_checked (blk_ok & ea>=20 & dg<eps) ===")
for off, names in [
    (25, ["pi_pi_off25_s0_s0", "pi_pidirect_off25_s0", "pi_pichecked_off25_s0", "pi_pi_home_off25_s0", "pi_pi_homem_off25_s0"]),
    (100, ["pi_pidirect_off100_s0", "pi_pichecked_off100_s0", "pi_pi_home_off100_s0", "pi_pi_homem_off100_s0"]),
]:
    print(f"\n--- Offset {off}: when blk_ok & d_goal < eps & not done ---")
    for nm in names:
        d = load(nm)
        eps = float(d["eps"])
        done = d["done"].astype(bool)[:-1]
        eb, eang, ea, dg = d["err_block"][:-1], d["err_angle"][:-1], d["err_agent"][:-1], d["d_goal"][:-1]
        m = (~done) & (eb < 20) & (eang < np.pi/9) & (dg < eps)
        dea = (d["err_agent"][:-1] - d["err_agent"][1:])
        deb = (d["err_block"][:-1] - d["err_block"][1:])
        # Breakdown by err_agent bin!
        parts = []
        for lo, hi in [(15, 30), (30, 60), (60, 120), (120, 999)]:
            mb = m & (ea >= lo) & (ea < hi)
            if mb.sum() < 5:
                continue
            cpx = (np.linalg.norm(d["cmd"][:-1], axis=-1) * PPU)[mb].mean() if "cmd" in d.files else np.nan
            hom = d["homing"][:-1][mb].mean() * 100 if "homing" in d.files else np.nan
            knock = (d["err_block"][1:][mb] >= 20).mean() * 100
            parts.append(f"[{lo}-{hi}: n={mb.sum():3d} dea={dea[mb].mean():+4.1f} cmd={cpx:4.1f} hom={hom:3.0f}% knk={knock:2.0f}%]")
        print(f"  {nm:24s} | " + " ".join(parts))

print("\n=== 4. IN HIERARCHY: WHEN blk_ok & dg < eps, WHAT IS d_cmd_goal AND d_cmd? ===")
for nm in ["hier_hier_rel_off25_s0", "hier_hier_pidirect_off25_s0", "hier_hier_pidirect_off100_s0", "hier_hier_home_off100_s0"]:
    d = load(nm)
    eps = float(d["eps"])
    done = d["done"].astype(bool)[:-1]
    eb, eang, ea, dg = d["err_block"][:-1], d["err_angle"][:-1], d["err_agent"][:-1], d["d_goal"][:-1]
    dc, dcg = d["d_cmd"][:-1], d["d_cmd_goal"][:-1]
    m = (~done) & (eb < 20) & (eang < np.pi/9) & (ea >= 20) & (dg < eps)
    print(f"  {nm:29s} n={m.sum():4d} | d_cmd med={np.median(dc[m]):4.1f} (<eps: {(dc[m]<eps).mean()*100:4.1f}%) | "
          f"d_cmd_goal med={np.median(dcg[m]):4.1f} (==0: {(dcg[m]<1e-3).mean()*100:4.1f}%, <5: {(dcg[m]<5).mean()*100:4.1f}%) | "
          f"pred_p med={np.median(d['pred_p'][:-1][m]):.2f}")
