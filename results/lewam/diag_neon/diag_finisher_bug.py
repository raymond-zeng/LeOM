from pathlib import Path
import numpy as np

EP = Path("results/lewam_cmp/pusht/episodes")
PPU = 40.3

def load(name):
    return np.load(EP / f"{name}.trace.npz")

print("=== 1. CHECK pi_picem_l2_off25_s0 (MODEL CEM WITHOUT ODOM HEAD!) ===")
for nm in ["pi_pi_off25_s0_s0", "pi_picem_l2_off25_s0", "pi_pidirect_off25_s0", "pi_pi_home_off25_s0", "pi_pi_homem_off25_s0"]:
    d = load(nm)
    succ = d["success"].astype(bool)
    eb, eang, ea, dg = d["err_block"], d["err_angle"], d["err_agent"], d["d_goal"]
    blk_ok = (eb < 20) & (eang < np.pi/9)
    fail = ~succ
    f_ok = fail & blk_ok.any(axis=0)
    f_never = fail & (~blk_ok.any(axis=0))
    ok_end = blk_ok[-1, fail].sum()
    print(f"  {nm:24s} | SR={succ.mean()*100:5.1f}% | blk_never={f_never.sum():2d} | f_ok={f_ok.sum():3d} (ok_end={ok_end:2d})")

print("\n=== 2. FINISHER BUG: ok_end & d_goal >= eps (WHY DOESN'T FINISHER FIRE?) ===")
for nm in ["pi_pi_home_off100_s0", "hier_hier_home_off100_s0", "pi_pi_rel_off50_s0", "hier_hier_rel_off50_s0"]:
    d = load(nm)
    eps = float(d["eps"])
    fail = ~d["success"].astype(bool)
    eb, eang, ea, dg = d["err_block"], d["err_angle"], d["err_agent"], d["d_goal"]
    blk_ok = (eb < 20) & (eang < np.pi/9)
    m = fail & blk_ok[-1] & (dg[-1] >= eps)
    if m.sum() == 0:
        continue
    dg_e = dg[-1, m]
    ea_e = ea[-1, m]
    eb_e = eb[-1, m]
    # Check min d_goal while blk_ok
    min_dg = np.array([dg[blk_ok[:, i], i].min() for i in np.nonzero(m)[0]])
    print(f"  {nm:25s} n={m.sum():2d} | dg_end: med={np.median(dg_e):.2f} q25={np.quantile(dg_e,.25):.2f} q75={np.quantile(dg_e,.75):.2f} (<13: {(dg_e<13).mean()*100:.0f}%, <15: {(dg_e<15).mean()*100:.0f}%) | "
          f"min_dg_while_ok med={np.median(min_dg):.2f} | ea_end med={np.median(ea_e):.0f}px | eb_end med={np.median(eb_e):.1f}px")

print("\n=== 3. FINISHER BUG: KNOCKED BLOCKS — WAS HOMING ACTIVE WHEN BLOCK WAS KNOCKED OUT? ===")
for nm in ["pi_pi_home_off25_s0", "pi_pi_homem_off25_s0", "pi_pi_home_off100_s0", "pi_pi_homem_off100_s0", "hier_hier_home_off100_s0", "hier_hier_homem_off100_s0"]:
    d = load(nm)
    fail = ~d["success"].astype(bool)
    eb, eang, hom = d["err_block"], d["err_angle"], d["homing"].astype(bool)
    blk_ok = (eb < 20) & (eang < np.pi/9)
    knocked_ep = fail & blk_ok.any(axis=0) & (~blk_ok[-1])
    # Find transitions blk_ok[t]=True -> blk_ok[t+1]=False in knocked episodes
    trans = blk_ok[:-1, knocked_ep] & (~blk_ok[1:, knocked_ep])
    hom_at_knock = hom[:-1, knocked_ep][trans]
    print(f"  {nm:26s} knocked_ep={knocked_ep.sum():2d} | knock_events={trans.sum():2d} | homing_active_at_knock={hom_at_knock.mean()*100:5.1f}% ({hom_at_knock.sum()}/{len(hom_at_knock)})")

print("\n=== 4. WHY DOES flat_direct_100 / flat_checked_100 STALL INSIDE eps (24 / 41 eps)? ===")
for nm in ["pi_pidirect_off100_s0", "pi_pichecked_off100_s0", "pi_pidirect_off25_s0"]:
    d = load(nm)
    eps = float(d["eps"])
    fail = ~d["success"].astype(bool)
    eb, eang, ea, dg = d["err_block"], d["err_angle"], d["err_agent"], d["d_goal"]
    blk_ok = (eb < 20) & (eang < np.pi/9)
    f_ok = fail & blk_ok[-1] & (dg[-1] < eps)
    if f_ok.sum() == 0:
        continue
    idx = np.nonzero(f_ok)[0]
    # Look at last 5 blocks of these stalled episodes
    cpx = np.linalg.norm(d["cmd"][-5:, idx], axis=-1) * PPU
    ea_last = ea[-1, idx]
    dg_last = dg[-1, idx]
    dea_last5 = (ea[-5, idx] - ea[-1, idx]) / 4.0
    print(f"  {nm:24s} n={f_ok.sum():2d} | ea_end med={np.median(ea_last):4.1f}px (q25={np.quantile(ea_last,.25):4.1f}, q75={np.quantile(ea_last,.75):4.1f}) | "
          f"dg_end med={np.median(dg_last):.2f} | |cmd|_last5 med={np.median(cpx):4.1f}px (<10px: {(cpx<10).mean()*100:.0f}%) | dea/blk={np.median(dea_last5):+4.1f}px")

print("\n=== 5. CHECK IF flat_direct_100 STALLED EPISODES HAVE SMALLER d_goal AT SAME err_agent THAN flat_direct_25 ===")
for nm in ["pi_pidirect_off25_s0", "pi_pidirect_off100_s0", "pi_pichecked_off100_s0"]:
    d = load(nm)
    eps = float(d["eps"])
    done = d["done"].astype(bool)[:-1]
    eb, eang, ea, dg = d["err_block"][:-1], d["err_angle"][:-1], d["err_agent"][:-1], d["d_goal"][:-1]
    m = (~done) & (eb < 20) & (eang < np.pi/9) & (ea >= 30) & (ea < 60) & (dg < eps)
    cpx = (np.linalg.norm(d["cmd"][:-1], axis=-1) * PPU)[m]
    dea = (d["err_agent"][:-1] - d["err_agent"][1:])[m]
    print(f"  {nm:24s} [blk_ok, ea 30-60, dg<eps] n={m.sum():3d} | dg med={np.median(dg[m]):.2f} | ea med={np.median(ea[m]):.1f} | eb med={np.median(eb[m]):.1f} | |cmd| med={np.median(cpx):.1f} (<10px: {(cpx<10).mean()*100:.0f}%) | dea med={np.median(dea):+.1f}")
