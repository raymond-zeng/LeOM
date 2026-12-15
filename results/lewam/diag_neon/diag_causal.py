from pathlib import Path
import numpy as np

EP = Path("results/lewam_cmp/pusht/episodes")
PPU = 40.3

def load(name):
    return np.load(EP / f"{name}.trace.npz")

print("=== 1. CAUSAL SPLIT: EPISODES BY WHETHER THEY EVER HIT d_cmd < eps BEFORE t (HIER) ===")
for off, nm_a, nm_b in [
    (25, "hier_hier_rel_off25_s0", "hier_hier_pidirect_off25_s0"),
    (50, "hier_hier_rel_off50_s0", "hier_hier_pidirect_off50_s0"),
    (100, "hier_hier_home_off100_s0", "hier_hier_pidirect_off100_s0"),
]:
    da, db = load(nm_a), load(nm_b)
    eps = float(da["eps"])
    T, N = da["d_goal"].shape
    print(f"\n--- Hier offset {off} ({nm_a} vs {nm_b}) ---")

    # For each episode, find first t where d_cmd < eps while eb >= 20 (or while not done)
    def first_near(d):
        hit = (~d["done"].astype(bool)) & (d["d_cmd"] < eps) & (d["err_block"] >= 20)
        any_hit = hit.any(axis=0)
        first_t = np.where(any_hit, hit.argmax(axis=0), T)
        return any_hit, first_t

    ha, ta = first_near(da)
    hb, tb = first_near(db)
    # Also check: at t=0, d_cmd[0] is identical! Split episodes by d_cmd[0] < eps vs >= eps!
    dc0_near = (da["d_cmd"][0] < eps) & (da["err_block"][0] >= 20)
    dc0_far = (da["d_cmd"][0] >= eps) & (da["err_block"][0] >= 20)
    for lbl, m in [
        ("Start eb>=20 & d_cmd[0] < eps", dc0_near),
        ("Start eb>=20 & d_cmd[0] >= eps", dc0_far),
        ("Start eb<20 (block already ok)", da["err_block"][0] < 20),
    ]:
        sa = da["success"][m].mean() * 100
        sb = db["success"][m].mean() * 100
        # blk_never
        def blk_never(d):
            ok = (d["err_block"] < 20) & (d["err_angle"] < np.pi/9)
            return (~d["success"].astype(bool)) & (~ok.any(axis=0))
        bna = blk_never(da)[m].sum()
        bnb = blk_never(db)[m].sum()
        print(f"  {lbl:34s} (n={m.sum():3d}) | SR: {sa:5.1f}% vs {sb:5.1f}% ({sb-sa:+5.1f}) | blk_never: {bna:3d} vs {bnb:3d} ({bnb-bna:+4d})")

    # Now check d_eb at t=5..9 (for off 50) or all t>=1, split by whether episode ALREADY hit d_cmd<eps at some s < t!
    def ever_hit_before(d):
        hit = (~d["done"].astype(bool)) & (d["d_cmd"] < eps) & (d["err_block"] >= 20)
        # strictly before t
        cum = np.zeros_like(hit)
        cum[1:] = np.maximum.accumulate(hit[:-1], axis=0)
        return cum

    ca, cb = ever_hit_before(da), ever_hit_before(db)
    for flag, flbl in [(False, "NEVER hit (d_cmd<eps & eb>=20) before t"), (True, "ALREADY hit (d_cmd<eps & eb>=20) before t")]:
        ma = (~da["done"][:-1].astype(bool)) & (da["err_block"][:-1] >= 20) & (da["d_cmd"][:-1] >= eps) & (da["d_goal"][:-1] >= eps) & (ca[:-1] == flag)
        mb = (~db["done"][:-1].astype(bool)) & (db["err_block"][:-1] >= 20) & (db["d_cmd"][:-1] >= eps) & (db["d_goal"][:-1] >= eps) & (cb[:-1] == flag)
        deba = (da["err_block"][:-1] - da["err_block"][1:])[ma].mean() if ma.any() else np.nan
        debb = (db["err_block"][:-1] - db["err_block"][1:])[mb].mean() if mb.any() else np.nan
        print(f"  [eb>=20, d_cmd>=eps, dg>=eps | {flbl}] n={ma.sum():5d}/{mb.sum():5d} | d_eb: {deba:+5.2f} vs {debb:+5.2f} ({debb-deba:+5.2f})")

print("\n=== 2. IN HIER_50: EXACTLY WHAT HAPPENS ON EPISODES THAT START WITH d_cmd[0] >= eps AND NEVER HIT d_cmd<eps? ===")
da, db = load("hier_hier_rel_off50_s0"), load("hier_hier_pidirect_off50_s0")
eps = float(da["eps"])
# Check paired episode divergence step by step!
# At t=0, both have identical z_0 and cmd_0. When do trajectories first diverge?
eb_diff = np.abs(da["err_block"] - db["err_block"])
ea_diff = np.abs(da["err_agent"] - db["err_agent"])
cmd_diff = np.linalg.norm(da["cmd"] - db["cmd"], axis=-1) * PPU

for t in range(8):
    # Among episodes where NEITHER hit d_cmd < eps up to t (and both active & eb>=20)
    no_near_a = (da["d_cmd"][:t+1] >= eps).all(axis=0)
    no_near_b = (db["d_cmd"][:t+1] >= eps).all(axis=0)
    m = no_near_a & no_near_b & (~da["done"][t].astype(bool)) & (~db["done"][t].astype(bool)) & (da["err_block"][t] >= 20) & (db["err_block"][t] >= 20)
    deba = (da["err_block"][t] - da["err_block"][t+1])[m].mean()
    debb = (db["err_block"][t] - db["err_block"][t+1])[m].mean()
    print(f"  t={t} (neither hit d_cmd<eps<=t, n={m.sum():3d}): d_eb {deba:+5.2f} vs {debb:+5.2f} ({debb-deba:+5.2f}) | "
          f"mean|cmd_a-cmd_b|={cmd_diff[t,m].mean():5.1f}px | mean|eb_a-eb_b|={eb_diff[t,m].mean():5.1f}px | mean|ea_a-ea_b|={ea_diff[t,m].mean():5.1f}px")

print("\n=== 3. COMPARE cmd_diff AT t=0 BY d_cmd[0] BIN (EXACT SAME INPUTS (z_0, cmd_0)!) ===")
for off, nm_a, nm_b in [
    (25, "hier_hier_rel_off25_s0", "hier_hier_pidirect_off25_s0"),
    (50, "hier_hier_rel_off50_s0", "hier_hier_pidirect_off50_s0"),
    (50, "pi_pi_rel_off50_s0", "pi_pidirect_off50_s0"),
]:
    da, db = load(nm_a), load(nm_b)
    eps = float(da["eps"])
    is_hier = "d_cmd" in da.files
    dist0 = da["d_cmd"][0] if is_hier else da["d_goal"][0]
    cdiff0 = np.linalg.norm(da["cmd"][0] - db["cmd"][0], axis=-1) * PPU
    ca0 = np.linalg.norm(da["cmd"][0], axis=-1) * PPU
    cb0 = np.linalg.norm(db["cmd"][0], axis=-1) * PPU
    print(f"\n--- {nm_a} vs {nm_b} at t=0 (IDENTICAL z_0 and target!) ---")
    for lo, hi in [(0, 8), (8, eps), (eps, 12), (12, 15), (15, 20), (20, 999)]:
        m = (dist0 >= lo) & (dist0 < hi)
        if m.sum() < 5:
            continue
        print(f"  dist in [{lo:5.2f}, {hi:5.2f}) n={m.sum():3d} | |cmd_rel|={ca0[m].mean():5.1f} |cmd_dir|={cb0[m].mean():5.1f} | "
              f"|cmd_dir - cmd_rel| mean={cdiff0[m].mean():5.1f}px med={np.median(cdiff0[m]):5.1f}px q90={np.quantile(cdiff0[m], 0.9):5.1f}px")
