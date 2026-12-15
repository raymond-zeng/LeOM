from pathlib import Path
import numpy as np

EP = Path("results/lewam_cmp/pusht/episodes")
PPU = 40.3

def load(name):
    return np.load(EP / f"{name}.trace.npz")

print("=== 1. EXACT t=0 -> t=1 IN HIERARCHY (IDENTICAL z_0 AND IDENTICAL PLANNER!) ===")
for off, nm_a, nm_b in [
    (25, "hier_hier_rel_off25_s0", "hier_hier_pidirect_off25_s0"),
    (50, "hier_hier_rel_off50_s0", "hier_hier_pidirect_off50_s0"),
    (100, "hier_hier_home_off100_s0", "hier_hier_pidirect_off100_s0"),
]:
    da, db = load(nm_a), load(nm_b)
    eps = float(da["eps"])
    print(f"\n--- Hier offset {off} ({nm_a} vs {nm_b}) at t=0 -> t=1 ---")
    for lbl, cond in [
        ("ALL t=0", lambda d: np.ones(d["d_goal"].shape[1], dtype=bool)),
        ("t=0: eb>=20, d_cmd < eps", lambda d: (d["err_block"][0] >= 20) & (d["d_cmd"][0] < eps)),
        ("t=0: eb>=20, eps <= d_cmd < 12", lambda d: (d["err_block"][0] >= 20) & (d["d_cmd"][0] >= eps) & (d["d_cmd"][0] < 12)),
        ("t=0: eb>=20, 12 <= d_cmd < 15", lambda d: (d["err_block"][0] >= 20) & (d["d_cmd"][0] >= 12) & (d["d_cmd"][0] < 15)),
        ("t=0: eb>=20, d_cmd >= 15", lambda d: (d["err_block"][0] >= 20) & (d["d_cmd"][0] >= 15)),
        ("t=0: eb>=20, ALL d_cmd >= eps", lambda d: (d["err_block"][0] >= 20) & (d["d_cmd"][0] >= eps)),
        ("t=0: blk_ok & ea>=20, dg<eps", lambda d: (d["err_block"][0] < 20) & (d["err_angle"][0] < np.pi/9) & (d["err_agent"][0] >= 20) & (d["d_goal"][0] < eps)),
    ]:
        ma, mb = cond(da), cond(db)
        if ma.sum() < 10 or mb.sum() < 10:
            continue
        deba = (da["err_block"][0] - da["err_block"][1])[ma].mean()
        debb = (db["err_block"][0] - db["err_block"][1])[mb].mean()
        deaa = (da["err_agent"][0] - da["err_agent"][1])[ma].mean()
        deab = (db["err_agent"][0] - db["err_agent"][1])[mb].mean()
        ddga = (da["d_goal"][0] - da["d_goal"][1])[ma].mean()
        ddgb = (db["d_goal"][0] - db["d_goal"][1])[mb].mean()
        ca = (np.linalg.norm(da["cmd"][0], axis=-1) * PPU)[ma].mean() if "cmd" in da.files else np.nan
        cb = (np.linalg.norm(db["cmd"][0], axis=-1) * PPU)[mb].mean() if "cmd" in db.files else np.nan
        print(f"  {lbl:32s} | n={ma.sum():3d}/{mb.sum():3d} | "
              f"d_eb: {deba:+5.2f} vs {debb:+5.2f} ({debb-deba:+5.2f}) | "
              f"d_ea: {deaa:+5.2f} vs {deab:+5.2f} | "
              f"d_dg: {ddga:+5.2f} vs {ddgb:+5.2f} | |cmd|: {ca:4.1f} vs {cb:4.1f}")

print("\n=== 2. CHECK d_cmd DISTRIBUTION AT t=0 (ARE COMMANDS IDENTICAL?) ===")
for off, nm_a, nm_b in [
    (25, "hier_hier_rel_off25_s0", "hier_hier_pidirect_off25_s0"),
    (50, "hier_hier_rel_off50_s0", "hier_hier_pidirect_off50_s0"),
    (100, "hier_hier_home_off100_s0", "hier_hier_pidirect_off100_s0"),
]:
    da, db = load(nm_a), load(nm_b)
    diff_dc = np.abs(da["d_cmd"][0] - db["d_cmd"][0])
    print(f"  off {off}: d_cmd[0] mean {da['d_cmd'][0].mean():.2f} vs {db['d_cmd'][0].mean():.2f} | "
          f"max|diff|={diff_dc.max():.3f}, median|diff|={np.median(diff_dc):.3f}, frac<eps: {(da['d_cmd'][0]<da['eps']).mean()*100:.1f}% vs {(db['d_cmd'][0]<db['eps']).mean()*100:.1f}%")

print("\n=== 3. EVOLUTION OVER TIME t=0..5 IN HIER_50 (eb>=20, d_cmd>=eps) ===")
da, db = load("hier_hier_rel_off50_s0"), load("hier_hier_pidirect_off50_s0")
eps = float(da["eps"])
for t in range(10):
    ma = (~da["done"][t].astype(bool)) & (da["err_block"][t] >= 20) & (da["d_cmd"][t] >= eps) & (da["d_goal"][t] >= eps)
    mb = (~db["done"][t].astype(bool)) & (db["err_block"][t] >= 20) & (db["d_cmd"][t] >= eps) & (db["d_goal"][t] >= eps)
    deba = (da["err_block"][t] - da["err_block"][t+1])[ma].mean()
    debb = (db["err_block"][t] - db["err_block"][t+1])[mb].mean()
    print(f"  t={t:2d}: n={ma.sum():3d}/{mb.sum():3d} | d_eb: {deba:+5.2f} vs {debb:+5.2f} ({debb-deba:+5.2f}) | "
          f"mean_eb={da['err_block'][t,ma].mean():5.1f}/{db['err_block'][t,mb].mean():5.1f} | "
          f"mean_dc={da['d_cmd'][t,ma].mean():4.1f}/{db['d_cmd'][t,mb].mean():4.1f}")
