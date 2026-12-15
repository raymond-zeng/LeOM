from pathlib import Path
import numpy as np

EP = Path("results/lewam_cmp/pusht/episodes")
PPU = 40.3

def load(name):
    return np.load(EP / f"{name}.trace.npz")

def state_matched_compare(d_a, d_b, name_a, name_b, cond_fn, label, bins_dg=(0, 6, 8, 10.27, 12, 15, 20, 999), bins_eb=(0, 20, 50, 100, 999), bins_ea=(0, 20, 50, 100, 999)):
    """Compare per-block deltas matched on (d_goal, err_block, err_agent) bins.
    Uses inverse-variance / min-count reweighting (exact matched stratum weights) so both
    controllers are evaluated over the exact same state distribution."""
    def extract(d):
        T, N = d["d_goal"].shape
        # active transitions t -> t+1 where not done at t
        done = d["done"].astype(bool)[:-1]
        dg = d["d_goal"][:-1]
        eb = d["err_block"][:-1]
        ea = d["err_agent"][:-1]
        eang = d["err_angle"][:-1]
        # progress: positive means error decreased
        deb = d["err_block"][:-1] - d["err_block"][1:]
        dea = d["err_agent"][:-1] - d["err_agent"][1:]
        ddg = d["d_goal"][:-1] - d["d_goal"][1:]
        dang = d["err_angle"][:-1] - d["err_angle"][1:]
        cmd_px = np.linalg.norm(d["cmd"][:-1], axis=-1) * PPU if "cmd" in d.files else np.full_like(dg, np.nan)
        m = (~done) & cond_fn(dg, eb, ea, eang)
        return dict(
            dg=dg[m], eb=eb[m], ea=ea[m],
            deb=deb[m], dea=dea[m], ddg=ddg[m], dang=dang[m], cmd_px=cmd_px[m]
        )

    A = extract(d_a)
    B = extract(d_b)
    if len(A["dg"]) == 0 or len(B["dg"]) == 0:
        print(f"  [{label}] empty")
        return

    def bin_id(X):
        i1 = np.digitize(X["dg"], bins_dg) - 1
        i2 = np.digitize(X["eb"], bins_eb) - 1
        i3 = np.digitize(X["ea"], bins_ea) - 1
        return i1 * 100 + i2 * 10 + i3

    ba, bb = bin_id(A), bin_id(B)
    common = np.intersect1d(np.unique(ba), np.unique(bb))
    # Weight each common stratum by harmonic mean or min(n_a, n_b)
    w_tot = 0.0
    res_a = {k: 0.0 for k in ("deb", "dea", "ddg", "cmd_px")}
    res_b = {k: 0.0 for k in ("deb", "dea", "ddg", "cmd_px")}
    n_a_used = n_b_used = 0
    for c in common:
        ma = ba == c
        mb = bb == c
        na, nb = ma.sum(), mb.sum()
        if na < 5 or nb < 5:
            continue
        w = min(na, nb)
        w_tot += w
        n_a_used += na
        n_b_used += nb
        for k in res_a:
            res_a[k] += w * np.nanmean(A[k][ma])
            res_b[k] += w * np.nanmean(B[k][mb])
    if w_tot == 0:
        print(f"  [{label}] no common strata")
        return
    for k in res_a:
        res_a[k] /= w_tot
        res_b[k] /= w_tot
    print(f"  [{label:36s}] strata_w={int(w_tot):6d} (nA={len(A['dg']):5d}, nB={len(B['dg']):5d}) | "
          f"d_eb: {res_a['deb']:+5.2f} vs {res_b['deb']:+5.2f} ({res_b['deb']-res_a['deb']:+5.2f}) | "
          f"d_ea: {res_a['dea']:+5.2f} vs {res_b['dea']:+5.2f} ({res_b['dea']-res_a['dea']:+5.2f}) | "
          f"d_dg: {res_a['ddg']:+5.2f} vs {res_b['ddg']:+5.2f} | "
          f"|cmd|: {res_a['cmd_px']:5.1f} vs {res_b['cmd_px']:5.1f}")

print("=== 1. EXACT t=0 PAIRED COMPARISON (IDENTICAL INITIAL STATES!) ===")
for off, rel_nm, dir_nm, chk_nm, home_nm in [
    (25, "pi_pi_off25_s0_s0", "pi_pidirect_off25_s0", "pi_pichecked_off25_s0", "pi_pi_home_off25_s0"),
    (50, "pi_pi_rel_off50_s0", "pi_pidirect_off50_s0", None, None),
    (100, None, "pi_pidirect_off100_s0", "pi_pichecked_off100_s0", "pi_pi_home_off100_s0"),
]:
    print(f"\n--- Flat offset {off}, step t=0 -> t=1 (exact same start states across runs) ---")
    runs = {}
    for k, nm in [("rel", rel_nm), ("dir", dir_nm), ("chk", chk_nm), ("home", home_nm)]:
        if nm:
            runs[k] = load(nm)
    ref = next(iter(runs.values()))
    dg0 = ref["d_goal"][0]
    eb0 = ref["err_block"][0]
    ea0 = ref["err_agent"][0]
    eps = float(ref["eps"])
    # Sanity check initial states match
    for k, d in runs.items():
        diff_eb = np.max(np.abs(d["err_block"][0] - eb0))
        diff_dg = np.max(np.abs(d["d_goal"][0] - dg0))
        if diff_eb > 1e-3 or diff_dg > 1e-2:
            print(f"  WARNING {k} t=0 mismatch: max diff_eb={diff_eb:.4f}, diff_dg={diff_dg:.4f}")
    for desc, m in [
        ("ALL", np.ones(len(dg0), dtype=bool)),
        ("d_goal < eps & eb>=20", (dg0 < eps) & (eb0 >= 20)),
        ("d_goal < eps & eb<20 & ea>=20", (dg0 < eps) & (eb0 < 20) & (ea0 >= 20)),
        ("eps <= d_goal < 13 & eb>=20", (dg0 >= eps) & (dg0 < 13.0) & (eb0 >= 20)),
        ("13 <= d_goal < 17 & eb>=20", (dg0 >= 13.0) & (dg0 < 17.0) & (eb0 >= 20)),
        ("d_goal >= 17 & eb>=20", (dg0 >= 17.0) & (eb0 >= 20)),
    ]:
        if m.sum() < 10:
            continue
        parts = [f"n={m.sum():4d}"]
        for k, d in runs.items():
            deb = (d["err_block"][0] - d["err_block"][1])[m].mean()
            dea = (d["err_agent"][0] - d["err_agent"][1])[m].mean()
            cpx = (np.linalg.norm(d["cmd"][0], axis=-1) * PPU)[m].mean() if "cmd" in d.files else np.nan
            parts.append(f"{k}: deb={deb:+5.2f} dea={dea:+5.2f} cmd={cpx:4.1f}")
        print(f"  {desc:32s} | " + " | ".join(parts))

print("\n=== 2. STATE-MATCHED ALL-BLOCK COMPARISON (FLAT) ===")
for label_pair, nm_a, nm_b in [
    ("flat_25: rel vs direct", "pi_pi_off25_s0_s0", "pi_pidirect_off25_s0"),
    ("flat_50: rel vs direct", "pi_pi_rel_off50_s0", "pi_pidirect_off50_s0"),
    ("flat_100: home vs direct", "pi_pi_home_off100_s0", "pi_pidirect_off100_s0"),
    ("flat_100: home vs checked", "pi_pi_home_off100_s0", "pi_pichecked_off100_s0"),
    ("flat_100: checked vs direct", "pi_pichecked_off100_s0", "pi_pidirect_off100_s0"),
]:
    print(f"\n--- {label_pair} (A vs B, diff = B - A) ---")
    da, db = load(nm_a), load(nm_b)
    eps = float(da["eps"])
    for lbl, fn in [
        ("eb>=20, d_goal < 8", lambda dg, eb, ea, eang: (eb >= 20) & (dg < 8.0)),
        ("eb>=20, 8 <= d_goal < eps", lambda dg, eb, ea, eang: (eb >= 20) & (dg >= 8.0) & (dg < eps)),
        ("eb>=20, eps <= d_goal < 12", lambda dg, eb, ea, eang: (eb >= 20) & (dg >= eps) & (dg < 12.0)),
        ("eb>=20, 12 <= d_goal < 15", lambda dg, eb, ea, eang: (eb >= 20) & (dg >= 12.0) & (dg < 15.0)),
        ("eb>=20, 15 <= d_goal < 20", lambda dg, eb, ea, eang: (eb >= 20) & (dg >= 15.0) & (dg < 20.0)),
        ("eb>=20, d_goal >= 20", lambda dg, eb, ea, eang: (eb >= 20) & (dg >= 20.0)),
        ("eb>=20, ALL d_goal >= eps", lambda dg, eb, ea, eang: (eb >= 20) & (dg >= eps)),
        ("blk_ok & ea>=20, d_goal < eps", lambda dg, eb, ea, eang: (eb < 20) & (eang < np.pi/9) & (ea >= 20) & (dg < eps)),
        ("blk_ok & ea>=20, d_goal >= eps", lambda dg, eb, ea, eang: (eb < 20) & (eang < np.pi/9) & (ea >= 20) & (dg >= eps)),
    ]:
        state_matched_compare(da, db, nm_a, nm_b, fn, lbl)
