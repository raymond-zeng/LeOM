from pathlib import Path
import numpy as np

EP = Path("results/lewam_cmp/pusht/episodes")
ALT_HIER100 = Path("results/fail_diag/pusht/episodes/hier_ctl_fail_fm_hilbert_landing_nofb_off100_p1_s0_s0.trace.npz")
PPU = 40.3

def load(name):
    if name == "hier_rel_100_p1":
        return np.load(ALT_HIER100)
    return np.load(EP / f"{name}.trace.npz")

print("=== 1. HIERARCHY SCOPE & HOP STATS ===")
hier_runs = [
    ("hier_rel_25", "hier_hier_rel_off25_s0"),
    ("hier_dir_25", "hier_hier_pidirect_off25_s0"),
    ("hier_rel_50", "hier_hier_rel_off50_s0"),
    ("hier_dir_50", "hier_hier_pidirect_off50_s0"),
    ("hier_rel_100p1", "hier_rel_100_p1"),
    ("hier_dir_100", "hier_hier_pidirect_off100_s0"),
    ("hier_home_100", "hier_hier_home_off100_s0"),
    ("hier_dir_150", "hier_hier_pidirect_off150_s0"),
    ("hier_home_150", "hier_hier_home_off150_s0"),
]

print(f"{'run':14s} | {'active':>6s} {'d_cmd<e':>7s} {'d_c<e&dg>=e':>11s} {'new_hop':>7s} {'nh_dc<e':>7s} {'nh_dc<e&dg>=e':>13s} | {'cmd=g%':>6s} {'arr/cls':>7s} {'hops/ep':>7s}")
print("-" * 105)
for lbl, nm in hier_runs:
    d = load(nm)
    eps = float(d["eps"])
    done = d["done"].astype(bool)
    act = ~done
    dc = d["d_cmd"]
    dg = d["d_goal"]
    dcg = d["d_cmd_goal"]
    nh = d["new_hop"].astype(bool) & act
    cls = d["closed"].astype(bool) & act
    arr = d["arrived"].astype(bool) & act
    n_act = act.sum()
    n_nh = nh.sum()
    f_dc = (dc[act] < eps).mean() * 100
    f_dc_far = ((dc[act] < eps) & (dg[act] >= eps)).mean() * 100
    f_nh_dc = (dc[nh] < eps).mean() * 100 if n_nh else 0
    f_nh_dc_far = ((dc[nh] < eps) & (dg[nh] >= eps)).mean() * 100 if n_nh else 0
    f_cmd_g = (dcg[act] < 1e-3).mean() * 100
    arr_rate = arr.sum() / max(1, cls.sum()) * 100
    hops_ep = n_nh / dg.shape[1]
    print(f"{lbl:14s} | {n_act:6d} {f_dc:6.1f}% {f_dc_far:10.1f}% {n_nh:7d} {f_nh_dc:6.1f}% {f_nh_dc_far:12.1f}% | {f_cmd_g:5.1f}% {arr_rate:6.1f}% {hops_ep:7.2f}")

def state_matched_hier(d_a, d_b, cond_fn, label,
                       bins_dc=(0, 6, 8, 10.27, 12, 15, 20, 999),
                       bins_dg=(0, 10.27, 15, 20, 999),
                       bins_eb=(0, 20, 50, 100, 999),
                       bins_ea=(0, 20, 50, 100, 999)):
    def extract(d):
        done = d["done"].astype(bool)[:-1]
        dc = d["d_cmd"][:-1]
        dg = d["d_goal"][:-1]
        dcg = d["d_cmd_goal"][:-1]
        eb = d["err_block"][:-1]
        ea = d["err_agent"][:-1]
        eang = d["err_angle"][:-1]
        deb = d["err_block"][:-1] - d["err_block"][1:]
        dea = d["err_agent"][:-1] - d["err_agent"][1:]
        ddg = d["d_goal"][:-1] - d["d_goal"][1:]
        ddc = d["d_cmd"][:-1] - d["d_cmd"][1:]
        cmd_px = np.linalg.norm(d["cmd"][:-1], axis=-1) * PPU if "cmd" in d.files else np.full_like(dg, np.nan)
        m = (~done) & cond_fn(dc, dg, dcg, eb, ea, eang)
        return dict(dc=dc[m], dg=dg[m], eb=eb[m], ea=ea[m], deb=deb[m], dea=dea[m], ddg=ddg[m], ddc=ddc[m], cmd_px=cmd_px[m])

    A, B = extract(d_a), extract(d_b)
    if len(A["dg"]) == 0 or len(B["dg"]) == 0:
        print(f"  [{label:40s}] empty (nA={len(A['dg'])}, nB={len(B['dg'])})")
        return
    def bid(X):
        return (np.digitize(X["dc"], bins_dc) * 1000 +
                np.digitize(X["dg"], bins_dg) * 100 +
                np.digitize(X["eb"], bins_eb) * 10 +
                np.digitize(X["ea"], bins_ea))
    ba, bb = bid(A), bid(B)
    common = np.intersect1d(np.unique(ba), np.unique(bb))
    w_tot = 0.0
    ra = {k: 0.0 for k in ("deb", "dea", "ddg", "cmd_px")}
    rb = {k: 0.0 for k in ("deb", "dea", "ddg", "cmd_px")}
    for c in common:
        ma, mb = (ba == c), (bb == c)
        na, nb = ma.sum(), mb.sum()
        if na < 5 or nb < 5:
            continue
        w = min(na, nb)
        w_tot += w
        for k in ra:
            ra[k] += w * np.nanmean(A[k][ma])
            rb[k] += w * np.nanmean(B[k][mb])
    if w_tot == 0:
        print(f"  [{label:40s}] no common strata (nA={len(A['dg'])}, nB={len(B['dg'])})")
        return
    for k in ra:
        ra[k] /= w_tot
        rb[k] /= w_tot
    print(f"  [{label:40s}] w={int(w_tot):6d} (nA={len(A['dg']):5d},nB={len(B['dg']):5d}) | "
          f"d_eb: {ra['deb']:+5.2f} vs {rb['deb']:+5.2f} ({rb['deb']-ra['deb']:+5.2f}) | "
          f"d_ea: {ra['dea']:+5.2f} vs {rb['dea']:+5.2f} | "
          f"d_dg: {ra['ddg']:+5.2f} vs {rb['ddg']:+5.2f} | "
          f"|cmd|: {ra['cmd_px']:4.1f} vs {rb['cmd_px']:4.1f}")

print("\n=== 2. STATE-MATCHED HIERARCHY COMPARISON (matched on d_cmd, d_goal, err_block, err_agent) ===")
for title, nm_a, nm_b in [
    ("hier_25: rel vs direct", "hier_hier_rel_off25_s0", "hier_hier_pidirect_off25_s0"),
    ("hier_50: rel vs direct", "hier_hier_rel_off50_s0", "hier_hier_pidirect_off50_s0"),
    ("hier_100: home vs direct", "hier_hier_home_off100_s0", "hier_hier_pidirect_off100_s0"),
]:
    print(f"\n--- {title} (A vs B, diff = B - A) ---")
    da, db = load(nm_a), load(nm_b)
    eps = float(da["eps"])
    for lbl, fn in [
        ("eb>=20, d_cmd < 8, dg >= eps", lambda dc, dg, dcg, eb, ea, eang: (eb >= 20) & (dc < 8.0) & (dg >= eps)),
        ("eb>=20, 8 <= d_cmd < eps, dg >= eps", lambda dc, dg, dcg, eb, ea, eang: (eb >= 20) & (dc >= 8.0) & (dc < eps) & (dg >= eps)),
        ("eb>=20, ALL d_cmd < eps, dg >= eps", lambda dc, dg, dcg, eb, ea, eang: (eb >= 20) & (dc < eps) & (dg >= eps)),
        ("eb>=20, eps <= d_cmd < 12, dg >= eps", lambda dc, dg, dcg, eb, ea, eang: (eb >= 20) & (dc >= eps) & (dc < 12.0) & (dg >= eps)),
        ("eb>=20, 12 <= d_cmd < 15, dg >= eps", lambda dc, dg, dcg, eb, ea, eang: (eb >= 20) & (dc >= 12.0) & (dc < 15.0) & (dg >= eps)),
        ("eb>=20, d_cmd >= 15, dg >= eps", lambda dc, dg, dcg, eb, ea, eang: (eb >= 20) & (dc >= 15.0) & (dg >= eps)),
        ("eb>=20, ALL d_cmd >= eps, dg >= eps", lambda dc, dg, dcg, eb, ea, eang: (eb >= 20) & (dc >= eps) & (dg >= eps)),
        ("eb>=20, d_cmd < eps, dg < eps", lambda dc, dg, dcg, eb, ea, eang: (eb >= 20) & (dc < eps) & (dg < eps)),
        ("blk_ok & ea>=20, dg<eps, cmd==g", lambda dc, dg, dcg, eb, ea, eang: (eb < 20) & (eang < np.pi/9) & (ea >= 20) & (dg < eps) & (dcg < 1e-3)),
        ("blk_ok & ea>=20, dg<eps, cmd!=g", lambda dc, dg, dcg, eb, ea, eang: (eb < 20) & (eang < np.pi/9) & (ea >= 20) & (dg < eps) & (dcg >= 1e-3)),
    ]:
        state_matched_hier(da, db, fn, lbl)
