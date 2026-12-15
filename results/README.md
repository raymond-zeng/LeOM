# LeOM Experimental Results & Analysis Guide

This index documents all committed evaluation tables, episode-level JSONs, training CSVs, statistical audits, external baseline comparisons (LeWAM), and failure-trace exports under `results/` so any local or remote agent can analyze the full project from git alone (without GPU access or untracked checkpoints).

---

## 1. Quick Entry Points for Programmatic Analysis

* **[`results/paper_controls/stats_summary.json`](paper_controls/stats_summary.json)** — Precomputed episode-clustered bootstrap 95% CIs (`n_boot=5000`), paired cluster-permutation p-values (`n_perm=10000` via [`scripts/stats_audit.py`](../scripts/stats_audit.py)), and exact McNemar discordant tests across **64 key comparisons** (PushT `audit_1000`, `om_ablation`, Three Pillars Flow-$\pi$, `lewam` vs LeOM, Track 1 `OptionEnsemble` + `odom`, Track 2 `cross_pusht`, Step 1 Aniso clean controls, TwoRoom CEM-swap, and Cross-Episode Cube).
* **Exported Trace Failure Diagnostics:**
  * [`results/paper_controls/pusht/diag/`](paper_controls/pusht/diag) (`off150_diag.json`, `off150_summary.txt`, `cross_pusht_diag.json`, `cross_pusht_summary.txt`) — Generated from all 25 untracked PACE `.trace.npz` files for the 19 PushT `off150` runs (`beam2`–`beam5`, `track1`) and all 6 `cross_pusht` (`track2`) runs via [`scripts/diag_failures.py`](../scripts/diag_failures.py).
  * [`results/fail_diag/pusht/`](fail_diag/pusht) (`failures_off100.json`, `failures_off150.json`, plus `.trace.npz` for `oracle_k2/k5` & multi-seed `plan_seed` runs) — Oracle vs FM-hierarchy failure decomposition.
* **Distance Calibration / Scale Diagnostics:**
  * [`results/smdp_controls/*/dh_scale_s0.json`](smdp_controls) — Per-distance-head (`hilbert`, `dH[qrl]`, `dH[smdp]`, `dH_linear[smdp]`, `aniso`) scale distributions across horizon buckets and Spearman correlations ([`scripts/diag_dh_scale.py`](../scripts/diag_dh_scale.py)).
* **Per-Run & Per-Episode Records:**
  * `results/<suite>/<task>/eval.csv` — Aggregated metrics per run (`success_rate`, `eval_wall_s`, `real_hop_success`, `real_ece`, `real_tau_mae`, `predictor_rows`, `om_rows`, `real_fail_auroc`, `real_unc_auroc`, `homing_blocks`).
  * `results/<suite>/<task>/episodes/*.json` — Episode-level binary outcomes (`episode_successes`, `episodes` cluster IDs, `starts` offsets, full CLI `row` dict) used for paired tests via [`scripts/stats_audit.py`](../scripts/stats_audit.py) and [`scripts/mcnemar_audit.py`](../scripts/mcnemar_audit.py).

### Directory Status & Protocol Boundaries (`25` Subdirectories)

| Directory | Env(s) | Eval Split | Protocol Status & Scope |
| --- | --- | --- | --- |
| [`pillars/`](pillars) | PushT | `val` | **Three Pillars (`exp1`–`exp5`, $N=1,000$ / `500`):** Flow-matching low-level policy (`m1/m8` reaching **77.6% / 76.6%**), online adaptation to Flow-$\pi$, `T16` macro-step chaining (**76.4% / 70.8%**), residual `dH` (`res_dH`), and cross-episode stitched proposer (`subgoal_fm_cross`). |
| [`paper_controls/`](paper_controls) | PushT, Cube, TwoRoom | `val` | **Canonical headline controls & Track 1 / Track 2:** Step 1 Aniso clean controls, Step 2 `nogate` `off150`, Cross-Episode PushT & Cube, Beam v1–v5, Track 1 (`OptionEnsemble` + `odom`: **68.1%**), Track 2 (`cross_pusht` `head+cem + reach + odom`: **35.2%**), and TwoRoom/Cube CEM-swap. |
| [`lewam/`](lewam) & [`lewam_cmp/`](lewam_cmp) | PushT | `val` | **External LeWAM (`policy` & `grad` `plan`) head-to-head** on the exact same 1,000 `val` episodes at `off25/50/100/150` (`55.6%` LeWAM plan vs `59.1%–76.6%` LeOM variants), plus `odom` + `goal_snap=model` (`homem`) & `p_direct` controls (`lewam_cmp/`). |
| [`om_ablation/`](om_ablation) | PushT | `val` | **Clean FM Claim A ablation** ($N=1,000$, `nofb` and `fb`, `off100/150`): `landing` vs `wfail0` vs `commanded_wfail` vs `commanded`. |
| [`smdp_controls/`](smdp_controls) | PushT, Cube, TwoRoom | `val` | Clean QRL vs SMDP (`dH`, `dH_linear`) controls with matched `nofb` / `weakfb`, `w_dist` sweeps (`wd1`, `wd2`), and `dh_scale_s0.json`. |
| [`step1_fix/`](step1_fix) | PushT | `val` | 5-row verification of Step 1 Aniso PushT (`N=500`, `handicap=aniso0x0.2-, fallback=handicapped`) immediately after commit `90ecdad`. |
| [`fail_diag/`](fail_diag) | PushT | `val` | Multi-plan-seed runs (`plan_seed=1,2`) + `oracle_k2/k5` + exported `failures_off100.json` / `failures_off150.json`. |
| [`flow_subgoal_ice/`](flow_subgoal_ice) | PushT, Cube, TwoRoom | `val` | **Released LeWM Stage 3/4 FM vs MLP subgoal sweep:** PushT (`N=1,000`), Cube (`budget=H` vs `2H`, `N=100`), TwoRoom (`eps=10.72`, `N=500`). CSVs only. |
| [`audit_1000/`](audit_1000) | PushT (`pusht_scratch`) | `val` | **High-powered Claim A & zero-bank audit** (`N=1,000`, `off50/100/150`): `commanded` vs `w_fail=0` vs `landing`, `snap=0` vs `8`, `p_direct=0.8` vs `0.0`, original `option_pr1` `dH` vs broken `option_dh_fixed`. |
| [`smdp_guided/`](smdp_guided) | PushT, Cube, TwoRoom | `val` | Guided FM + QRL vs SMDP sweeps (`guide_scale`). *Note: PushT Aniso rows here preceded the weak-fallback fix.* |
| [`flow_subgoal/`](flow_subgoal) | PushT, Cube | `val` | Early local FM proposer & QRL `option_aniso_fm_x0p2` checks prior to SMDP & weak-fallback fix. |
| [`undiscounted_eval/`](undiscounted_eval) | PushT, Cube, TwoRoom | `""` & `val` | Mixed archive: early 100-ep runs, Stage 3 `3x100` PushT (wrong `eps=8.80` on `oracle`), `budget=2H` Cube, and **broken TwoRoom (`eps=34.32`)**. Do not use TwoRoom rows from here. |
| `pusht/`, `cube/`, `tworoom/` | PushT, Cube, TwoRoom | — | Option-model, subgoal-head, and latent-head training CSVs (`heads_*.csv`, `option_*.csv`, `subgoal_*.csv`). |
| `dh_weight_sweep/`, `learned_search/`, `old_dh/`, `phase1_diagnostics/`, `pr1/`, `pr1_rounds/`, `round_comparison/`, `scratch/` | PushT | `""` | Pre-`val`-split development archives retained for provenance only. |

### Known Protocol Gotchas (Read Before Analyzing CSVs)

1. **Step 1 Aniso PushT (`step1_*` vs `step1_clean_wkfb_*` vs `step1_clean_nofb_*` in `paper_controls/pusht/eval.csv`):**
   * Initial `step1_*` rows (rows 4, 8–11 of `paper_controls/pusht/eval.csv`) ran *before* commit `90ecdad` when Tier-3 CEM fallback lacked the anisotropic handicap—falsely inflating `dH_linear` to `30.0–32.2%`.
   * Clean post-fix rows live in `step1_fix/`, `smdp_controls/`, and `paper_controls/pusht/eval.csv` (`step1_clean_wkfb_*` with `fallback=handicapped`, and `step1_clean_nofb_*` with `fallback=none`).
2. **Why `dH_linear` (`option_fm_smdp_s0.pt`) Underperformed `hilbert` on Nominal PushT:**
   * [`smdp_controls/pusht/dh_scale_s0.json`](smdp_controls/pusht/dh_scale_s0.json) quantifies the raw distance-scale explosion: mean random-pair distance is `11.26` (`hilbert`) vs `34.69` (`dH[qrl]`) vs **`287.73`** (`dH_linear[smdp]`, **25× larger**!), and `2.17` vs `15.01` on `k=1..5`. At fixed `w_dist=4.0`, `dH_linear` overwhelms `-w_fail * log(p)` and triggers ~50× more Tier-3 fallbacks (`2.62M` vs `54k` on `off150`). Reducing `w_dist` (`wd=1, 2` in `smdp_controls/pusht/eval.csv`) recovers `+2.7 to +3.2 pp` (`48.1% -> 50.8% / 51.3%`).
3. **Broken `option_dh_fixed` vs working `option_pr1` `dH`:**
   * `option_dh_fixed` (`audit_1000` `dh_w1p0` rows, `undiscounted_eval`) put the failed-hop lower bound inside `QRLDual`, driving `dH_qrl_lam` to `98.4` (`pusht/option_ctrlhead_T8_frac1.0_s0.csv`) and collapsing success (`27.5%`). Original `option_pr1` `dH` does not suffer from this (`50.5%` on `audit_1000`, beating `hilbert` `49.0%`).
4. **Cross-Episode `goal_offset=25` Convention (`cross_episode=1`):**
   * In `cross_pusht` and `cross_cube`, `evaluate.py` samples start from block 0 of episode $i$ and goal from another `val` episode $j$; the CSV `goal_offset` column prints the CLI default `25`, while actual episode difficulty is controlled by `budget` (`300` on PushT; `150/250` on Cube).
5. **Cube `budget=H` vs `2*H` & TwoRoom Legacy `eps=34.32`:**
   * Cube at `budget=2*H` saturates `flat pi` (`91–92%`); tight `budget=H` (`50/100/150`) is in `flow_subgoal_ice/cube/eval.csv`, `smdp_controls/cube/eval.csv`, and `paper_controls/cube/eval.csv`. Legacy TwoRoom in `undiscounted_eval/tworoom` used `eps=34.32` (`100%` ceiling); fixed `eps=10.719` is used in `flow_subgoal_ice/tworoom` and `paper_controls/tworoom`.
6. **Three Re-Run Duplicate Tags in `paper_controls/pusht/eval.csv`:**
   * Three `beam4` tags appear twice (re-run after search speedups): `funnel_nogate` (`58.6%` at `1704s` vs `55.8%` at `1130s`), `tree_sm2` (`57.6%` at `2990s` vs `55.9%` at `1804s`), and `funnel_hyst1p0` (`56.4%` at `1745s` vs `58.0%` at `1097s`). The committed `episodes/*.json` and `diag/off150_diag.json` match the faster second runs (`55.8%`, `55.9%`, `58.0%`).

---

## 2. Glossary of Columns & Method Knobs

* **`method`**: `pi` (flat BC, Flow-$\pi$, or CEM controller), `proposer` (subgoal generator alone without option model), `hier` (LeOM option-model planner), `cem` (full flat `n_eval` CEM baseline), `oracle` (ground-truth future subgoal latents every `k` blocks).
* **`cost`**: Metric in option score $w_\tau \tau - w_\text{fail} \log p + w_\text{dist} d(\hat{z}, g)$: `hilbert`, `dH` (QRL quasimetric), or `dH_linear` (SMDP undiscounted quasimetric).
* **`score`**: `landing` (scores predicted landing $\hat{z}$ via `O(z,c)`), `commanded` (ablation scoring commanded $c$ without `-w_fail*log p` or $\hat{z}$), or `commanded_wfail` (commanded $c$ with `-w_fail*log p`).
* **`search`**: `learned` (1-hop selection over FM/MLP + optional bank) vs `beam` (multi-hop tree/beam in option space). `tree_sm2` uses branching schedule `t64_4_3_3_sm2`.
* **`p_direct`**: Direct-goal bypass threshold (`0.8` or `0.95` delegates straight to $\pi$ if $p_\text{succ}(z, g) \ge p_\text{direct}$; `0.0` / `nogate` disables bypass).
* **`snap` / `goal_snap` / `mix_bank` / `bank_filter`**: Retrieval bank snapping radius (`snap=0` = zero bank memory), end-of-plan goal snap, % of bank candidates mixed into proposals, and candidate filtering (`l2` vs `reach` reachability under `O`).
* **`w_unc` / `p_lcb`**: Epistemic uncertainty weight & lower confidence bound ($p - p_\text{lcb}\sigma_p$) from `OptionEnsemble` (`--ensemble 4`).
* **`odom` / `finish_radius` / `homing_blocks`**: `HomingFinisher` (`runs/pusht/odom_s0.pt`) visual-odometry fine alignment controller near the goal.
* **Calibration & Shift Metrics**: `real_hop_success`, `real_ece`, `real_tau_mae`, `real_fail_auroc`, `real_unc_auroc`, `predictor_rows`, `om_rows`.

---

## 3. Summary Experimental Results

### A. External Comparison: LeOM vs LeWAM on PushT (`val`, Shared $N=1,000$ Pairs)

Sources: [`results/lewam/pusht/`](lewam/pusht), [`results/lewam_cmp/pusht/eval.csv`](lewam_cmp/pusht/eval.csv), [`results/om_ablation/pusht/eval.csv`](om_ablation/pusht/eval.csv), [`results/paper_controls/pusht/eval.csv`](paper_controls/pusht/eval.csv), [`results/pillars/pusht/eval.csv`](pillars/pusht/eval.csv).

| Offset (Budget) | Baseline / Method | Controller | Finisher (`odom`) | Success | Wall (s) | `pred_rows` | Notes (`stats_summary.json` paired $N=1,000$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **100 (200)** | Flat $\pi$ (`lewam_cmp` `pichecked`) | BC `head` | No | 56.6% | 629 | 0 | `pidirect`: 55.4%; `pi_homem`: 61.4% |
| | LeWAM Policy (`lewam-pusht`) | LeWAM | No | 46.8% | 1,058 | — | Open-loop latent policy |
| | LeWAM Plan (`grad`, `exec=25`) | LeWAM | No | 65.2% | 2,690 | — | Full gradient MPC planning |
| | `hier` FM Hilbert 1-hop (`om_ablation`) | BC `head` | No | 63.3% | 2,058 | 79 | `-1.9 pp [-5.8, +2.1]` vs LeWAM Plan ($p_\text{cl}=0.36$) |
| | **`hier` `homem` (`lewam_cmp`)** | BC `head` | **Yes** (`model`) | **74.3%** | 1,687 | 36k | `+12.9 pp` vs `pi_homem` ($p_\text{cl}=0.0000$) |
| | **`hier` `adapt` (`pillars exp2`)** | **Flow $\pi$ (`m8`)** | No | **77.6%** | 1,385 | 86k | `exp3 T16`: 76.4%; flat Flow-$\pi$ `m1/m8`: 73.7% / 68.0% |
| **150 (300)** | Flat $\pi$ (`flow_subgoal_ice`) | BC `head` | No | 25.0% | 1,183 | 0 | `pi_homem` (`lewam_cmp`): 33.5% |
| | LeWAM Policy (`lewam-pusht`) | LeWAM | No | 34.5% | 1,589 | — | — |
| | LeWAM Plan (`grad`, `exec=25`) | LeWAM | No | 55.6% | 5,207 | — | — |
| | `hier` FM Hilbert 1-hop (`om_ablation`) | BC `head` | No | **59.1%** | 2,909 | 143 | `+3.5 pp [-1.1, +8.4]` vs LeWAM Plan ($p_\text{cl}=0.15$) |
| | `hier` `homem` (`lewam_cmp`) | BC `head` | **Yes** (`model`) | **67.3%** | 2,628 | 51k | **`+11.7 pp [+7.2, +16.3]`** vs LeWAM Plan ($p_\text{cl}=0.0000$) |
| | `track1 ens4+odom+tree_sm2` | BC `head` | **Yes** (`model`) | **68.1%** | 2,981 | 337k | **`+12.5 pp [+7.7, +17.6]`** vs LeWAM Plan ($p_\text{cl}=0.0000$) |
| | **`pillars exp1` Stale OM Flow-$\pi$** | **Flow $\pi$ (`m8`)** | No | **76.6%** | **1,895** | 128k | **`+21.0 pp [+16.7, +25.7]`** vs LeWAM Plan ($p_\text{cl}=0.0000$, **2.75× faster**); flat Flow-$\pi$ `m1/m8`: 62.3% / 50.2% |

---

### B. Three Pillars on PushT (`pillars/`, $N=1,000$ / `500`)

Source: [`results/pillars/pusht/eval.csv`](pillars/pusht/eval.csv).

* **Exp 1 & 2 (Flow-Matching Low-Level Controller $\pi$ + Option Adaptation):** Upgrading $\pi$ from MSE MLP to Flow-$\pi$ (`m1`) raises flat $\pi$ on PushT `off150` from `25.0% -> 62.3%` (`73.7%` at `off100`). Planning with LeOM over Flow-$\pi$ (`m8` with `goal_snap=1`) reaches **`76.6%` (`off150`)** (`+14.3 pp` over `m1`, $p_\text{cl}=0.0000$), and online adapted `option_flow_pi_T8_s0.pt` hits **`77.6%` (`off100`)** and **`72.5%` (`off150`)** (`+1.1 pp` with `odom`: **`73.5%`**, `m1`).
* **Exp 3 (`T=16` Macro-Step Option Chaining):** Training an option model with `T=16` subgoals (`option_flow_om_T16_s0.pt`, `subgoal_fm_k16_s0.pt`) yields **`76.4%` (`off100`)** and **`70.8%` (`off150`)** (`+8.5 pp` over flat Flow-$\pi$ `m1`, $p_\text{cl}=0.0000$) while halving total hops (`12,454` vs `17,320`).
* **Exp 4 (Residual `dH_linear`):** `option_res_dH_s0.pt` hits **`50.5%`** on nominal `off150` (`+2.4 pp` over standard `dH_linear` `48.1%`) and `17.7%` on Aniso `nofb off100` (`N=1,000`), still trailing `hilbert` (`57.8–59.1%`) nominally.
* **Exp 5 (Cross-Episode Stitched FM Proposer Alone, `N=500`):** `subgoal_fm_cross_s0.pt` without `odom`/`head+cem` gets **`18.8%`** (`real_hop_success=94.1%`).

---

### C. Claim A Ablation (`om_ablation/` FM Released & `audit_1000/` `pusht_scratch`, `val`, $N=1,000$)

Sources: [`results/om_ablation/pusht/eval.csv`](om_ablation/pusht/eval.csv) & [`results/audit_1000/pusht/eval.csv`](audit_1000/pusht/eval.csv).

| Suite (`Env`, `Offset`) | Score / Variant | `fb=no` | `fb=yes` | `pred_rows` (`nofb` / `fb`) | `real_hop_succ` | Paired Diff vs `landing` (`nofb`, `stats_summary.json`) |
| --- | --- | --- | --- | --- | --- | --- |
| `om_ablation` (`PushT rel`, `off100`) | `landing` (`w_fail=5`) | **63.3%** | **64.6%** | 79 / 18k | 95.2% / 95.7% | — |
| | `landing` (`w_fail=0`) | 62.8% | — | 269 / — | 95.2% | `-0.5 pp` |
| | `commanded_wfail` | 56.2% | — | 1 / — | 97.1% | **-7.1 pp** ($p_\text{cl}=0.0001$) |
| | `commanded` (blind) | 54.0% | **22.8%** | 490 / 10.9M | 90.9% / 81.9% | **-9.3 pp** (`fb`: **-41.8 pp**!) |
| `om_ablation` (`PushT rel`, `off150`) | `landing` (`w_fail=5`) | **59.1%** | **59.4%** | 143 / 50k | 93.1% / 93.2% | — |
| | `landing` (`w_fail=0`) | 56.1% | — | 438 / — | 92.3% | **-3.0 pp** ($p_\text{cl}=0.0568$) |
| | `commanded_wfail` | 49.5% | — | 155 / — | 95.5% | **-9.6 pp** ($p_\text{cl}=0.0000$) |
| | `commanded` (blind) | 30.7% | **13.0%** | 264 / 20.9M | 81.0% / 72.6% | **-28.4 pp** (`fb`: **-46.4 pp**!) |
| `audit_1000` (`pusht_scratch`, `off100`) | `landing` (`snap=8, nogate`) | — | **55.9%** | — / 71k | 86.4% | `+42.6 pp` vs `commanded` |
| | `w_fail=0` / `commanded` (`snap=8`) | — | 52.4% / **13.3%** | 1.60M / 17.6M | 83.3% / 58.2% | `w_fail=0` vs `commanded`: **+39.1 pp** ($p_\text{cl}=0.0000$) |
| | `pr1 dH` (`snap=0, p_direct=0.8`) | — | **61.7%** | — / 52k | 92.9% | Beats `hilbert` `59.7%`, `prop snap0` `50.4%` (`+11.3 pp`), `flat pi` `49.6%` (`+12.1 pp`) |
| `audit_1000` (`pusht_scratch`, `off50` / `off150`) | Best Zero-Bank (`snap=0, p_dir=0.8`) | — | **78.1%** (`hilbert off50`) / **50.5%** (`pr1 dH off150`) | 9.3k / 118k | 91.3% / 90.9% | `off50`: beats `flat pi` `77.5%`, `prop` `68.6%`; `off150`: beats `flat pi` `28.0%` (`+22.5 pp`), `prop` `39.1%` (`+11.4 pp`) |

---

### D. Flow-Matching vs MLP Subgoal Proposer Across Released Envs (`flow_subgoal_ice/`, `val`)

Sources: [`results/flow_subgoal_ice/pusht/eval.csv`](flow_subgoal_ice/pusht/eval.csv) (`N=1,000`), [`cube/eval.csv`](flow_subgoal_ice/cube/eval.csv) (`N=100`), [`tworoom/eval.csv`](flow_subgoal_ice/tworoom/eval.csv) (`N=500`). All `hier` rows use `snap=0, p_direct=0.8`.

| Task & Offset (Budget) | Flat $\pi$ | MLP Proposer | FM Proposer | `hier` MLP Hilbert | `hier` MLP `dH` | `hier` FM Hilbert | `hier` FM `dH` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **PushT `off100` (200)** | 48.3% | 52.8% | 54.9% | **61.6%** | 60.3% | 60.2% | 56.0% |
| **PushT `off150` (300)** | 25.0% | 41.9% | 51.0% | 50.8% | 50.0% | **53.0%** | 48.3% |
| **Cube `off50` (`H=50` / `2H=100`)** | **65%** / 69% | 43% / 48% | 50% / 52% | 61% / 69% | 62% / 68% | 63% / **70%** | 59% / 66% |
| **Cube `off100` (`H=100` / `2H=200`)** | **91%** / **92%** | 67% / 67% | 66% / 69% | 87% / 91% | 80% / 86% | 86% / 86% | 85% / 90% |
| **Cube `off150` (`H=150` / `2H=300`)** | 88% / **91%** | 40% / 48% | 33% / 39% | 83% / 88% | 85% / 89% | **89%** / 90% | 86% / 90% |
| **TwoRoom `off50` (`H=50`)** | **91.4%** | 32.4% | 40.6% | 66.4% *(78.4 snap8)* | 67.0% *(78.8 snap8)* | 84.6% | 83.8% |
| **TwoRoom `off75` (`H=75`)** | **98.4%** | 18.4% | 31.6% | 61.4% *(82.0 snap8)* | 65.2% *(83.8 snap8)* | 86.0% | 88.2% |

---

### E. Multi-Hop Beam Search & Track 1 (`OptionEnsemble` + `odom`) on PushT `off150` (`N=1,000`)

Source: [`results/paper_controls/pusht/eval.csv`](paper_controls/pusht/eval.csv) (`snap=0`, `nogate`, `quentinll/lewm-pusht`, `eps=10.27`).

| Family | Tag / Config | Cost | Success | Wall (s) | `pred_rows` | `real_hop_succ` | `real_ece` | `real_fail / unc_auroc` | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Step 2 (`nogate`, 1-hop) | `step2_rel_fm_hilbert_nogate` | `hilbert` | 57.8% | 3,020 | 54k | 93.4% | 0.065 | — | `beam2_ref` speed-batched: `59.3%` (`789s`) |
| | `step2_rel_fm_dH_nogate` | `dH` | 50.1% | 3,595 | 24k | 94.4% | 0.055 | — | `-7.7 pp` vs Hilbert ($p_\text{cl}=0.0003$) |
| | `step2_rel_smdp_dHlin_nogate` | `dH_linear` | 48.1% | 3,247 | 2.62M | 90.5% | 0.087 | — | `smdp_controls` `wd=1` / `wd=2` (`pdir=0.8`): 50.8% / 51.3% |
| Beam / Tree (v1–v5) | `beam_w16_b16_k4` | `hilbert` | 56.9% | 1,438 | 92k | 93.6% | 0.064 | — | `commit=1`: 53.8%; `mix_bank=0.5`: 49.9% |
| | `beam2_r128_k5_div3` | `hilbert` | 56.2% | 736 | 63k | 92.1% | 0.077 | — | `+hyst1.5`: 52.9% |
| | `beam3_r768_k5_div0` | `hilbert` | 52.5% | 952 | 64k | 90.3% | 0.095 | — | `gsnap=1`: 46.5% |
| | `beam4_funnel_hyst1p0` | `hilbert` | 58.0% | 1,097 | 30k | 92.6% | 0.073 | — | Earlier pre-speedup run: `56.4%` (`funnel nogate`: `55.8%`/`58.6%`) |
| | `beam4_tree_sm2` | `hilbert` | 55.9% | 1,804 | 67k | 92.2% | 0.076 | — | Earlier pre-speedup run: `57.6%` |
| | `beam5_r512_q4` | `hilbert` | 57.6% | 2,879 | 34k | 92.3% | 0.075 | — | `q1`: 57.0%, `q2`: 56.7% |
| **Track 1 (`OptionEnsemble` + `odom`)** | `track1_ens4_learned_wu0p5_lcb1` | `hilbert` | 57.0% | 3,819 | 164k | 95.8% | **0.034** | **0.881 / 0.900** | `option_ens4_pr1_s0` cuts ECE ~2× |
| | `track1_ens4_tree_sm2_wu0p5_lcb1` | `hilbert` | 58.8% | 3,499 | 138k | **96.1%** | **0.030** | **0.881 / 0.893** | — |
| | `track1_ens4_tree_sm2_wu0_lcb0` | `hilbert` | 59.1% | 3,379 | 274k | 94.9% | 0.039 | 0.856 / 0.881 | Unpenalized ensemble expectation |
| | `track1_ens4_beam5_q2_wu0p5_lcb1` | `hilbert` | 56.7% | 3,456 | 133k | 95.9% | 0.032 | 0.879 / **0.900** | — |
| | `track1_odom_tree_sm2` | `hilbert` | 66.8% | 2,606 | 123k | 91.8% | 0.080 | 0.704 / — | **`+10.9 pp` vs `beam4 tree_sm2` ($p_\text{cl}=0.0000$)**; `homing_blocks=3,793` |
| | **`track1_ens4_odom_tree_sm2_wu0_lcb0`** | `hilbert` | **68.1%** | 2,981 | 337k | 94.4% | 0.043 | 0.865 / 0.875 | **`+12.2 pp` vs `beam4 tree_sm2` ($p_\text{cl}=0.0000$)**; `homing_blocks=4,510` |

* **Why Epistemic Risk Helps Calibration More Than Single-Controller Success:** `OptionEnsemble` achieves `fail_auroc=0.9929` / `unc_auroc=0.9789` / `ece=0.0081` offline ([`paper_controls/pusht/option_ctrlhead_T8_frac1.0_s0.csv`](paper_controls/pusht/option_ctrlhead_T8_frac1.0_s0.csv) round 10), halves online `real_ece`, and predicts real planner failures at `0.900` AUROC—but conservative LCB penalties (`wu=0.5, lcb=1`) yield `58.8%` vs `59.1%` unpenalized, because remaining failures are mostly near-goal pixel alignment (`agent_px` `18 px -> 5.2 px` fixed by `odom`) and contact-mode stalls.

---

### F. Track 2: Cross-Episode PushT Stitching (`cross_episode=1`, `val`, `b=300`, $N=500$)

Source: [`results/paper_controls/pusht/eval.csv`](paper_controls/pusht/eval.csv).

| Tag / Config | Controller | Search | `mix_bank` / `filter` | Success | Wall (s) | `pred_rows` | `real_hop_succ` | `real_ece` | `homing_blocks` | `fail / unc` AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cross_pusht_pi_b300_s0` | `head` | — | — | 9.2% | 661 | 0 | — | — | — | — |
| `cross_pusht_fm_prop_snap0_b300_s0` | `head` | — | — | 17.2% | 593 | 0 | — | — | — | — |
| `cross_pusht_fm_hilbert_snap0_nogate` | `head` | `learned` | 0 / `l2` | 20.2% | 2,115 | 67k | 93.6% | 0.062 | — | — |
| `track2_cross_pusht_learned_odom_nogate` | `head` | `learned` | 0 / `l2` | 25.4% | 2,046 | 73k | 93.0% | 0.068 | 629 | 0.747 / — |
| `track2_cross_pusht_tree_sm2_odom_nogate` | `head` | `beam` (`tree_sm2`) | 0 / `l2` | 25.0% | 2,101 | 71k | 93.1% | 0.067 | 655 | 0.792 / — |
| `track2_cross_pusht_funnel_ens4_reach_odom` | `head` | `beam` | 0.3 / `reach` | 22.6% | 1,337 | 60k | 96.2% | 0.029 | 689 | 0.858 / 0.860 |
| `track2_cross_pusht_tree_sm2_ens4_reach_odom` | `head` | `beam` (`tree_sm2`) | 0.3 / `reach` | 25.4% | 3,447 | 114k | **97.4%** | **0.020** | 529 | **0.881 / 0.914** |
| **`track2_cross_pusht_headcem_tree_ens4_reach_odom`** | **`head+cem`** | `beam` (`tree_sm2`) | 0.3 / `reach` | **35.2%** | 4,143 | 37.7M | **98.7%** | **0.005** | 1,614 | **0.885 / 0.857** |
| `track2_..._commit_pdir0p8_odom_r20` *(negative)* | `head` | `beam` (`tree_sm2`) | 0.2 / `reach` | **4.6%** | 1,939 | 601k | 75.2% | 0.216 | 12,137 | 0.730 / 0.882 |

* **Takeaway:** Combining `head+cem` local refinement + `tree_sm2` + `OptionEnsemble` (`reach`-filtered bank mix 0.3) + `odom` reaches **`35.2%`**: **`+26.0 pp`** over flat $\pi$, **`+18.0 pp`** over `fm_proposer`, **`+15.0 pp`** over base `hier`, and **`+9.8 pp`** over BC-only `tree_sm2+ens4+reach+odom` (all $p_\text{cl}=0.0000$, 376 clusters). Enabling `commit=1 + p_direct=0.8 + finish_radius=20` causes catastrophic premature homing (`12,137` homing blocks, **`4.6%`**).

---

### G. Controller-Swap Controls (`TwoRoom` CEM-Swap, `Aniso` PushT, `Cube` CEM-Swap & Cross-Cube)

Sources: [`paper_controls/tworoom/eval.csv`](paper_controls/tworoom/eval.csv), [`paper_controls/cube/eval.csv`](paper_controls/cube/eval.csv), [`paper_controls/pusht/eval.csv`](paper_controls/pusht/eval.csv), [`smdp_controls/`](smdp_controls), [`step1_fix/`](step1_fix).

1. **TwoRoom CEM-Swap (`quentinll/lewm-tworooms`, `controller=cem`, `budget=H`, `eps=10.72`, `val`, $N=500$):**
   * At **`off50` (`b=50`):** `flat_cem_pi` **34.6%**, `fm_prop` **30.0%**, `stale_bc_dH` **36.6%**, `adapted_hilbert` **41.6%**, **`adapted_dH_linear` 42.6%** (`+8.0 pp` vs flat CEM, $+6.0\text{ pp}$ vs stale BC $d_H$, $p_\text{cl}=0.0051$; `full_cem_h5` reaches `51.4%` at `75.0M` pred rows).
   * At **`off75` (`b=75`):** `flat_cem_pi` **14.8%**, `fm_prop` **20.0%**, `stale_bc_dH` **21.6%**, `full_cem_h5` **24.2%** (`112.5M` pred rows, `2,371s`), `adapted_hilbert` **28.6%**, **`adapted_dH_linear` 32.2%** (`1.83M` pred rows, `256s`): beats stale BC `dH` by **`+10.6 pp [+5.6, +15.7]`** ($p_\text{cl}=0.0000$), flat CEM by **`+17.4 pp`** ($p_\text{cl}=0.0000$), and full H=5 CEM by **`+8.0 pp [+2.4, +14.0]`** ($p_\text{cl}=0.0095$) with **61× fewer LeWM rollouts**, and leads adapted `hilbert` by `+3.6 pp [-0.6, +7.8]` ($p_\text{cl}=0.1046$).
2. **Anisotropic PushT Clean Controls (`aniso0x0.2-`, `off100`, `b=300`, `val`, $N=500$):**
   * After fixing unhandicapped fallback (`90ecdad`), `step1_fix`: `relearned hilbert` 19.2%, `stale dH_linear` 18.6%, `relearned dH_linear` `19.6% / 21.4% / 21.6%` (`618–1,295` fallback hops vs `14`). With `fallback=none` (`paper_controls` `step1_clean_nofb` & `smdp_controls`): `stale dH_linear` **18.4%**, `relearned dH_linear` **18.6%** (`pdir=0.8`) / **20.6%** (`nogate`) / **22.2%** (`g0.5 nogate`), `relearned hilbert` **19.8%**, `aniso dH[qrl] nofb` (`smdp_controls`) **19.2%** (vs `18.8%` `dH[smdp]`). Differences `+0.8 to +2.4 pp` are within 95% CIs (`p_cl >= 0.31`, 327 clusters).
3. **Cube CEM-Swap & Cross-Episode Cube (`N=100`):**
   * **Cube CEM-swap (`off150`, `b=150`):** `full_cem_h5` `9%` (`45.0M` pred rows), `fm_prop` `8%`, `adapted dH_linear` `6%`, `stale dH` `6%`, `adapted hilbert` `4%`, `flat_cem_pi` `4%` (`real_hop_success=0.37–0.62`, `real_ece=0.34–0.38`).
   * **Cross-Episode Cube (`cross_episode=1`, `head`, `N=100`):** `hier hilbert (snap0, pdir0.8)` hits **`87%` (`b=150`) / `88%` (`b=250`)**, crushes `fm_prop` (`60% / 67%`, $+27 / +21\text{ pp}$, $p_\text{cl}\le 0.0003$), and edges out `flat pi` (`82% / 81%`, $+5 / +7\text{ pp}$, $p_\text{cl}=0.30 / 0.068$).

---

## 4. Failure Diagnostics (`diag/` & `fail_diag/`)

Sources: [`paper_controls/pusht/diag/off150_summary.txt`](paper_controls/pusht/diag/off150_summary.txt), [`cross_pusht_summary.txt`](paper_controls/pusht/diag/cross_pusht_summary.txt), [`fail_diag/pusht/failures_off150.json`](fail_diag/pusht/failures_off150.json).

* **Oracle vs Base 1-Hop FM (`fail_diag`, PushT `off150`):** Across 4 runs (`56.7–59.4%`), **79.2%** of episodes are solved by at least one run while **20.8%** are never solved (`oracle_k2` `51.5%`, `oracle_k5` `49.0%`). Adding the 15 `beam` + `track1` configurations ([`off150_diag.json`](paper_controls/pusht/diag/off150_diag.json), 19 runs total) pushes `any`-of-19 to **91.2%** (`8.8%` never solved, `6.4%` always solved, pairwise disagreement `27.7%`).
* **Effect of `odom` Finisher on `near_miss` Errors (`off150_diag.json`):** Without `odom`, `near_miss` closest approach has `agent 16.0–18.6 px`, `block 12.5–17.4 px`. With `odom` (`66.8%` / `68.1%`), `agent_px` drops to **5.2–5.3 px**, exposing remaining failures as mid-episode `drifted` (`26.0–26.8%`), `stalled` (`30.7–36.4%`), and block placement (`22.5–23.5 px` / `36 deg` across all failures).
* **Cross-Episode PushT (`cross_pusht_diag.json`, 6 runs, $N=500$):** `54.4%` never solved; failures on the `35.2%` `head+cem` run break into `drifted` (`31.8%`), `stalled` (`26.5%`), `improving` (`17.9%`), `near_miss` (`13.3%`), and `no_progress` (`10.5%`), with `retreating_cmds=0.487` on failed episodes vs `0.314` on solved episodes.

---

## 5. Open Research Questions

1. **Closing `68.1% -> 76.6% -> 91.2%` on PushT `off150`:** Combining Flow-$\pi$ (`pillars`: `76.6%`) with `tree_sm2` / `OptionEnsemble` / `odom` has not been evaluated at `N=1,000` yet (`exp2b` only ran `learned` + `m1` Flow-$\pi$ = `73.5%`), nor have multi-seed checkpoints (`s0/s1/s2`) been run for `track1`, `track2`, or `pillars`.
2. **Efficient Cross-Episode PushT (`35.2%`) Without `37.7M` CEM Rollouts:** `head+cem` lifts cross-episode PushT `+9.8 pp` (`25.4% -> 35.2%`) at ~330× more LeWM predictor rows than BC `head`; selectively gating CEM fallback with `OptionEnsemble` `unc` could capture most of the gain cheaply, or pairing Flow-$\pi$ (`exp1/exp2`) with `stitched` subgoals (`exp5`) + `reach` + `odom`.
3. **Unifying `dH` and `hilbert` Cost Calibration:** Re-calibrating `w_dist` / normalizing `dH_linear` scale (`287.7` vs `11.3` random mean) or training regularized `res_dH` with calibrated margin scaling remains open to beat `hilbert` *both* nominally and under shift.
4. **Native Multi-Stage & One-Way Benchmarks:** `leom/collect_cube_double.py` was recently added; collecting multi-stage `cube-double`/`triple` and asymmetric maze datasets (as listed in [`../README.md`](../README.md)) will evaluate long-horizon stitching where flat policies fail without artificial handicaps.
