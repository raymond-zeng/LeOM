# LeOM: an option model of the agent's own controller

Implementation of the *Hierarchical JEPA world model: revised research plan*
(Claude Doc, 2026-10-01). The high level is an **option model** O(z, c) of a
goal-conditioned controller π: for a state and a command (a subgoal latent) it
predicts where π lands, after how many steps, and whether it gets there. It is
learned entirely from π's closed-loop rollouts inside a frozen LeWM, and Phase 3
plans over commands scored on those predicted landings.

## Setup

```bash
uv sync                 # python 3.12, torch, stable-worldmodel, transformers<5
uv run pytest           # ~40 s on CPU; includes a PushT env smoke test
uv run python -m leom.toy_demo --fast    # Claim A mechanics on a 2-D world with ground truth
```

Without uv: `pip install -r requirements.txt` (same pins as `uv.lock`) in a Python 3.12
env, then run everything from the repo root. `run_cluster.sh` uses `uv run` when uv is
on the PATH and the active `python` otherwise (override with `PY=...`).

Pinned versions, and why:

* `stable-worldmodel==0.1.1` from PyPI. GitHub main is ahead (lazy imports, a
  `planning/` package), but git installs were not permitted on the machine this
  was written on. The code only uses what 0.1.1 has: LeWM modules, `World`,
  datasets, `SIGReg`. Its `LeWM.rollout` takes context and future actions as one
  sequence; `tests/test_lowlevel.py` checks our stepping matches it exactly.
* `transformers<5`. The released LeWM checkpoints use 4.x ViT key names (5.x
  renamed them), and the encoder is rebuilt as a plain HF `ViTModel` rather
  than through `stable-pretraining`, which pulls in Lightning, wandb and more.

Everything a run reads or writes stays inside this folder: datasets and checkpoints
in `data/` (`leom/__init__.py` points `STABLEWM_HOME` and the Hugging Face download
cache there, overriding any value already set in the shell; `LEOM_DATA` moves it), latent
caches in `latents/`, checkpoints in `runs/`, and CSVs in `results/`. `run_cluster.sh`
prints these locations at the top of the log.
`./setup_data.sh [task ...]` (default `pusht cube`) downloads whatever is missing with
`leom.fetch`, checks the dataset has the columns `encode` and `evaluate` read, and
runs the tests. Run it where there is internet; downloads resume if interrupted.

| Task | Released LeWM | Dataset (HF) | Size |
| --- | --- | --- | --- |
| pusht | `quentinll/lewm-pusht` | `galilai-group/lewm-pusht` (`pusht_expert_train.lance`) | 14 GB |
| cube | `quentinll/lewm-cube` | `galilai-group/ogb_cube_single` (`ogb_cube_single.lance`) | 20 GB |
| tworoom | `quentinll/lewm-tworooms` | `quentinll/lewm-tworooms` (`tworoom.tar.zst` → `tworoom.h5`; needs `zstd`) | 3.4 GB → 13 GB |
| cube-double | none: `leom.train_lowlevel` first | collect with `World.collect` | |

## Pipeline: plan phase → command

`run_cluster.sh` runs these in order (`TASK=pusht ./run_cluster.sh encode heads subgoal option eval`).
`LEWM=scratch ./run_cluster.sh` (stages `lewm encode heads subgoal option eval`) first trains a LeWM from
random init with LeWM's own recipe (10 epochs as in the LeWM paper, about 5 h on PushT;
`EPOCHS` overrides) and runs everything
on it, with its own `latents/`, `runs/` and `results/scratch/`. `LEWM=<run dir>` does the same for
any trained low level (e.g. a grounding arm). The low level is frozen once trained in every
case.

Checkpoints: every training stage overwrites its latest checkpoint (what later stages
read), keeps snapshots (`weights_epNNN.pt` every epoch, `heads*.stepN.pt` every
5k steps, `option*.roundN.pt` every round), and saves its latest optimizer state
(`train_state.pt`, `*.state.pt`). Rerunning a command resumes from that state, or skips
if training finished, so a job that hits its time limit can simply be resubmitted.
Delete the state file to retrain from scratch.

| Plan | Command | Module |
| --- | --- | --- |
| Phase 0: latent cache, rollout error through frozen probes, saturation curve, effective rank | `leom.encode`, `leom.diagnose` | `data.py`, `metrics.py` |
| Phase 0: oracle-subgoal ceiling curve (spacing 1/2/3/5 blocks = 5/10/15/25 steps) | `leom.evaluate --method oracle --spacing k` | `planner.OracleAgent` |
| Phase 1: π (goal-action head), d_ψ (QRL, IQE/MRN), Hilbert, contrastive IDM | `leom.train_heads` | `heads.py`, `distance.py` |
| Phase 1: grounding ablation (which losses reach the encoder) | `leom.train_lowlevel --arm {lewm,idm,dist,nosigreg,centered,all}` | `train_lowlevel.py` |
| Phase 1: flat planning arms | `leom.evaluate --method {pi,cem}` | `controller.py` |
| Phase 1b: multi-step self-rollout (LoRe weights), context noise, disagreement ensemble | `train_lowlevel --rollout-steps 5 --context-noise 0.1`; ensemble in `train_heads` | `losses.py`, `heads.DynamicsEnsemble` |
| **Phase 2 (critical path)**: imagined hops, option model, controller-time d_H, distance ladder, calibration | `leom.train_option` | `hops.py`, `stage2.py`, `distance.py` |
| Phase 2: calibration against simulator resets | `leom.evaluate --method hops --goal-offset 5k --budget 5(k+2)` | |
| Phase 2 gate: unconstrained vs restricted command search (Hi-LeWM-style: commands = dataset continuations of the nearest frame) | `leom.evaluate --method hier --search {unconstrained,restricted}` | `planner.CommandPlanner.plan_restricted` |
| **Phase 3**: command search, certification tiers, monitoring and revision, real-hop logging and fine-tuning | `leom.evaluate --method hier` | `planner.py` |
| Phase 3: learned subgoal proposer (hindsight head: the latent k blocks toward the goal, snapped to dataset latents) | `leom.train_subgoal`, then `leom.evaluate --method hier --search learned --subgoal ...` | `heads.SubgoalHead`, `planner.CommandPlanner.plan_learned` |
| Diagnostic: commands restricted to the eval episode's demonstration frames (does the scoring work given good candidates?) | `leom.evaluate --method hier --search demo` | `planner.CommandPlanner.plan_demo` |
| Phase 3: ablations, perturbations, data-fraction sweep, controller swap | `run_cluster.sh ablate swap` | |

Every run appends a row to `results/<task>/*.csv` (`$LEOM_RESULTS` moves the
root): calibration (ECE overall and per proposal source), ladder Spearman and
asymmetry, success rate, predictor rows and FLOPs, option-model rows,
certification tiers, revisions by trigger, and real-hop calibration.

## Conventions

* **Units.** One predictor step = one action block = `frameskip` env steps (5).
  τ, T_max, d_H and hop lengths are all in predictor steps.
* **Window.** LeWM conditions on the last 3 latents and the block leaving each
  of them; `lowlevel.Window` carries that history through every imagined rollout.
* **Actions.** z-scored per env-action dim with dataset statistics, as LeWM was
  trained. Only `evaluate.LatentPolicy` converts back to raw actions.
* **ε** (arrival radius) defaults to 2 × the median latent gap between
  consecutive blocks (`data.EPS_SCALE`, about 10 on PushT), and is stored in the
  checkpoints. At 0.5 × the oracle subgoals often timed out instead of arriving and
  lost 30 points; `evaluate --eps` overrides it.
* **Loss-weight cap.** At most four tunable weights reach the encoder.
  `losses.LossRegistry.check_cap()` enforces it in every entry point; stage-2
  losses are registered as not reaching it.
* **Data fractions** subsample whole episodes. Downstream splits default to
  `--split-seed 0` and 5% validation independently of `--seed`. Use
  `--pair-seed 0` in evaluation to pair windows across training seeds.
  For a reproducible partition, set DATASET_REVISION to the immutable source ID
  and run `python -m scripts.make_split --task pusht --dataset-revision "$DATASET_REVISION" --out splits/pusht.json`.
  Pass `--split-manifest splits/pusht.json` to encoding, training and evaluation.
  Make a new manifest per fraction. Scratch backbone training without a manifest
  still uses the whole dataset. With a manifest it restricts clips and action
  statistics to training episodes, and encoding reads this policy from config.json.
  Released backbone exposure remains unknown. Use fresh output paths for legacy
  training runs whose optimizer states lack split identity.
* **Stored data at test time.** The plan's planner stores nothing, but this one
  samples its command proposals from the training latents (a 192-dim vector per
  frame, not frames). `evaluate` reports `bank_rows` and `ngc_nodes` so the
  memory comparison with Metro-WM is honest. `--search learned` proposes commands
  with a learned head but still snaps them to bank latents; `--snap 0` uses the raw
  proposals and needs no bank.

## The stage-2 loop (`train_option`)

Each round: (1) generate a pool of imagined hops. Starts are dataset windows and
commands mix five sources: a later latent in the same trajectory, another
trajectory's latent, a perturbed later latent, a perturbation of the start latent,
and the planner's own commands. (2) Mask hops whose summed ensemble disagreement
is above the 90th percentile. (3) Train O and d_H. (4) Run the full hierarchy
inside the frozen model from dataset starts toward dataset goals, recording every
(state, command) pair the search produced. The next pool re-imagines those pairs,
so the option model is trained where the planner actually goes, including states
only the agent reaches. Step 4 is the plan's "commands the planner proposes join
the proposal", extended to the planner's start states. The toy shows why it is
needed (below).

## Toy validation (`leom.toy_demo`)

A point in the unit square with a wall at x = 0.5, pierced by a one-way door
(left to right only). The latent is the position and the world model is exact,
so every failure belongs to the controller (greedy π stalls on the wall) or to
the learned heads. `--fast` takes about 30 s:

| Measure | Value | Reading |
| --- | --- | --- |
| Option-model ECE / accuracy, held-out imagined hops | 0.006 / 0.98 | calibrated where the data is |
| Per-anchor Spearman vs BFS: l2 · data-time QRL · d_H | 0.47 · 0.57 · 0.60 | the ladder orders as expected |
| d_H through the door, left→right vs right→left | 8.7 vs 15.9 | directed; true values are 8 vs ∞ |
| Predicted success at wall-hugging states, short commands across | 0.98 (truth 0) | **overconfident off the data** |
| Crossing tasks: π at goal · ours (d_H) · ours (l2) · commanded ablation | 0 · 0.06 · 0 · 0 | |

The crossing tasks fail for a reason the plan anticipates in its decision fork:
"unconstrained command search still fails despite calibration". Once π is pressed
against the wall, the planner proposes short commands just across it, and the
option model, which never saw such states, predicts success. Coverage rounds
(`--rounds 3`, ~15 min) harvest exactly those states: wall-hugging (state,
command) pairs grew from 227 to 602 over three rounds, and predicted success
there fell from 0.996 to 0.56. Crossing success only rose from 0.06 to 0.16,
though, so the loop moves the right way but slowly on this deliberately sharp
obstacle. Levers on real tasks: more rounds and `--pair-frac`,
`evaluate --online-finetune` (real hops), and lower `--p-hi` so more hops get an
imagined check before they run. On real tasks the same overconfidence shows up
as `sim_ece` (`evaluate --method hops`, calibration against simulator resets) and
`real_ece` (executed hops) being much worse than the imagined-hop ECE.

## Results

* **[`results/README.md`](results/README.md)** — Canonical guide across all 25 `results/` directories (`pillars/`, `paper_controls/`, `lewam/` & `lewam_cmp/`, `om_ablation/`, `smdp_controls/`, `flow_subgoal_ice/`, `audit_1000/`), protocol caveats (`step1` fallback fix, `dH` scale, `budget=H` vs `2H`, `cross_episode`), episode-clustered statistics ([`results/paper_controls/stats_summary.json`](results/paper_controls/stats_summary.json)), and exported failure-trace diagnostics ([`results/paper_controls/pusht/diag/`](results/paper_controls/pusht/diag), [`results/fail_diag/pusht/`](results/fail_diag/pusht)).

## Not implemented here

* **External baselines:** Metro-WM, Dual-WM, H-JEPA, VQ-WM, LeWAM, HWM, FlexiWorld,
  CTWM, AdaReP, SAGE, WorldDP, Aim Short to Reach Far. Run them from their own
  code on the same `eval_starts` protocol (seeded dataset rows, LeWM's
  goal-offset convention).
* **Ladder rung 2 (CTWM):** it needs CTWM's retrained encoder; run its code, encode
  with `leom.encode --lewm <ctwm ckpt>` if it exports LeWM-format weights.
* **Phase 1b:** the NextLat belief-state transformer, Fast-LeWM / VLWM fast
  rollouts, and prefix self-consistency.
* **Phase 2 step 3:** the learned high-level latent E_H, and the top-down 2×2
  (only its low-level arms exist, in `train_lowlevel`).
* **Enigma's RandGoal and colored-square tests, and robot-vs-object
  sensitivity:** these come from the Enigma repo and need pixel edits;
  `metrics.ranking_agreement` exists but is not wired to an env.
* **Visual-variation perturbations:** stable-worldmodel applies them through
  reset options, which its dataset-driven evaluation does not pass through.
* **Episodic-mode evaluation.** `evaluate.LatentPolicy` assumes stable-worldmodel's
  dataset-driven mode (one episode per env). It does not reset per-env state on
  auto-reset (`_needs_flush`). The 100-env pool is LeWM's protocol but was only
  smoke-tested on PushT; MuJoCo tasks may need smaller `--num-eval` chunks.
* **Datasets for the multi-stage and one-way tasks** (cube-double/triple, scene,
  visual stitch and teleport mazes, one-way doors): collect them with
  `World.collect`, then train a LeWM with `train_lowlevel`.
