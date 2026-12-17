# PushT Phase 1

**Follow-up** — [Stage 1 closed-loop factorial, 18 arms](stage1/README.md)

PACE staging directory is `~/scratch/LeOM/branch_smoke_01`. The full dataset is under `phase1/cohort`. The PR includes the summaries. The original working directory also contains the cohort design, anchor index, run manifest, audit and diagnostic data. The simulator recordings and trained weights remain on PACE.

## End-to-end replication

Slurm array 7795568 used the same 1,000 ordered start and goal pairs from 176 episodes as the archive. See [paired results](parity.txt) and [evaluation summaries](eval/). Intervals use paired episode resampling, conditional on one regenerated seed.

| Method | Archived | Regenerated | Difference vs local flat M8, pp (95% CI) |
|---|---:|---:|---:|
| Flat M1 | 62.3% | 62.8% | −2.2 [−5.14, 0.73] |
| Flat M8, radius 12 | — | 65.0% | Reference |
| Stale OM, M8 | 76.6% | 73.0% | +8.0 [4.99, 11.05] |
| M1-adapted OM, M8 | 72.5% | 74.0% | +9.0 [6.00, 12.10] |

The historical stale advantage failed to replicate. Stale minus adapted was −1.0 pp [−3.80, 1.77]. Equal weighting of episodes gives +0.70 pp. The direction is fragile. Both hierarchies outperform flat local M8 on these starts. A single seed cannot establish training robustness.

The first renderer diagnostic in `eval/render` is invalid. Pymunk debug drawing used cached shapes after manual pose changes. Job 7797191 reindexed both bodies before rendering and wrote `eval/render_fixed`. The corrected comparison against the matched reset control was 64.3% versus 63.3%, +1.0 pp [−1.37, 3.47]. There were 85 rescues and 75 losses. The baseline initial-distance threshold below 15 selects just 17 starts from six episodes, with 3 versus 4 successes. This subgroup cannot resolve the homing hypothesis.

## Production collection

Jobs 7797192–7797194 completed screening, four shards and validation. The [audit](branch-audit.json) covers 200 distinct episodes, 50 per cell, 19,200 interventions and 4,800 hierarchical continuations. Maximum replay physics error was zero. Each hierarchical anchor took an additional 31.3 seconds on average. FM selection fired on 74.66% of 5,600 branches, including 57.0% outside the arrival ball. It changed actions on 4,172 branches. Direct selection fired on 349 of 800 branches. Of 1,400 FM slots, 575 began inside the ball, leaving 825 outside. Balancing selected rare states. Inverse probability weighting yields a Kish effective sample size of 72.3 for the full cohort.

## Shared-candidate results

Array 7797195 trained three M8 models for 40,000 steps each. Job 7797196 verified all 600 additional exports against checkpoint and source hashes. [Full scores](scores.json) include the direct candidate toggle, distributional reductions, geometry grid, hierarchical continuation subset, weighted estimates and paired intervals. The following balanced means include the direct candidate, score one hop and use flat M1 for continuation. Each column uses the same 200 episodes. M8 uses radius 12.

| Selector | M1 success | M8 success | M1 landing error | M8 landing error |
|---|---:|---:|---:|---:|
| Stale | 64.75% | 66.25% | 4.90 | 4.87 |
| M1 adapted | 65.00% | 66.88% | 4.84 | 4.75 |
| M8 matched | 64.75% | 65.75% | 4.86 | 4.70 |
| Flow, expected cost | 65.25% | 65.63% | 4.60 | 4.40 |
| Ensemble | 63.75% | 65.00% | 4.53 | 4.34 |

Landing error is the mean latent L2 error of predicted mean endpoints on FM slots. Across all controllers, 17,330 of 19,200 endpoints had complete blocks. The scoring run warned about empty means. Six M1 and twelve M8 anchors had no complete FM endpoints and were excluded from their respective error means. The script now marks those means missing explicitly. Success includes early hits on all 200 anchors. Hilbert regret requires complete outcomes across the candidate set, leaving only 155 M1 and 156 M8 anchors when direct is included. These errors and regrets are conditional on observability.

The M8 matched selector gained 0.50 pp over fitted geometry [−1.50, +2.62] and 0.62 pp over commanded with the same failure penalty [−1.25, +2.50]. The linear 80% contrast was −0.38 pp [−2.18, +1.35]. With direct excluded, matched minus geometry was +0.12 pp [−1.88, +2.13]. Neither the learned advantage nor the 80% geometry criterion is established. Stale and adapted disagreed on the best ungated command at 112 of 200 anchors. FM pair reversals totaled 479 in active contact and 503 in free motion out of 2,100 per group. The pilot concentration in contact did not persist.

M8 versus M1 gained 0.14 pp [−0.59, +0.89] over FM slots. Selecting the highest ensemble landing uncertainty slot for M8 added 0.23 pp [−1.41, +1.88] compared with choosing a uniform FM slot for escalation. This compares a single escalation per anchor. It leaves open the effect of repeated selection or CEM routing.

The next discriminating experiment is to hold the M8 policy, proposal streams, direct gate and duration and failure terms fixed, and cross terminal scoring with recursive state updates at depths 1, 2 and 5 in closed-loop evaluation. The end-to-end hierarchy advantage coexists with weak one-hop contrasts. This motivates testing recursive planning and repeated replanning before attributing the gain to improved endpoint prediction.

## Four-anchor pilot

CPU job 7795586 generated [the reset and replay audit](diagnostics/report.json) and [window counts](diagnostics/windows.json). The four position-compensated images have mean absolute differences of 0.548–0.599 on the 0–255 scale. Between 17.1% and 18.3% of pixels change in at least one channel. The NPZ files contain signed simulator minus dataset RGB differences. Each PNG shows absolute R, G, and B differences side by side, amplified eightfold. These images alone cannot establish an effect on success.

All four MSE draws matched exactly on every endpoint array for all 32 anchor and slot combinations. Production computes the forced MSE trajectory once, replays raw actions to recover hidden contact state, checks endpoint physics and termination, and then uses distinct continuation draws. This saves inference while retaining physics replay.

Among 112 FM M8 branches, all 24 starting inside the arrival ball fired for one block. Of 88 outside, 29 never fired, 55 fired once, and four fired twice. These are four anchor clusters. Keep radius 12 for production and measure the distribution again.

## Design and analysis

The manifest has 201 eligible episodes and 5,100 starts. The 1,000 archived draws cover fewer episodes. Sample 200 distinct episodes and a uniform start per episode. Screen the frozen M1 prefix every five steps with at least 80 remaining. Near means latent goal distance below 15. Active means contact in the last block or current signed separation at most zero.

The allocation menu targets 50 per cell and includes every available window-to-cell choice. When exact balance is infeasible, minimize squared cell counts subject to available cells. Record realized cell sizes and the menu. Each sequential probability multiplies the marginal window probability by the conditional menu frequency and the reciprocal of eligible times in the assigned cell. The hierarchical subset samples 12 far and 13 near episodes per contact category. It uses the stale OM and local M8. Batch composition is part of its random seed protocol.

After retrieving eval/ run `python -m scripts.phase1_parity` locally from the repository root. Inspect the paired rates and archived cohort alignment before launching. On PACE, after staging source and configs, `bash scripts/submit_phase1.sh` chains capture, four shards, checksum and identity checks, three model fits, prediction export and scoring. The batch scripts require the existing staging symlinks, replica weights and manifest.

The scores compare selection among eight fixed candidates or just the seven FM candidates. They estimate one forced hop followed by the specified continuation. They do not estimate the success of a replanning policy over a full episode. The geometry fit uses arrived FM branches only, separately inside and outside, with five folds by episode. The command and geometric controls share duration and failure scores with the controller-matched deterministic OM. Scores report unweighted means with exploratory episode bootstrap intervals and a separate inverse-probability weighted sensitivity estimate. The intervals omit sampling-design dependence and uncertainty from refitting geometry. The uncertainty comparison measures differential gain on the highest-uncertainty FM slot against a uniform slot. A deployment routing claim would require measuring total compute and full trajectories.
