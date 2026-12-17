# Phase 3 PushT protocol before submission

**Status** — CPU audit and local runner tests complete. No Phase 3 GPU results. [Exact array indices](arms.txt) · [First-decision diagnostics](first.json) · [Run definitions](../../scripts/phase3.py) · [Tests](../../tests/test_phase3.py)

## What changed on the same starts?

The [CPU audit](../../scripts/phase3_audit.py) matches ordered starts, model hashes, scoring settings and non-snap indices across the archived M8 ensemble runs at width 768. All 996 eligible first decisions had observable endpoints. Intervals are paired percentiles from 10,000 resamples of 176 source episodes, equal weight per start.

| First command | Depth 1 | Depth 5 | Depth 5 minus 1, 95% interval |
|---|---:|---:|---:|
| Duration, blocks | 6.06 | 4.20 | −1.86 [−2.11, −1.60] |
| Predicted failure | 1.425% | 0.578% | −0.85 pp [−1.23, −0.48] |
| Observed timeout | 12.05% | 3.82% | −8.23 pp [−11.22, −5.53] |
| Hilbert progress | 3.61 | 2.30 | −1.31 [−1.46, −1.17] |
| Realized minus predicted progress | −0.301 | +0.063 | +0.365 [0.274, 0.460] |
| Direct goal | 1.10% | 0.70% | −0.40 pp [−1.32, 0.55] |

101 starts timed out only at depth one and 19 only at depth five. Eight-block commands fell from 293 to 81, while one-block commands rose from 44 to 202. Aggregate progress per block fell from 0.596 to 0.547. This motivates testing whether duration selection explains the depth gain. It cannot establish mediation from observational traces.

## Matrix and estimands

Use the offline proposer, seed 0, the original manifest, Flow M8 r12, forced snaps, T=8, ε=10.21, minimum hop distance 5, weight 1 on duration and 4 on terminal Hilbert cost. Failure weight is 5 unless specified. Nominal rows keep the original off150 cohort. The matrix contains 24 evaluations of 1,000 starts each and a separate shared calibration fit.

| Array IDs | Intervention | Primary comparison |
|---|---|---|
| 0–6 | Cross-episode flat, uniform, geometry, raw single, raw ensemble, calibrated single, calibrated ensemble | Calibrated single versus uniform, geometry and raw ensemble. Calibrated ensemble versus raw ensemble |
| 7–8 | Nominal ensemble S=96 with one or eight continuations | Effect of averaging at fixed width |
| 9–10 | Shuffle continuation improvements or use matched Gaussian noise | Aligned K=5 versus controls at S=768 |
| 11 | K=1 with FM horizons uniform 1–4 | Does restricting candidate horizons reproduce the shorter durations and task gain? |
| 12–14 | Raw matched single, K=5, failure weights 15, 50, 150 | Compare with existing weight 5 and full calibration |
| 15–16 | K=5, scale alone and bias alone | Decompose the fitted transform |
| 17–19 and 20–22 | K=1 raw and calibrated M8 single, widths 8, 64, 768 in order | Paired difference in width effects, calibrated minus raw |
| 23 | Nominal ensemble S=768 with eight continuations | Fixed-width replication of the averaging test at full breadth |

Reuse the archived K=5 raw and calibrated matched single and K=1,5 ensemble controls. All comparisons remain exploratory with one training seed. Earlier K=1 single runs used the M1-adapted model, so raw M8 controls are required for a clean width interaction.

### Continuation controls

The [planner](../../leom/planner.py) evaluates the first commands and their costs once. [Continuations](../../leom/factorial.py) holds the first commands fixed, preserves the original first suffix stream and independently seeds the other seven by pair, replan, suffix, depth and retry. Slot zero still commands the goal at every depth, making its suffixes identical. All other slots retain the existing retry and short-hop penalties.

Let A be the width-S vector of one-hop scores including the Hilbert terminal term. Let B_m be the original minimum over all five prefix scores for suffix m, including the one-hop prefix. Each component of D_m = B_m − A is nonpositive.

* Eight continuations select argmin of the mean of B_m. Minimizing over all 8S chains would increase optimism. The mean still contains the within-chain prefix minimum, so it cannot eliminate all optimization bias.
* Shuffle selects argmin of A plus a random permutation of D_0 within each decision. This preserves the one-hop terminal term and empirical distribution of improvements. It breaks their assignment to first commands. The permutation includes slot zero. Inspect direct selection separately.
* Noise selects argmin of A plus independent per-root Gaussian draws, centered and standardized within the root, scaled by the population standard deviation of D_0. Zero variance recovers K=1. This scores a one-hop decision but costs five hops to estimate the scale. Matching mean and variance does not reproduce tails or state-dependent noise.
* The horizon cap changes the FM horizon only. Slot zero remains available and the timeout stays eight blocks. Compare the full observed duration histogram with [the K=5 target](first.json) and report total variation distance. A capped arm with different realized durations cannot resolve the duration hypothesis.

The trace stores root_score, selected_score, suffix_sd (first suffix across slots), first_choice_changed and mean_prefix for the three continuation controls. For M=8 the legacy integer depth records suffix zero. Use mean_prefix for the selected candidate's average depth. Shuffle and noise have no physical selected continuation and report depth one.

With cached roots the cost is S × (1 + 4M) option rows. S=96,M=8 uses 3,168 rows versus 3,840 for S=768,M=1. These match chain count only. S=768,M=8 uses 25,344 rows, 6.6 times baseline. Suffixes run sequentially to bound memory. Count four model evaluations per ensemble row, report wall time and total rows separately. The last arm is isolated for scheduling.

Aligned depth five beating shuffled and noise controls at similar durations would support useful state-dependent information. A tie requires sufficiently tight intervals before concluding noise suffices. Averaging also changes which prefixes win. A drop after averaging alone cannot distinguish noisy regularization from a preference for rare high-value continuations.

### Calibration and inference

The nominal scale and bias come from the episode-disjoint Phase 2 export, approximately 0.316029 and 0.455414. Temperature-only multiplies logits by this scale. Bias-only adds this bias. The full transform uses both. The calibrated penalty at raw logit 2, 4 or 6 equals the raw penalty with a failure weight of about 11.4, 45.4 or 183.7 respectively. A scalar sweep is therefore a control for approximate decision effects over the encountered range.

Cross-episode starts extend the original 500 ordered pairs to 1,000 using the same deterministic sampler and disjoint endpoint pools. Reject prefix changes. The shared fit excludes every source and goal episode used in the extended cohort. Fit both models on precisely the same 8,192 imagined hops and store their digest. For the ensemble, average probabilities, take the logit, then fit scale and bias with uncertainty shrinkage disabled. Compare predictions on common candidates separately from calibration among each planner's selected commands. Success alone cannot establish a probabilistic mechanism.

Report the original and added 500 separately, then the pooled exploratory effect. The additional pairs can share endpoint episodes with earlier pairs. Use a paired pigeonhole bootstrap resampling both axes and retain pair weights. Doubling pair count need not shrink intervals by a fixed factor. A compositional advantage needs both uniform and geometry comparisons. A near tie with the ensemble does not establish equivalence. Report contrasts directly and avoid a ratio of estimated gains.

## Execution boundary

The [Slurm runner](../../scripts/pace_phase3.sh) expects the Stage 1 workspace with Phase 2 cross and disjoint exports, plus the updated local modules. Create the phase3 output directory before Slurm opens its log. List with `python -m scripts.stage1 --phase3 --list`. Use the runner's fit argument once before calibrated cross arms. Submit array indices 0–22 with a concurrency limit and reserve 23 for a separate longer allocation. No jobs have been submitted. The cross-pair count, GPU memory, runtime and calibration artifacts still need verification on PACE.
