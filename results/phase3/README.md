# Phase 3 PushT protocol

**[All 26 arms completed. Read the results and paired comparisons](RESULTS.md).** The first decisions below are archived Phase 1–2 evidence. [Exact array indices](arms.txt) · [First-decision diagnostics](first.json) · [Run definitions](../../scripts/phase3.py) · [Tests](../../tests/test_phase3.py)

## Launch record

CPU job 7813691 verified the [episode pools](pool.json). Job 7813748 fitted both [calibrators](cross_fit.json) on the same 8,192 imagined hops. Single-model scale and bias were 0.32667 and 0.36813. Ensemble scale and bias were 0.40881 and 0.16131. Both uncertainty coefficients were zero. Array 7813773 covers indices 0–22 and 24. Array 7813774 covers indices 23 and 25. Both arrays run under `scratch/LeOM/branch_smoke_01/stage1_18/p3runner` on PACE.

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

Use the offline proposer, seed 0, the original manifest, Flow M8 r12, forced snaps, T=8, ε=10.21, minimum hop distance 5, weight 1 on duration and 4 on terminal Hilbert cost. Failure weight is 5 unless specified. Nominal rows keep the original off150 cohort. The matrix contains 26 evaluations of 1,000 starts each and a separate shared calibration fit.

| Array IDs | Intervention | Primary comparison |
|---|---|---|
| 0–6 | Cross-episode flat, uniform, geometry, raw single, raw ensemble, calibrated single, calibrated ensemble | Calibrated single versus uniform, geometry and raw ensemble. Calibrated ensemble versus raw ensemble |
| 7–8 | Nominal ensemble S=96 with one or eight continuations | Effect of averaging at fixed width |
| 9–10 | Global and within-horizon residual shuffles | Aligned K=5 versus controls at S=768 |
| 11 | K=1 with FM horizons uniform 1–4 | Does restricting candidate horizons reproduce the shorter durations and task gain? |
| 12–14 | Raw matched single, K=5, failure weights 15, 50, 150 | Compare with existing weight 5 and full calibration |
| 15–16 | K=5, scale alone and bias alone | Decompose the fitted transform |
| 17–19 and 20–22 | K=1 raw and calibrated M8 single, widths 8, 64, 768 in order | Paired difference in width effects, calibrated minus raw |
| 23 | Nominal ensemble S=768 with eight continuations | Fixed-width replication of the averaging test at full breadth |
| 24 | Full shared calibration at K=5 | Repeat the nominal reference with the same calibration used for cross-episode goals |
| 25 | Gaussian noise from within-candidate variance at S=768, M=8 | Compare K=1 plus estimated Monte Carlo noise with aligned depth five |

Reuse the archived K=5 raw matched single and K=1,5 ensemble controls. All comparisons remain exploratory with one training seed. Earlier K=1 single runs used the M1-adapted model, so raw M8 controls are required for a clean width interaction.

### Continuation controls

The [planner](../../leom/planner.py) evaluates the first commands and their costs once. [Continuations](../../leom/factorial.py) holds the first commands fixed, preserves the original first suffix stream and independently seeds the other seven by pair, replan, suffix, depth and retry. Slot zero still commands the goal at every depth, making its suffixes identical. All other slots retain the existing retry and short-hop penalties.

Let A be the width-S vector of one-hop scores including the Hilbert terminal term. Let B_m be the original minimum over all five prefix scores for suffix m, including the one-hop prefix. Each component of D_m = B_m − A is nonpositive.

* Eight continuations select argmin of the mean of B_m. Minimizing over all 8S chains would increase optimism. The mean still contains the within-chain prefix minimum, so it cannot eliminate all optimization bias.
* Global shuffle adds a permutation of D_0 to A within each decision. Within-horizon shuffle groups by the final FM horizon after retries. Direct slot zero has a singleton group in that control. Both leave hard-penalized roots untouched. The global control measures disruption of both systematic and spatial alignment. The within-horizon control preserves systematic compensation associated with the proposed horizon, which can differ from realized duration.
* Noise uses the square root of the mean within-candidate sample variance across eight suffixes. Standardized Gaussian draws have zero mean and unit population variance across eligible candidates per decision. This deliberately removes the between-candidate component of residual variability. It still ignores heteroskedasticity. A zero estimate reproduces K=1 selection. The control scores K=1 but computes all eight suffixes at the current state.
* The horizon cap changes the FM horizon only. Slot zero remains available and the timeout stays eight blocks. Compare the full observed duration histogram with [the K=5 target](first.json) and report total variation distance. A capped arm with different realized durations cannot resolve the duration hypothesis.

The trace records root score and SD, correlation of A with D_0, chosen one-based A rank, its percentile (zero is best), selected horizon, eligible count, SD of D_0 and first-choice changes. For M=8 it also records mean prefix, within-candidate variance, across-candidate variance of mean B and mean D, rank of the first suffix winner, and top-choice agreement of mean versus minimum B. The legacy integer prefix is suffix zero under averaging and one for artificial scores. Diagnostics exclude hard-penalized roots. The audit reports the requested variance ratios and a finite-M adjustment subtracting (1−1/S_valid)/8 under independent suffixes. It reports undefined zero-noise ratios separately. Ratios describe model scores and cannot identify task-relevant information alone.

With cached roots the cost is S × (1 + 4M) option rows. S=96,M=8 uses 3,168 rows versus 3,840 for S=768,M=1. These match chain count only. S=768,M=8 uses 25,344 rows, 6.6 times baseline. Suffixes run sequentially to bound memory. Count four model evaluations per ensemble row, report wall time and total rows separately. Both full 768×8 arms are isolated for scheduling.

Aligned depth five beating shuffled and noise controls at similar durations would support useful state-dependent information. A tie requires sufficiently tight intervals before concluding noise suffices. Averaging also changes which prefixes win. A drop after averaging alone cannot distinguish noisy regularization from a preference for rare high-value continuations.

### Calibration and inference

The historical nominal fit was 0.316029 and 0.455414. All new fits use a shared pool across tasks. The following illustrative weight equivalents refer to that historical fit. Temperature-only multiplies logits by this scale. Bias-only adds this bias. The full transform uses both. The calibrated penalty at raw logit 2, 4 or 6 equals the raw penalty with a failure weight of about 11.4, 45.4 or 183.7 respectively. A scalar sweep is therefore a control for approximate decision effects over the encountered range.

Cross-episode starts extend the original 500 ordered pairs to 1,000 using the same deterministic sampler and disjoint endpoint pools. Reject prefix changes. CPU preflight 7813691 verified the previous 500 ordered pairs, 444 source and 334 goal episodes. Of 934 validation episodes, 156 remain after excluding both endpoint pools and 137 after additionally excluding nominal evaluation. These 137 episodes span 13,806 rows, median length 99 versus 124 across validation. This selection bias limits generalization. The same fit is reused per model on both tasks. This is an evaluation-disjoint subset of validation. Existing training IDs cannot be retroactively held out. Fit both models on precisely the same 8,192 imagined hops and store their digest. For the ensemble, average probabilities, take the logit, then fit scale and bias with uncertainty shrinkage disabled. Compare predictions on common candidates separately from calibration among each planner's selected commands. Success alone cannot establish a probabilistic mechanism.

Report the original and added 500 separately, then the pooled exploratory effect. The additional pairs can share endpoint episodes with earlier pairs. Use a paired pigeonhole bootstrap resampling both axes and retain pair weights. Doubling pair count need not shrink intervals by a fixed factor. A compositional advantage needs both uniform and geometry comparisons. A near tie with the ensemble does not establish equivalence. Report contrasts directly and avoid a ratio of estimated gains.

## Decision rules

A control reaching 72.5–74% while selecting nearly random A ranks is inconclusive. The original uniform proposer has no direct slot or retry filter, so the infinite-noise limit only approximates it. For strong evidence of recovery require a paired lower 95% bound above uniform, a lower bound above −2 pp versus aligned K=5, and mean chosen A percentile below 0.40 on the 996 first decisions (random expectation approximately 0.50). The 2 pp margin and rank cutoff are exploratory choices. Use the same cluster resamples for paired contrasts. Distinguish global disruption, within-horizon disruption and independent noise. A successful control supports sufficiency under this intervention, not a unique causal explanation. A wide interval remains inconclusive.

Compare the complete duration histogram of the cap with the archived K=5 histogram. The 81 eight-block starts describe realized duration, not eight-step FM proposals. Treat the subset selected by K=5 duration as descriptive. Far starts use initial Hilbert cost at or above the median and do not necessarily correspond to easy starts.

## Execution boundary

The [Slurm runner](../../scripts/pace_phase3.sh) expects the Stage 1 workspace with Phase 2 cross and disjoint exports, plus the updated local modules. Create the phase3 output directory before Slurm opens its log. List with `python -m scripts.stage1 --phase3 --list`. Use the fit argument once before any calibrated arms. Submit array indices 0–22 and 24 with a concurrency limit. Arms 23 and 25 need longer allocations. Run `python -m scripts.phase3_audit --campaign results/phase3` after fetching outputs to analyze first decisions, ranks, continuation statistics, paired task contrasts and the cap histogram. The audit explicitly lists missing arms.
