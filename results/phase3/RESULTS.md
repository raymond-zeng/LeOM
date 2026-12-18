# Phase 3 results • PushT

> **Follow-up on matched GPUs.** The [proposal-seed audit](../utility/README.md#pusht-interventions-and-sensitivity) revises the historical +4.0 pp calibration result to +1.6 pp for seed zero and +0.73 pp [−0.43, 1.91] across three proposal seeds. The original raw and calibrated arms used different GPU models. The tables below preserve the original runs.

**In the original comparison, calibration helped at depth five. It did not prevent the one-hop decline under wider search.** The calibrated single model reached 75.8% on nominal PushT and 30.4% on cross-episode goals. The strongest evidence for a benefit over flat Flow comes from the cross-episode cohort. The advantage over simple subgoal sampling remains uncertain.

![Phase 3 results](phase3.png)

[Figure PDF](phase3.pdf) · [All 26 runs](rates.csv) · [Paired contrasts](contrasts.csv) · [Diagnostic distributions](audit.json) · [Protocol and job IDs](README.md)

## 1. Calibration depends on planning depth

| M8-matched single | Raw success | Calibrated success | Raw → calibrated first timeout | Raw → calibrated progress error |
|---|---:|---:|---:|---:|
| K=1, S=8 | 73.2% | 73.1% | 5.12% → 6.53% | −0.146 → −0.180 |
| K=1, S=64 | 72.3% | 73.4% | 9.64% → 9.74% | −0.385 → −0.397 |
| K=1, S=768 | 68.2% | 67.0% | 13.65% → 12.35% | −0.539 → −0.540 |
| K=5, S=768 | 71.8% | 75.8% | 3.31% → 3.21% | −0.016 → −0.019 |

The five-hop raw arm was run in [Stage 1](../phase1/stage1/README.md). The first-command measures condition on the same 996 starts outside the snap radius. Error means realized minus predicted Hilbert progress. At width 768 the calibrated one-hop arm still chose long commands, averaging 6.09 blocks versus 6.15 raw. Its predicted first-command failure rose from 0.81% to 4.65%, which still understates the observed 12.35%.

* Widening from 8 to 768 at depth one cost 5.0 pp [−7.77, −2.27] raw and 6.1 pp [−8.48, −3.74] calibrated. The difference in width effects was −1.1 pp [−3.77, 1.65].
* At width 768 calibration changed success by −1.2 pp [−3.23, 0.90] at depth one and +4.0 pp [1.83, 6.15] at depth five. The exploratory difference in those effects was **+5.2 pp [2.22, 8.11]**. The raw depth-five control predates the new logging hooks. The cohorts, checkpoint hashes and controller protocol match, but the code revisions differ.
* Five-hop success under raw failure weights 5, 15, 50 and 150 was 71.8%, 72.3%, 72.9% and 74.2%. Temperature alone reached 74.2% and bias alone 74.0%. Full calibration versus weight 150 gave +1.6 pp [−0.59, 3.68]. A specific benefit from nonlinear scaling over stronger penalties remains unresolved.
* With the shared fit, five-hop success was −0.1 pp [−2.57, 2.30] against the archived ensemble and +2.0 pp [−1.05, 5.02] against uniform. This is insufficient for an equivalence claim. On all completed searched hops the calibrated single still predicted 1.60% failure against 5.82% timeouts.

## 2. Continuation quality, noise and search cost

| Ensemble condition | Success | Δ vs aligned 768×1, pp | First blocks | First timeout | Mean first A percentile |
|---|---:|---:|---:|---:|---:|
| Aligned 768×1, archived | 75.9% | Reference | 4.20 | 3.82% | — |
| Aligned 96×1 | 75.2% | −0.7 [−3.12, 1.74] | 4.13 | 3.01% | 32.8 |
| Aligned 96×8 | 74.5% | −1.4 [−3.62, 0.89] | 5.18 | 6.22% | 21.4 |
| Aligned 768×8 | 75.5% | −0.4 [−3.10, 2.37] | 5.45 | 7.63% | 19.2 |
| Global residual shuffle | 73.3% | −2.6 [−5.08, −0.10] | 5.24 | 6.63% | 15.4 |
| Within-horizon shuffle | 73.6% | −2.3 [−4.66, 0.10] | 4.80 | 6.02% | 22.1 |
| Within-candidate noise | 72.0% | −3.9 [−6.52, −1.35] | 5.25 | 6.63% | 14.6 |
| One-hop, horizon capped at 4 | 66.4% | −9.5 [−12.84, −6.28] | 2.63 | 2.01% | 0.0 |

A is the unmodified one-hop objective. Lower percentiles indicate stronger selection for that objective. All three disruption controls retained substantial selection. None cleared uniform at 73.8% or passed the two-point recovery gate. The measured noise intervention leaves a gap. The two shuffles differ by +0.3 pp [−2.25, 2.94], so the specific contribution of horizon preservation is uncertain.

**Candidate choice was unstable while aggregate performance changed little.** At 768×8 the first suffix and the mean selected the same candidate on 5.5% of initial decisions. Mean and best-of-eight agreed on 6.9%. These are within-run comparisons on the shared initial states. The mean within-candidate noise SD was 4.15, versus 4.84 for total residual SD and 3.76 for one-hop scores. Mean correlation between one-hop score and continuation increment was −0.24. The median ratio of across-candidate variance in mean score to within-candidate variance was 0.53, or 0.40 with the approximate finite-eight correction. The uncorrected mean was 2.28, indicating substantial heterogeneity. These measurements do not support assuming that systematic variance dominates most decisions.

Averaging versus one continuation at width 96 gave −0.7 pp [−3.23, 1.85]. The averaging-by-width interaction was +0.3 [−3.30, 3.99]. The 96×1 arm used 4.94 million option rows across all starts, versus 42.96 million for 768×1 and 236.54 million for 768×8. The 96×1 arm deserves a confirmatory comparison at much lower compute. Row counts are neither wall time nor FLOPs.

**The cap failed to match duration.** Counts at one through eight blocks were 332, 152, 256, 172, 36, 15, 8, 25 for the cap and 202, 93, 101, 125, 130, 156, 108, 81 for aligned depth five. Total variation distance was 0.393. On the 81 starts where aligned search executed eight blocks, the cap won 3 and lost 12. Among the 34 far starts in that subset, it won 2 and lost 5. This post-selection breakdown cannot identify the causal effect of duration. Executing eight blocks does not imply that the proposed horizon was eight.

## 3. Cross-episode transfer

| Method | Original 500 rerun | Added 500 | All 1,000 |
|---|---:|---:|---:|
| Flat Flow | 23.8% | 24.2% | 24.0% |
| Uniform proposer | 24.8% | 27.6% | 26.2% |
| Geometry | 25.8% | 27.2% | 26.5% |
| Raw single | 30.8% | 29.0% | 29.9% |
| Raw ensemble | 28.6% | 28.6% | 28.6% |
| Calibrated single | 31.2% | 29.6% | **30.4%** |
| Calibrated ensemble | 28.6% | 27.0% | 27.8% |

The calibrated single gained **+6.4 pp [1.66, 11.11] over flat** (133 wins, 69 losses), +4.2 [−0.29, 8.77] over uniform (110 wins, 68 losses), +3.9 [−0.39, 8.45] over geometry and +0.5 [−3.46, 4.50] over the raw single. Calibration changed ensemble success by −0.8 pp [−4.79, 3.20]. There is no demonstrated cross-episode calibration benefit. The prespecified 5–10 pp separation from both uniform and geometry was not achieved.

Against uniform the calibrated single gained 6.4 pp [−0.23, 13.13] on the original pairs and 2.0 [−4.06, 8.05] on the added pairs. The original 500 were rerun in the larger batch. The recorded rates differ from Phase 2, even with the same ordered pairs. Do not count them twice. The added pairs can also share endpoints with the first half.

## 4. Scope and next decision

Both Slurm arrays completed all 26 tasks with exit code zero. The audit checked ordered pairs, disjoint calibration IDs, the shared hop digest, model hashes, scoring configurations, option-row accounting, time budgets and per-hop task hits. Across 26,000 trials there were 503,743 issued commands, 488,257 observable endpoints and 15,486 censored commands. Task successes remain in the denominator. Nominal results resample 176 source episodes. Cross-episode intervals independently resample 444 source and 334 goal episodes. All intervals use 10,000 paired bootstrap replicates and condition on one training seed. Comparisons are exploratory and unadjusted for multiplicity.

**Next experiment.** Repeat the raw/calibrated × one/five-hop comparison on a common code revision across independent training seeds. Include raw weight 150, uniform and the 96×1 planner. To test the duration explanation, match the predicted duration distribution conditional on initial state before executing commands. Freeze that rule on separate data and verify the realized duration histogram. The hard cap did not isolate that mechanism.

Rebuild with the local trace exports using `python -m scripts.phase3_audit --campaign results/phase3`, followed by `python -m scripts.phase3_plot`. Compact outputs are in this directory. Full per-arm archives remain in the research workspace.
