# TwoRoom CEM-swap pilot and PushT checks

## PushT audit

[Cross-episode measurements and nominal decision comparisons](cross_audit.json) use the archived Phase 3 and Stage 1 traces. The [Phase 3 paired intervals](../phase3/contrasts.csv) apply to task success. Hop averages describe each policy's own selected commands and weight long episodes more heavily. They exclude forced goal snaps and hops censored by task termination or deadline before an observed outcome.

| Cross-episode policy | Completed | Steps per hop | Predicted failure | Timeout | First timeout | Task success |
|---|---:|---:|---:|---:|---:|---:|
| Single | 24,600 | 8.79 | 0.22% | 6.31% | 13.53% | 29.9% |
| Calibrated single | 25,894 | 8.41 | 1.92% | 5.62% | 11.82% | 30.4% |
| Ensemble | 27,427 | 7.99 | 0.36% | 4.74% | 11.74% | 28.6% |
| Calibrated ensemble | 28,609 | 7.65 | 1.62% | 4.12% | 10.93% | 27.8% |
| Geometry | 16,679 | 13.01 | 1.60% | 15.89% | 22.07% | 26.5% |
| Uniform | 9,874 | 22.59 | — | 41.98% | 34.51% | 26.2% |

The calibrated single still understates failures by 3.70 pp overall and 8.73 pp on resolved first commands. The calibrated ensemble has the fewest timeouts among these arms and trails the calibrated single in task success. These outcomes leave both risk misestimation and poor task alignment plausible. Separating proposal coverage from ranking requires interventions on candidate sets or the value objective.

[The bias transform](../../scripts/phase3.py) reused the positive joint intercept +0.36812946 at scale one. It reduces the penalty for every fixed logit. For large positive logits the effective raw failure weight tends to 5 exp(−0.36812946) ≈ 3.46. At K=5 the bias-only arm changed 22/996 non-snap initial slots relative to the archived raw arm. These starts contributed four of the 22 net wins (75 wins and 53 losses overall). Later decisions, differences across runner revisions and sampling variability remain possible explanations. The stored first-hop predictions cannot reconstruct competing chains' cumulative risk and terminal cost margins.

The 768×8 ensemble and archived 768×1 ensemble agreed on 55/996 non-snap initial slots. The averaged arm gained 70 successes and lost 74 over all 1,000 pairs. Similar totals coexist with substantial individual differences. Demonstrating interchangeable first commands would require branching on these same states under a common continuation policy.

## Pilot protocol

Use the historical seed-zero TwoRoom heads, FM proposer and CEM option checkpoint with the released LeWM. The [runner](../../scripts/tworoom_pilot.py) verifies the exact ordered 500 off75 starts, builds a split using the cache digest as revision and checks the dataset episode population against the cache. Of 500 validation episodes, 286 supply evaluation starts and the remaining 214 supply 8,192 imagined calibration hops. This is an exploratory holdout from the original validation partition. Historical checkpoint and normalization exposure cannot be certified retrospectively.

The goal offset and budget are both 75 primitive steps. CEM uses horizon 4, 32 samples, two iterations and 32 elites as in the historical controller. All samples enter the update. Five primitive actions form a block. The command limit is eight blocks and the arrival radius is 10.71946. All arms use the Phase 3 goal snap and block-paired CEM randomness. Uniform samples one FM command with k uniform over 1–8. Planners have 768 candidates, a direct slot, Hilbert scoring and duration, failure and distance weights of 1, 5 and 4. This differs from the historical fixed-k proposer and direct-goal protocol. No geometry or width comparison is part of these five arms.

From the repository root on PACE, with the data, cache and checkpoints present, use a fresh output directory.

```bash
mkdir pilot
job=$(sbatch --parsable --array=0-3 scripts/pace_room.sh)
sbatch --array=4-5 --dependency=afterok:${job}_0 --kill-on-invalid-dep=yes scripts/pace_room.sh
```

Copy pilot JSON and NPZ files to this directory. With the prior PushT episode and hop files available, run `python -m scripts.room_report`. Task contrasts are paired percentage-point differences with 10,000 bootstrap draws clustered by evaluation episode. They quantify evaluation uncertainty conditional on a single training seed and shared fit.

## TwoRoom results

PACE arrays 7816185 and 7816186 completed the fit and five evaluations. The [shared fit](fit.json) gave scale 0.17178 and intercept −0.07922. [Paired results](room_audit.json) include the option query counts and denominators.

| Policy | Success | Difference from uniform in pp (95% CI) | First timeouts per 500 | Predicted / observed failure on completed non-snap hops |
|---|---:|---:|---:|---:|
| Uniform | 24.8% | — | 192 | — / 30.21% |
| Raw K=1 | 28.8% | +4.0 [0.20, 7.78] | 290 | 1.18% / 52.68% |
| Raw K=5 | 27.6% | +2.8 [−1.17, 6.80] | 156 | 0.31% / 27.56% |
| Calibrated K=1 | 29.0% | +4.2 [0.20, 8.24] | 259 | 14.54% / 46.77% |
| Calibrated K=5 | 28.6% | +3.8 [0.00, 7.82] | 157 | 10.63% / 27.51% |

Calibration changed success by +0.2 pp [−3.09, 3.43] at K=1 and +1.0 [−2.22, 4.20] at K=5. The interaction was +0.8 [−3.95, 5.60]. This interval includes zero and the exploratory PushT estimate. There is insufficient evidence to claim either replication or a difference between domains. Intervals are unadjusted for multiple exploratory comparisons.

All 500 first commands were outside the snap radius and none selected the explicit direct slot. Treating early task completion as a competing event, depth reduced first timeout incidence by 26.8 pp [21.53, 32.04] raw and 20.4 [15.24, 25.64] calibrated. The result survives excluding unresolved first commands (62.37% → 33.12% raw and 55.70% → 33.48% calibrated). Task success changed by −1.2 pp [−4.97, 2.64] and −0.4 [−4.33, 3.47] respectively. A command timeout can still leave a useful state. Recovery, task alignment and the short remaining budget are competing explanations.

A targeted follow-up would branch from common states on the K=1 and K=5 choices, continue with an identical controller and compare doorway crossings, remaining budget and task success. A longer-budget arm at the same goal offset would separate time pressure from waypoint choice. Record terminal distance and cumulative risk on the same candidate chains before and after calibration to test whether risk changes their ranking.
