# Do missed subgoals help?

**Keep the arrival penalty as a baseline.** Missing a subgoal can still move the agent toward the task goal. Removing the penalty made TwoRoom search choose less useful commands on average. Whether a penalty on landing uncertainty could do better remains open.

[Protocol, GPU allocation and reproduction](PROTOCOL.md) · [PushT branch audit](pusht.json) · [TwoRoom paired effects](room_summary.json) · [Figure PDF](utility.pdf)

## TwoRoom deadlines

Percent of the same 500 off75 starts solved by each deadline, across 286 episodes. The timeout column uses all first decisions and counts early task success as a competing event. Each panel uses the same controller for all rows. All primaries use L40S GPUs. The option model was trained with 32 elites, including when we evaluated with 8.

| CEM elites / 32 | Policy | First timeout | 75 | 150 | 225 |
|---|---|---:|---:|---:|---:|
| 32 | Uniform | 38.6 | 24.2 | 51.8 | 66.6 |
| 32 | K=1 raw | 57.0 | 27.6 | 63.6 | 83.0 |
| 32 | K=5 raw | 30.6 | 27.0 | 66.6 | 85.4 |
| 32 | K=1 calibrated | 51.8 | 29.0 | 66.0 | 81.2 |
| 32 | K=5 calibrated | 33.0 | 28.2 | 66.8 | 83.6 |
| 32 | K=1 no penalty | 70.4 | 25.6 | 53.4 | 69.2 |
| 32 | K=5 no penalty | 33.8 | 27.0 | 64.0 | 80.4 |
| 8 | Uniform | 32.6 | 28.6 | 51.4 | 64.6 |
| 8 | K=1 raw | 49.0 | 38.2 | 65.6 | 79.0 |
| 8 | K=5 raw | 24.4 | 38.8 | 73.2 | 87.2 |
| 8 | K=1 no penalty | 61.8 | 34.4 | 55.2 | 65.0 |
| 8 | K=5 no penalty | 30.6 | 37.0 | 67.2 | 79.4 |

**Penalty ablation.** At 75 steps, removing the penalty changed success by −2.0 pp [−4.26, 0.20] at K=1 and 0.0 [−1.36, 1.38] at K=5 with historical CEM. At 225 steps the changes were −13.8 [−17.66, −10.04] and −5.0 [−8.32, −1.79]. With eight elites the corresponding long-budget effects were −14.0 [−18.00, −9.98] and −7.8 [−11.20, −4.48].

**Depth and budget.** With eight elites, raw K=5 led raw K=1 by 0.6 pp [−3.68, 5.05] at 75, 7.6 [3.31, 12.07] at 150 and 8.2 [4.02, 12.55] at 225. The paired change in the depth advantage from 75 to 225 was +7.6 [2.24, 12.90]. With 32 elites the change was +3.0 [−2.20, 8.18]. At 225 the raw K=5 lead over uniform was +22.6 pp [18.09, 27.14] with 8 elites and +18.8 [14.17, 23.60] with 32. The 8-elite zero-penalty planner also benefited from depth (+14.4 pp at 225). The arrival term cannot be the whole mechanism.

![TwoRoom historical CEM deadline curves and an example of a productive timeout](utility.png)

The figure uses the historical 32-elite controller. Lane 115 is the first ordered example where K=1 timed out after positive grid progress and ended across the wall on the goal side, while K=5 arrived on its original side without crossing. It was selected for illustration, independently of subsequent task outcomes.

## Identical starts and shared continuation

All 2,000 branch trajectories reproduced their respective reference commands, first durations and physical paths exactly. After the first command every branch uses direct-goal CEM. This controls the continuation rule, while longer first commands leave less time to finish. The comparisons below condition on realized arrival, a post-decision outcome. They are descriptive. First commands censored by early task completion are excluded from this breakdown.

| First decision | Outcome | n | Grid progress per step | Landing L2 | Crossed wall | Solved by 225 |
|---|---|---:|---:|---:|---:|---:|
| Raw K=1 | Timeout | 285 | 0.413 | 15.82 | 44 | 88 |
| Raw K=1 | Arrival | 177 | 1.640 | 11.93 | 10 | 110 |
| Raw K=5 | Timeout | 153 | 0.498 | 15.06 | 30 | 49 |
| Raw K=5 | Arrival | 318 | 1.432 | 9.94 | 17 | 143 |
| Zero K=1 | Timeout | 352 | 0.328 | 15.33 | 47 | 95 |
| Zero K=1 | Arrival | 109 | 1.610 | 12.20 | 10 | 71 |
| Zero K=5 | Timeout | 169 | 0.406 | 14.77 | 32 | 49 |
| Zero K=5 | Arrival | 302 | 1.331 | 10.08 | 15 | 134 |

Of 285 raw K=1 timeouts, 193 reduced grid distance and 25 finished across the wall on the goal side. A crossing can reverse before the hop ends. Across all 500 pairs, dropping the K=1 penalty reduced grid progress by 5.76 units [3.03, 8.62] and shared-continuation success by 6.2 pp [3.54, 8.97] at 225. It increased first timeout incidence by 13.4 pp [10.13, 16.78]. Under the same continuation, raw K=5 reduced first timeouts by 26.4 pp but changed success by −3.0 [−7.13, 1.04] relative to K=1. A strong first-hop arrival rate alone does not predict the closed-loop ranking.

## PushT forced branches

| Outcome | n | Hilbert gain/step | Position gain/step | Flow M1 success | Hierarchical success (subset) |
|---|---:|---:|---:|---:|---:|
| Arrival | 13,857 | 0.0696 | 1.986 | 64.05% | 67.12% (3,589) |
| Timeout | 3,448 | 0.0265 | 0.058 | 45.85% | 53.84% (821) |

64.8% of timeouts reduced Hilbert distance and 52.8% improved physical position error. Restricting to M8 and non-direct proposals yielded −0.174 position gain per step on timeouts and +2.093 on arrivals. Direct commands and controller mix matter.

| Model | Landing L2 on arrival / timeout | Hilbert optimism on arrival / timeout |
|---|---:|---:|
| Stale | 3.91 / 11.48 | 0.002 / 0.568 |
| M1 adapted | 3.89 / 11.47 | 0.030 / 0.745 |
| M8 matched | 3.86 / 11.72 | 0.054 / 0.736 |
| Flow | 3.55 / 11.55 | 0.051 / 0.653 |
| Ensemble | 3.53 / 10.98 | 0.069 / 0.739 |

For 126 non-direct M8 commands from 74 anchors with both outcomes across draws, timeouts averaged 3.49 more matched-model error and 8.2 pp less Flow continuation success within the same command. Predicted risk is constant within each command. Across resolved non-direct M8 draws the matched model's predicted risk had Spearman correlation 0.634 with endpoint error, falling to −0.016 among timeouts alone. Realized error combines stochasticity, bias and estimation uncertainty. These measurements cannot isolate epistemic uncertainty.

## PushT interventions and sensitivity

On 1,000 cross-episode pairs, K=5 with no penalty reached 29.1% versus 29.9% raw on L40S, a paired −0.8 pp [−4.71, 3.00]. Completed non-snap timeouts increased from 6.31% to 8.86%, and mean duration from 8.79 to 9.72 primitive steps. Relative to uniform the zero-penalty advantage was +2.9 [−1.50, 7.24]. The A100 sensitivity run reached 29.5%. The archived 30.4% calibrated result used A100. [Cross-episode audit](cross_summary.json)

The nominal matched-hardware check varies proposal draws at K=5 and holds training, ordered starts and controller noise fixed. The archived raw K=5 reference ran on A100 under an earlier runner, while the calibrated reference ran on L40S. Raw K=1 also ran on A100. The following primary comparisons all use L40S. The [subsequent hardware audit](../preflight/README.md#separating-the-hardware-and-runner-changes) recovered the entire 2.4 pp shift for the raw K=5 single by running the archived runner on L40S. Switching runners there yielded zero further changes across 1,000 starts.

| Proposal seed | Raw K=5 | Calibrated K=5 | Paired gain in pp [95% CI] |
|---|---:|---:|---:|
| 0 | 74.2% | 75.8% | +1.6 [−0.42, 3.52] |
| 1 | 74.8% | 75.4% | +0.6 [−1.29, 2.55] |
| 2 | 73.9% | 73.9% | 0.0 [−2.12, 2.16] |

Averaging within starts gives **+0.73 pp [−0.43, 1.91]**. The headline +4.0 pp calibration payoff is not robust. For seed zero K=1 changed from 68.4% to 67.0%, yielding a calibration-by-depth interaction of +3.0 pp [0.35, 5.63]. This is a difference in effects, compatible with little absolute calibration benefit at K=5. Only proposal seed zero has a complete interaction contrast. [Seed audit](seed_summary.json)

## Decision

Retain raw risk weighting as the reference. Accurate expected duration and an accurate expected terminal value would make an extra penalty unnecessary for an additive time-and-terminal-value objective. The present planner substitutes a value at a predicted mean landing, selects a minimum among many noisy chains, and optimizes a surrogate for finite-budget success. None of these operations guarantees an unbiased expected task return.

A useful next test would hold duration and the endpoint model fixed and substitute a cross-fitted predictor of **signed terminal cost error** for the arrival term. Compare against zero, raw risk, calibrated risk, and ensemble disagreement on common candidates. Measure selected optimism, door crossings, and paired success by deadline. Disagreement may be small where all members share the same dynamics bias. Test whether it adds information beyond command distance, duration and arrival probability before making an epistemic claim.

The elite-ratio extension and seed checks are exploratory. All runs reuse trained weights. Training-seed replication, sparse-data retraining and a controller-matched 8-elite model remain open.
