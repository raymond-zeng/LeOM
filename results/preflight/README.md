# Option-model preflight

[Replay methods and job records](REPLAY.md) · [Slurm allocation](slurm.txt) · [PushT measurements](pusht_audit.json) · [TwoRoom measurements](room_audit.json) · [Ensemble comparisons](ensemble_audit.json)

## What explains optimistic timeout predictions?

The answer depends on whether the controller reacts to imagined states. For each resolved command we measured terminal Hilbert cost at the real endpoint R, imagined endpoint I and option-model mean landing P. The table reports signed means. Positive differences indicate optimism. Intervals resample episodes.

| Timed-out commands | Count | Total R − P | Reality − closed-loop imagination | Imagination − option model |
|---|---:|---:|---:|---:|
| PushT, pooled with M8 model | 3,448 | 0.736 | 0.366 [0.197, 0.548] | 0.370 [0.129, 0.603] |
| PushT, M8 execution only | 1,024 | 0.636 | 0.376 [0.181, 0.589] | 0.260 [0.004, 0.509] |
| TwoRoom, raw K=1, 32/32 CEM | 285 | 2.700 | 0.564 [0.388, 0.746] | 2.137 [1.904, 2.378] |

The original 11.72 PushT endpoint error used one M8-trained head on three executing controllers. Matching each controller to its own head yields 11.41 L2 and signed cost error 0.674, split into 0.366 and 0.308. The pooled component difference was −0.003 [−0.334, 0.335]. In TwoRoom the imagined-to-option discrepancy exceeded the other component by 1.57 [1.21, 1.93] cost units. This is a comparison of mean signed errors under a selected policy. It does not establish a fraction of irreducible latent error.

**Feedback changes the diagnosis.** On pooled PushT timeouts the mean real-minus-imagined gap was 0.101 with recorded actions, 0.433 with imagined feedback at the real duration, and 0.366 with imagined stopping. On TwoRoom it was 0.385, 0.572 and 0.564. The recorded-action path uses future observations indirectly through the actions. It would substantially understate the PushT discrepancy relevant to online planning in imagination.

The latent distances provide a second check. On pooled PushT the mean L2 distances were 8.51 between real and imagined landings and 10.38 between imagined and predicted landings. The same quantities were 13.20 and 14.32 on TwoRoom. Neither pair adds to the total, because errors can point in different directions.

## Does information available in imagination transfer?

Four independent imagined rollouts supplied a direct terminal-cost estimate, without observed actions, timeout labels or observed durations as inputs. The positive-only estimate takes the larger of this cost and the option-model cost. The results below are conditional on real timeouts. Negative changes in mean absolute error are improvements.

| Commands | Original MAE | Fresh imagination MAE | Signed change [95% CI] | Positive-only change |
|---|---:|---:|---:|---:|
| PushT pooled | 1.592 | 1.147 | −0.445 [−0.575, −0.318] | −0.392 |
| PushT M8 | 1.529 | 1.207 | −0.321 [−0.479, −0.167] | −0.288 |
| TwoRoom | 2.717 | 1.237 | −1.481 [−1.675, −1.283] | −1.491 |

Across **all resolved** outcomes, changes were −0.175 pooled, −0.138 M8 and −1.132 TwoRoom. Thus there is signal even without knowing which commands will time out. These simulations condition on the full predictor window. Distillability into an offline head receiving only the current latent, command and goal remains untested.

### Decision check on eight candidates

| Terminal score | Changed selections / 156 | Mean Hilbert regret | Task success | Change vs. original |
|---|---:|---:|---:|---:|
| Matched M8 | 0 | 0.758 | 57.69% | — |
| Signed replacement | 90 | 0.609 | 57.53% | −0.16 pp [−2.08, 1.92] |
| Positive-only correction | 53 | 0.678 | 58.65% | +0.96 pp [−0.32, 2.56] |

The signed correction improved surrogate ranking most. Neither correction established a task improvement. This restricted sample tests the first decision with Flow M1 continuation. Wide-search behavior remains unresolved. A nonnegative correction prevents an explicit negative bonus, but a planner can still exploit underestimated penalties.

## Stage 1 hardware and runner audit

The original array used A40, L40S and A100 devices. The two focal arms shared the same code hashes. Task 16 (ensemble) ran on an L40S and task 17 (matched single) on an A100. All current comparisons use L40S, 1,000 paired starts, 176 episode clusters and identical controller randomness. The ensemble used identity logit calibration and zero uncertainty shrinkage.

| Proposal seed | Single | Ensemble | Paired gain [95% CI] |
|---|---:|---:|---:|
| 0 | 74.2% | 75.9% | +1.7 pp [−0.51, 3.95] |
| 1 | 74.8% | 75.7% | +0.9 pp [−2.04, 3.86] |
| 2 | 73.9% | 76.8% | +2.9 pp [0.52, 5.41] |
| Mean | 74.30% | 76.13% | +1.83 pp [0.40, 3.26] |

The original 4.1 pp gap overstates the matched comparison. The ensemble reproduced all 1,000 archived seed-zero task outcomes. The three proposal seeds reuse one trained checkpoint family, so these intervals describe evaluation uncertainty conditional on training.

### Separating the hardware and runner changes

| Matched single, proposal seed 0 | Success | Outcomes changed from previous row |
|---|---:|---:|
| Archived runner on A100 | 71.8% | — |
| Archived runner on L40S | 74.2% | 128/1,000 |
| Current runner on L40S | 74.2% | 0/1,000 |

With the original runner held fixed, changing the execution environment accounted for +2.4 pp [0.11, 4.70]. We observed no further change on switching runners on L40S. Both the current single-model reference with extra diagnostics enabled and an independent run with the Stage 1 flags yielded identical episode outcomes. This localizes the historical shift to the hardware-associated execution environment. It does not isolate a particular floating-point kernel or establish that L40S is intrinsically better. Across the three proposal seeds, the ensemble led the calibrated single by +1.10 pp [−0.63, 2.76].

## Research decision

Carry the raw single and ensemble into the sparse-data comparison. Use a single GPU model and pair proposal streams within each training seed. The strongest evidence for a transferable imagined correction is in TwoRoom. Test an offline, nonnegative cost correction there against raw arrival scoring and a scalar landing-error head. Include a history-conditioned control to measure information lost by conditioning only on the current state and command. A nonnegative goal-conditioned correction can be evaluated on predicted prefix endpoints as long as it targets that prefix's terminal cost. Summing terminal residuals across hops would change the objective.

Require better decisions under wide search before advancing a learned correction. The cost identity alone cannot decide offline learnability, and the PushT selector test shows why reducing surrogate error is insufficient.
