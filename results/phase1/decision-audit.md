# PushT decision audit before the depth experiment

## Paired CPU audit

PACE job 7802360 verified all 200 source anchors and the three additional model exports. [Paired measurements](paired.npz) and [audit output](range.json) reproduce 56 previously reported success rates. No new physics or GPU runs were needed. Unless specified, execution uses M8 radius 12 with the direct slot available. A selector chooses a single forced hop. The specified continuation takes over afterward. Percentages give equal weight to each anchor. Intervals are exploratory 95% percentile bootstrap intervals by episode, conditional on the cohort, geometry fit and trained weights.

### Dynamic range and continuation

| Selector | Flat, 200 | Flat, complete 156 | Flat, same 50 | Hierarchical, same 50 | Direct slot | Mean FM k |
|---|---:|---:|---:|---:|---:|---:|
| Random FM | 64.96 | 56.78 | 63.21 | 67.50 | 0% | — |
| Direct | 64.75 | 56.09 | 62.00 | 65.50 | 100% | — |
| Commanded | 64.50 | 56.25 | 62.50 | 65.00 | 91.5% | 4.06 |
| Command + failure | 65.13 | 57.37 | 64.50 | 67.00 | 51.5% | 5.45 |
| Fitted geometry | 65.25 | 57.37 | 63.00 | 66.50 | 20.5% | 5.35 |
| Stale | 66.25 | 58.01 | 59.50 | 70.00 | 9% | 4.86 |
| M1 adapted | 66.88 | 59.13 | 63.50 | 69.00 | 10% | 4.68 |
| M8 matched | 65.75 | 57.69 | 62.50 | 66.50 | 7% | 4.83 |
| Flow expected cost | 65.63 | 58.01 | 63.00 | 68.50 | 12% | 5.08 |
| Ensemble expected cost | 65.00 | 56.73 | 61.50 | 66.50 | 12% | 4.87 |
| Observed Hilbert minimum | — | 58.81 | — | — | 32.7%* | 5.35* |
| Split-half top of eight | 67.00 | 58.79 | 65.33 | 70.43 | — | — |

*Observed Hilbert requires full blocks for all four draws of every candidate. Early termination removes 44 anchors from this comparison. Its advantage over random FM on the same 156 anchors is +2.04 pp [−0.09, 4.19]. On 42 complete anchors in the hierarchical subset, the observed selector achieved 57.74% flat and 61.31% hierarchical.*

Split-half gains +2.03 pp [0.80, 3.40] over random FM. M1 adapted gains +1.91 [0.16, 3.71] and trails split-half by 0.12 [−2.51, 2.10 for adapted minus split-half]. The optimistic in-sample maximum is 76.0%. The gap between these estimates illustrates how choosing on four noisy draws can exaggerate achievable performance. The data support limited recoverable signal for this pool, without establishing a hard ceiling.

On the identical 50 anchors the matched-minus-geometry contrast changes from −0.50 pp to 0.00 pp, an interaction of +0.50 [−4.00, 5.00]. The stale rank changed strongly, but the fixed hierarchical continuation itself uses the stale model. On the 42 complete anchors the five models' mean post-hop Hilbert costs range from 6.36 to 6.56. On all 50, the ensemble had the lowest mean joint position error among them (109.51 px versus 111.83 for M1 adapted) while Flow had the lowest angular error (0.65 radians versus 0.68 for the ensemble). None of these proxies alone determines eventual success.

### Contact and proximity

| Cell | Matched | Geometry | Difference in pp [95% CI] |
|---|---:|---:|---:|
| Active far | 72.5% | 69.0% | +3.5 [−0.5, 8.0] |
| Active near | 59.5% | 58.0% | +1.5 [−3.0, 6.5] |
| Free far | 63.5% | 65.0% | −1.5 [−6.0, 3.0] |
| Free near | 67.5% | 69.0% | −1.5 [−4.5, 0.5] |

Active minus free effect is +4.00 pp [0.00, 8.25] with 20,000 bootstrap draws stratified within the four cells. Removing the direct slot yields +3.75 [approximately 0, 7.75]. This is exploratory, sensitive to controller choice (M1 execution with its corresponding model gives +1.75 [−2.75, 6.25]) and requires independent replication. Under active contact M8 matched minus M1 adapted was −0.50 pp [−2.50, 1.50]. Where both selectors' chosen commands activated M8, the difference was −0.16 pp [−1.42, 1.00] over 159 anchors and 524 paired draws. The matched model reduced mean L2 error by 0.093 [0.010, 0.175] on activated FM draws. Firing depends on the chosen action and trajectory, so this is descriptive.

### Reducers and routing

Flow success for expected cost, cost of mean endpoint and worst-half cost was 65.63%, 65.75%, 66.38%. Ensemble success was 65.00%, 65.38%, 65.25%. Cost of mean changed 10% of Flow and 5% of ensemble selections relative to expected cost. Worst-half scoring changed 22% and 19.5%. The ensemble chose slightly longer FM horizons and executed 16.16 primitive steps versus 15.40 for M1 adapted. The evidence does not support systematically shorter choices or a large loss due to averaging. Ensemble dispersion mixes model disagreement with any within-model modes, so its tail is not a calibrated environmental risk estimate.

| Paired draws | M8 rescues | M8 losses | Perfect selective gain over M1 | Always-switch gain |
|---|---:|---:|---:|---:|
| All 6,400 | 197 | 182 | 3.08 pp | +0.23 pp |
| FM 5,600 | 186 | 178 | 3.32 pp | +0.14 pp |
| Direct 800 | 11 | 4 | 1.38 pp | +0.88 pp |
| Active FM 2,800 | 103 | 83 | 3.68 pp | +0.71 pp |

All FM differences occurred among 4,181 fired draws. Perfect selective gain assumes knowledge of both realized outcomes with unlimited switching. The one-escalation-per-anchor uncertainty experiment has a different budget. The aggregate null reflects substantial cancellation. Test whether a router predicts the difference in success between controllers.

### Decision

Prioritize the decomposition controls and breadth sweep. The one-hop data favor a narrow selection range and a possible contact-specific benefit. A single random waypoint followed by flat M1 does not evaluate repeated decomposition. The most diagnostic new measurement is the direct-slot win rate across widths alongside realized progress and success. Even at width eight the choice rate varies from 7% to 91.5%, while success varies little. Prespecify contact as a moderator and retain a direct-excluded control before attributing any width interaction to exploitation of landing error.

## What the saved aggregate scores establish

M8 execution with local radius 12, direct slot available, four draws per candidate. The first two columns refer to different populations. Subtracting them would confound continuation with anchor selection. The final two columns show the mean observed Hilbert cost of the selected slot minus the minimum mean observed cost in the pool. Each excludes anchors with any incomplete candidate across draws in that pool.

| Selector | M1 continuation, 200 | Hierarchical continuation, 50 | Regret with direct, 156 | Regret FM only, 160 |
|---|---:|---:|---:|---:|
| Command + failure | 65.125% | 67.0% | .700 | .489 |
| Fitted geometry | 65.250% | 66.5% | .697 | .470 |
| Stale | 66.250% | 70.0% | .826 | .498 |
| M1 adapted | 66.875% | 69.0% | .799 | .480 |
| M8 matched | 65.750% | 66.5% | .758 | .447 |
| Flow expected cost | 65.625% | 68.5% | .772 | .463 |
| Flow cost of mean | 65.750% | 68.5% | .786 | .463 |
| Flow worst half | 66.375% | 70.0% | .813 | .495 |
| Ensemble expected cost | 65.000% | 66.5% | .756 | .426 |

M8 matched minus geometry is +0.50 pp [−1.50, +2.63] on 200 and 0.00 pp [−4.50, +4.50] on the hierarchical subset. M8 matched minus M1 adapted is −1.125 pp [−2.625, +0.25] and −2.5 pp [−7.5, +2.5] respectively. Neither establishes equivalence. The observed Hilbert regret ordering changes with the direct slot. Compare on the same complete cases before attributing that to the slot itself.

### Contact stratification

From the anchor index and ungated stale vs M1-adapted scores in branch-audit.json. Each group has 50 anchors and 1,050 FM pairs. These statistics measure decisions changing, without identifying which choice is better.

| Cell | Different best slot | Reversed FM pairs |
|---|---:|---:|
| Active far | 22/50 | 230/1,050 |
| Active near | 31/50 | 249/1,050 |
| Free far | 28/50 | 225/1,050 |
| Free near | 31/50 | 278/1,050 |

### CPU reconstruction

Run `python -m scripts.phase1_extract` from the PACE staging directory on CPU, then copy phase1/paired.npz to results/phase1/ and run `python -m scripts.phase1_range` locally. The audit checks previously reported selector rates before publishing range.json. The fixed pool has no retries, no forced goal snapping and one 5-unit minimum-distance penalty. The historical commanded row is reconstructed on shared candidates using M8-matched duration, dropping the failure term. Slot zero remains available in the direct-included arm.

Split-half selects on two draws and tests on the other two, averaging all six ordered splits and all ties uniformly. This estimates the value of a noisy empirical selector. It is not a ceiling on true success. The in-sample max is optimistic. Observed Hilbert uses the same draws to rank and evaluate complete candidates. Its gap to random measures agreement with an endpoint proxy, not a causal effect of reducing L2. Interpret physical errors jointly with terminal success, particularly for partial blocks.

M8 rescue rate is the hindsight gain over M1 if a router could identify all successful switches and avoid all harmful ones. Rescue minus loss is the always-switch contrast. Subgroups defined by firing are post-treatment diagnostics. For comparing selectors, restrict to draws where both selected commands fired and report how many remain. The active-contact label is pre-action. Unweighted intervals resample anchors and condition on the selected cohort and fitted geometry.

## Closed-loop design

The requested grid contains 21 distinct rows. A 16-row first stage keeps two proposer baselines (uniform k and fixed k=2), nine depth-one runs (three scores by three widths) and five depth-five runs (command/command, geometry/geometry, command/OM, OM/command, OM/OM). Complete all five depth-two rows as a second stage to measure the shape of the depth effect. Geometry/geometry alone measures its joint effect. Add crossed geometry rows if either component needs attribution.

Use the M1-adapted option model for the 74% reference, fixed M8 execution, explicit direct slot in every searched arm, identical goal snapping on replans, no probability shortcut, and the same duration and failure model. Proposer-only needs the same goal-snap gate without querying an option model. In leom/planner.py, plan_learned currently excludes the direct candidate for commanded scores, plan disables goal snapping for those scores, and ProposerAgent uses fixed k. leom/evaluate.py does not pass goal_snap to ProposerAgent.

Separate the terminal state from the transition used both to propose the next subgoal and to score the path. The current plan_learned and _step_score couple these choices. Use independently keyed controller and proposal noise by episode, start, decision, depth, slot and retry. Nest the candidate pools across widths. Match the first-hop bank across terminal variants at identical states. Later states and conditional commands can diverge by construction. Record prefix depth selected, direct wins, snap frequency, retry counts, branch duration, and command-to-realized Hilbert progress. The saved eight-slot pilot samples horizons without replacement and has no short-hop retries. A standard eight-slot planner run changes both of these features unless explicitly aligned.

Fit geometry on disjoint episodes or cross-fit by source episode so evaluation starts sharing episodes with the 200-anchor cohort cannot use their own endpoints. Predeclare paired contrasts for OM versus command and geometry at each width, changes of those contrasts with width, and the terminal by transition interaction at depth five. Stronger evidence for search exploitation requires worsening realized progress alongside improving predicted cost as width increases. A nonsignificant difference alone cannot establish that a simpler planner captures the gain.
