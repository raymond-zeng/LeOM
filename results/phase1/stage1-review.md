# Stage 1 design and preflight

The completed 18-arm results and revised contact sensitivity checks are in the [Stage 1 report](stage1/README.md).

## Evidence before submission

The paired M8 audit uses the same 200 anchors and flat continuation draws throughout. Rate differences below are percentage points over fitted M8 geometry, with each model's own probability and duration terms. Intervals resample 50 anchors in each of the four cells, 20,000 times. The columns on the right exclude the direct slot in both arms.

| Model | Active | Free | Active minus free [95% CI] | Active FM only | Free FM only |
|---|---:|---:|---:|---:|---:|
| Stale | +2.75 | −0.75 | +3.50 [−0.25, 7.50] | +2.25 | −2.25 |
| M1 adapted | +3.00 | +0.25 | +2.75 [−1.00, 6.75] | +2.75 | −0.75 |
| M8 matched | +2.50 | −1.50 | +4.00 [0.00, 8.25] | +2.00 | −1.75 |
| Flow | +1.75 | −1.00 | +2.75 [−0.50, 6.25] | +1.25 | −1.25 |
| Ensemble | +1.50 | −2.00 | +3.50 [−0.50, 7.75] | +1.00 | −2.75 |

All models share the same baseline, anchors and draws. Their agreement is exploratory. It cannot establish unbiased geometric predictions, a variance advantage or independent replication. The [full results](contact.json) also hold the M8-matched running cost constant. Keys start with the first allowed slot, followed by 0 for own running costs or 1 for common running costs.

On the same 156 complete anchors, M1 adapted gains 2.36 pp over random FM and observed Hilbert gains 2.04 pp. The paired difference is +0.32 pp [−2.24, +2.88]. The observed comparator minimizes mean terminal Hilbert alone. Learned selectors include duration, failure probability and a minimum-distance penalty. Neither this comparison nor split-half selection identifies a surrogate ceiling or a threshold in landing error.

The largest initial goal distance was 21.79. Of 800 direct M8 hops, 400 consumed all 40 steps and 382 ended without arrival or a hit. This motivates measuring timeouts even within the observed range. A timeout clamp would require a separate control to attribute a difference causally.

## Frozen comparison

Run `python -m scripts.stage1 --list` from the repository root to print the array. The [Slurm script](../../scripts/pace_stage1.sh) uses four concurrent jobs. No training is required. Each arm uses the original ordered 1,000 starts across 176 validation episodes, offset 150, budget 300, seed 0, M8 radius 12, arrival radius 10.21 and maximum eight blocks. When the dataset supplies no reset seed the runner uses zero. It checks the manifest digest, ordered starts and available cohort hashes. The reference checkpoint is replication/option_flow_pi_T8_s0.pt. The sole ensemble arm uses phase1/models/ens.pt for all option outputs. It changes training controller and calibration as well as architecture. The added matched single-model arm controls for the training controller. Its comparison with the ensemble still includes calibration and training differences.

| Array indices | Width | Depth | Terminal / propagation |
|---|---:|---:|---|
| 0–1 | 1 | 1 | Single proposal, uniform horizon 1–8 or fixed 2 |
| 2–4 | 8 | 1 | Command, geometry, reference OM |
| 5–7 | 64 | 1 | Same |
| 8–10 | 768 | 1 | Same |
| 11–15 | 768 | 5 | Cmd/Cmd, Geo/Geo, Cmd/OM, OM/Cmd, OM/OM |
| 16 | 768 | 5 | Ensemble/Ensemble |
| 17 | 768 | 5 | M8-matched single OM/OM |

Every replan inside the arrival radius forces the true goal. Outside it, proposer-only draws once with no OM or retries. Search reserves slot zero for the goal at every depth. Other slots draw independent uniform horizons with up to three retries below five units. Widths use nested noise indexed by start, decision number, depth, retry and slot. The archived eight-slot pool instead used stratified horizons without retries. Controller draws use a separate stream indexed by block and fixed lane. Numerical differences between batch shapes remain possible. The historical 65% and 74% are reference points. The new stream and reset rules mean exact reproduction is not guaranteed.

At each depth, the proposer and option model both read the current propagated state. Cost accumulates duration minus five times log arrival probability and the short-command penalty. Each prefix adds four times terminal Hilbert distance. The minimum prefix determines the chosen first command. Only the transition factor sets the next state. Geometry uses the unchanged retraction formula. [Coefficients](geometry-folds.json) are the M8 estimates for each held-out episode fold, averaging folds only for episodes absent from the anchor sample. Outside coefficients range from 0.478 to 0.490 and inside coefficients from 0.593 to 0.616.

## Outputs and interpretation

Each arm saves episodes.json, hops.npz and trace.npz under phase1/stage1. Contact at decision time means current nonpositive separation or an agent–block post-solve event in the preceding block. The trace records every live block, snap events, selected slot, prefix depth, latent command distances, current Hilbert cost, first-hop predicted progress and timeout. Per-episode summaries separate contact and free phases. Retreat means increasing command-to-goal distance over successive commands. Forced snaps are separate from the direct slot. Episode summaries measure progress up to the next replan. The hop file also includes the final outcome if it reaches the arrival radius or timeout at a full block. Partial or unfinished hops are censored. Predicted progress is undefined for proposer-only and forced snaps. Contact occupancy can change with the policy, so conditional contrasts are descriptive.

Prioritize paired episode-clustered comparisons of search against both proposer arms, the width interaction in OM minus command, and the two crossed depth-five contrasts against Cmd/Cmd and OM/OM. Compare predicted and realized first-hop progress on identical observed hops. Treat the joint geometry arm as a test of the two substitutions together. Defer depth two. A claim about decomposition relative to historical flat M8 should be checked in a paired flat rerun with the new controller stream if the inferred difference is small.
