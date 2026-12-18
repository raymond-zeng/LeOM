# PushT Stage 1 • 18-arm closed-loop factorial

> **Matched-GPU correction.** The [Stage 1 replay](../../preflight/README.md#stage-1-hardware-and-runner-audit) revises the historical +4.1 pp ensemble gap to +1.7 pp at proposal seed zero and +1.83 pp [0.40, 3.26] across three proposal seeds. The matched single used an A100 in the original array and the ensemble used an L40S. The original results below are preserved for provenance.

**The uniform proposer reached 73.8% without option search. The M1-adapted five-hop planner reached 73.5%.** The M8 ensemble reached 75.9%, the highest observed rate. Its advantage over the matched single model was +4.1 percentage points [1.57, 6.71]. Its advantage over the uniform proposer was +2.1 [−0.64, 4.88]. This is evidence for a stronger ensemble under wide recursive search, with substantial uncertainty over whether search earns its cost on this task.

![Search width, direct selection and paired differences](stage1.png)

[Figure PDF](stage1.pdf) · [18-arm table](rates.csv) · [Paired contrasts](contrasts.csv) · [Hop diagnostics](hop-diagnostics.csv) · [Contact contrasts](contact-contrasts.csv) · [Initial decision](initial.csv) · [Initial contrasts](initial-contrasts.csv)

## All arms

Each row uses the same 1,000 ordered validation starts from 176 source episodes at offset 150 and a 300-step budget. Flow M8 uses radius 12. Cmd, Geo and OM mean commanded location, fitted retraction and learned landing. The first member of each pair scores the terminal prefix, the second propagates state for the next proposal and option query. OM uses the M1-adapted checkpoint except in the last two rows. Proposers skip option evaluation entirely. Direct percentage excludes forced goal snaps. Timeout counts use completed direct selections. Prefix is the average selected prefix among searches.

| Arm | Method | Depth | Width | Task success | Direct | Direct timeouts | Prefix |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Uniform horizon 1–8 | 1 | 1 | 73.8% | — | — | — |
| 2 | Fixed horizon 2 | 1 | 1 | 67.9% | — | — | — |
| 3 | Cmd | 1 | 8 | 70.9% | 24.41% | 784/1,484 | 1 |
| 4 | Geo | 1 | 8 | 70.9% | 17.09% | 692/1,093 | 1 |
| 5 | OM | 1 | 8 | 72.6% | 6.18% | 217/470 | 1 |
| 6 | Cmd | 1 | 64 | 69.2% | 17.14% | 514/1,121 | 1 |
| 7 | Geo | 1 | 64 | 70.0% | 7.66% | 392/523 | 1 |
| 8 | OM | 1 | 64 | 71.4% | 1.65% | 70/140 | 1 |
| 9 | Cmd | 1 | 768 | 67.0% | 12.85% | 367/890 | 1 |
| 10 | Geo | 1 | 768 | 69.3% | 4.79% | 248/305 | 1 |
| 11 | OM | 1 | 768 | 70.4% | 0.64% | 35/60 | 1 |
| 12 | Cmd/Cmd | 5 | 768 | 68.7% | 3.44% | 49/503 | 3.18 |
| 13 | Geo/Geo | 5 | 768 | 72.3% | 0.65% | 28/66 | 3.93 |
| 14 | Cmd/OM | 5 | 768 | 70.8% | 8.31% | 193/730 | 2.83 |
| 15 | OM/Cmd | 5 | 768 | 69.7% | 0.17% | 5/25 | 3.76 |
| 16 | OM/OM | 5 | 768 | 73.5% | 0.15% | 5/17 | 2.95 |
| 17 | M8 ensemble | 5 | 768 | **75.9%** | 0.16% | 8/18 | 3.10 |
| 18 | M8 matched | 5 | 768 | 71.8% | 0.16% | 9/18 | 3.13 |

## What the contrasts establish

- **Decomposition.** Uniform beats fixed k=2 by 5.9 pp [3.40, 8.54]. The fixed proposer reaches 99.46% of observed commands yet takes 35.96 hops per start versus 17.12 for uniform. The historical flat M8 comparison gives +8.8 pp [5.51, 12.30] for uniform. The initial states are paired but the historical reset and noise conventions differ. The direct comparison within this array is OM/OM minus uniform at −0.3 pp [−3.48, 2.92]. This interval includes meaningful effects in both directions. Uniform used zero OM queries and 293,176 predictor rows versus 42,408,960 OM queries and 330,424 predictor rows for OM/OM. Predictor counts include inactive lanes and are not wall-time measurements.
- **Width.** At depth one widening 8 to 768 changes success by −3.9 pp [−6.46, −1.24] for Cmd, −1.6 [−4.41, 1.22] for Geo and −2.2 [−5.59, 1.27] for OM. The change in OM's advantage over Cmd is +1.7 [−1.84, 5.35]. Direct rates fall for all three. The widening effect cannot be explained solely by selecting the direct goal more frequently. All Cmd arms retain the failure penalty.
- **Depth.** At width 768, depth five improves OM by +3.1 pp [0.19, 6.14] and Geo by +3.0 [0.21, 5.82]. Their depth interaction is +0.1 [−4.18, 4.32]. At depth five OM/OM beats Cmd/Cmd by +4.8 [1.79, 7.95] and Geo/Geo by +1.2 [−1.48, 4.02]. Replacing command propagation with OM while scoring OM gains +3.8 [1.06, 6.56]. Replacing command scoring with OM while propagating OM gains +2.7 [0.00, 5.54]. The terminal-by-transition interaction is +1.7 [−1.96, 5.46]. No unique learned recursion mechanism is established.
- **Ensemble.** The M8-matched single model trails M1 adapted by 1.7 pp [−4.32, 0.91]. Ensemble beats matched on 115 starts and loses on 74. It beats M1 adapted by +2.4 pp [−0.30, 5.10]. The matched comparison controls the training controller. Probability calibration, data subsampling and averaging across members still vary. The earlier one-hop ranking reversal and this result differ in both search depth and repeated execution. A depth interaction for ensembling needs an ensemble depth-one run in this protocol.

## Contact and travel budget

The table uses completed, searched hops, grouped by contact at issue. Forced snaps are excluded. Error is realized minus predicted first-hop Hilbert progress, in latent value units. More negative means more optimistic. Direct timeouts include counts because a percentage from a handful of direct hops is unstable.

| Method | Phase | Arrival | Direct timeouts | Prefix | Predicted | Realized | Error |
|---|---|---:|---:|---:|---:|---:|---:|
| Geo/Geo | Contact | 90.94% | 18/41 | 3.88 | 1.89 | 1.17 | −0.72 |
| Geo/Geo | Free | 92.87% | 10/25 | 3.98 | 1.74 | 1.10 | −0.64 |
| OM/OM | Contact | 93.02% | 4/10 | 3.09 | 1.42 | 1.14 | −0.28 |
| OM/OM | Free | 95.22% | 1/7 | 2.80 | 1.15 | 0.95 | −0.21 |
| Ensemble | Contact | 93.69% | 6/11 | 3.26 | 1.31 | 1.09 | −0.21 |
| Ensemble | Free | 95.49% | 2/7 | 2.90 | 1.15 | 1.00 | −0.15 |
| M8 matched | Contact | 93.44% | 3/7 | 3.25 | 1.37 | 1.11 | −0.26 |
| M8 matched | Free | 94.43% | 6/11 | 3.00 | 1.21 | 0.99 | −0.22 |

OM/OM improves arrival over Geo/Geo by +2.08 pp in active contact and +2.36 pp in free motion. Their difference is −0.27 pp [−1.99, 1.35]. Progress error improves by 0.45 and 0.43 respectively. Later state visitation and command choice are policy dependent. At the first common decision, excluding four snaps, OM/OM minus Geo/Geo task success is +0.80 pp on 251 active starts and +1.21 on 745 free starts. The difference is −0.41 pp [−7.70, 7.03]. This does not establish the one-hop contact sign flip in closed-loop task success.

One exploratory contact difference survives in realized Hilbert progress per completed search. OM/OM minus Geo/Geo is −0.020 [−0.087, 0.050] in contact and −0.153 [−0.232, −0.069] in free motion. The contact-minus-free difference is +0.133 [0.048, 0.220]. The planners also spend different amounts of time per hop. In free motion OM/OM averages 2.36 blocks and Geo/Geo averages 2.63. These data cannot isolate a difference in dynamical modeling from differences in duration and state visitation.

Direct timeouts are common conditional on choosing a distant goal. Geo/Geo selects the direct goal only 66 times in 10,082 searches and chooses longer prefixes than OM/OM. This weakens the proposed shorter-prefix explanation. Forced goal snaps account for most direct commands in both policies. As a calibration diagnostic, OM/OM predicts 0.15% failure on completed searched hops and observes 5.92% timeout. This comparison is conditional on search and observability.

## Initial decisions and interpretation

Among the same 996 starts outside the snap radius, OM at depth one gains 0.746 [0.655, 0.839] in realized first-hop progress when width increases from 8 to 768. Average duration grows from 5.03 to 6.20 blocks. The ratio of total progress to total blocks changes only from 0.573 to 0.585. Command arrival drops 9.64 pp [−12.25, −7.13]. Over all completed searches the OM prediction gap worsens from −0.24 to −0.48. Improvement in immediate progress can coexist with worse task outcomes. These traces do not identify whether objective choice, duration, later state visitation or model exploitation is causal.

## Geometry sensitivity check

The original geometric baseline already separated inside from outside the arrival ball. [CPU results](../regime.json) reproduce the original fit and compare new five-fold fits on arrived, non-direct M8 branches. The requested two-coefficient fit averaged 0.553 in free motion and 0.486 in active contact. The four-coefficient fit gave 0.508 outside and 0.661 inside in free motion, 0.465 outside and 0.547 inside in contact. Fits condition on arrival, so they cannot establish whether contact causes deeper entry.

| Learned minus geometric success, FM only | Contact-only fit, active | Contact-only fit, free | Contact × boundary fit, active | Contact × boundary fit, free |
|---|---:|---:|---:|---:|
| Stale | +2.75 | −1.00 | +2.25 | −2.25 |
| M1 adapted | +3.25 | +0.50 | +2.75 | −0.75 |
| M8 matched | +2.50 | −0.50 | +2.00 | −1.75 |
| Flow | +1.75 | 0.00 | +1.25 | −1.25 |
| Ensemble | +1.50 | −1.50 | +1.00 | −2.75 |

Replacing inside/outside with contact alone costs 0.875 pp [−1.875, −0.125] on FM slots. Adding contact while retaining inside/outside leaves observed task success unchanged. With all eight slots available, the respective changes are −0.375 pp [−1.125, +0.125] and zero. The sign pattern is sensitive to the comparator. The four-parameter result argues against pooling contact alone as the explanation. No contact label was used to plan in Stage 1.

## Recommendation

Prioritize **testing whether planning adds value on compositional tasks**. Start with cross-episode PushT using the same flat, uniform proposer, Geo/Geo, matched OM and ensemble baselines across independent training seeds. Keep generator, candidate counts and reset streams aligned and split source and goal episodes before sampling confirmatory pairs. Report success and compute together. The uniform proposer is the key low-cost comparator. If planning still fails to separate there, prioritize alignment of value with remaining-budget success. The narrower nominal follow-up is a fixed-candidate swap of ensemble landing predictions versus ensemble probability and duration predictions. Neither a binary contact gate nor a residual landing model is justified yet.

## Reproduction and scope

PACE array 7803085 completed all 18 tasks in `~/scratch/LeOM/branch_smoke_01/stage1_18`. CPU job 7803064 used the original recorded branches. The original workspace holds episodes.json, trace.npz and hops.npz for each of 18 arms. The PR carries the summaries. The latter indexes each issued command by lane (ordered start index) and block. Of 334,058 commands, 323,023 had observed arrival or timeout and 11,035 were censored. Partial final blocks and unfinished commands never count as timeouts. Task hits remain in the success denominator. Per-episode summaries in episodes.json use replan endpoints only. The CSV summaries recompute from hops.npz and include observable final endpoints. Prefix depth is averaged over all searches, including those subsequently censored.

The [runner](../../../scripts/stage1.py) checks the ordered archive and fold map. 987 starts use the coefficient pair from the fold that excludes their episode. The other 13 starts share one episode absent from all fit data and use the mean of the five external fits. Every arm stores the assigned fold and all five coefficient pairs. The five core depth-five arms share the M1-adapted checkpoint and running cost with duration weight one and failure weight five, queried on the propagated state and current command. The new stream uses deterministic reset zero where no dataset seed is available. [Analysis](../../../scripts/stage1_report.py) verifies 18,000 episode outcomes, hop and block alignment, artifact hashes across arms, and identical starts. Intervals are 10,000 paired bootstrap resamples of the 176 source episodes, with equal weight per start. They condition on one training seed and are unadjusted for multiple exploration. Contact comparisons use pooled counts within each resample. The initial decision analysis is exploratory. Use `python -m scripts.stage1_report` and `python -m scripts.stage1_plot` from the repository root with the required dependencies.
