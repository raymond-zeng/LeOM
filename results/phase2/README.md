# PushT Phase 2 • Search, calibration and composition

[Paired contrasts](contrasts.csv) · [Rates and first decisions](rates.csv) · [Stage 1](../phase1/stage1/README.md)

**The offline ensemble achieved 31.6% on cross-episode PushT.** It beat flat M8 by 9.2 pp, but the data leave its advantage over the offline uniform proposer and geometric planning unresolved. On nominal PushT, calibrating a single model brought success to 75.6%, within 0.3 pp of the ensemble. Equivalence has not been established.

## Scope and provenance

PACE array 7805304 covers nominal and offline-proposer cross-episode evaluation. Array 7805305 uses the stitched proposer from training job 7805278. All share Flow M8 r12, forced goal snapping, a 300-step budget and 768 candidates at depth five unless specified. Stage 1 supplies unchanged controls including the matched model, ensemble and uniform proposer on the same 1,000 ordered nominal starts. Nominal intervals resample 176 source episodes. Each cross-episode arm uses 500 ordered pairs from 323 source and 261 goal episodes. The pools are disjoint, so the analysis independently resamples both axes and multiplies pair weights. All 95% intervals use 10,000 replicates, one training seed, equal weight per start and no multiple-testing adjustment. Results are exploratory.

## Nominal PushT

| Horizon | k=2 | k=4 | k=6 | k=8 | Uniform 1–8 |
|---|---:|---:|---:|---:|---:|
| Proposer success | 67.9% | 71.4% | 72.3% | 70.9% | 73.8% |

Uniform leads the tested fixed horizons. Its advantage over k=6 is 1.5 pp [−1.18, 4.24]. This leaves horizon randomization unresolved. The fixed-horizon sweep covers even horizons only.

| Ensemble width at depth one | Success | First predicted failure | First timeout | First blocks | First realized Hilbert progress |
|---:|---:|---:|---:|---:|---:|
| 8 | 72.4% | 1.66% | 4.92% | 5.10 | 2.94 |
| 64 | 71.5% | 1.78% | 9.64% | 5.80 | 3.36 |
| 768 | 67.6% | 1.43% | 12.05% | 6.06 | 3.61 |

The first-decision columns use the same 996 starts outside the snap radius. The 768 vs 8 success change is −4.8 pp [−7.40, −2.34]. On all completed searched hops, the timeout rates are 11.13%, 11.02%, 9.31%. Later visits and duration depend on the policy, so the first-decision comparison is more informative about selection. At width 768 the depth-five ensemble gains 8.3 pp [5.31, 11.37] over depth one. This establishes a depth effect. Random continuation noise, changed effective selection pressure and informative lookahead remain competing explanations.

| Depth-five landing | Probability and duration | Success | Change from matched |
|---|---|---:|---:|
| Matched | Matched | 71.8% | — |
| Ensemble | Matched | 74.7% | +2.9 [0.21, 5.62] |
| Matched | Ensemble | 74.6% | +2.8 [0.20, 5.37] |
| Ensemble | Ensemble | 75.9% | +4.1 [1.59, 6.63] |
| Matched | Calibrated probability, matched duration | 75.6% | +3.8 [1.46, 6.15] |
| Ensemble | Ensemble with one probability SD subtracted | 74.7% | +2.9 |

The two swaps have similar point estimates. Their interaction is −1.6 pp [−5.09, 1.96]. Neither component is established as the dominant mechanism. The original ensemble checkpoint has scale 1, bias 0 and uncertainty coefficient 0. The matched single model uses raw logits. The LCB row records an effective score rather than a probability estimate. Query counts count state-command pairs. Ensemble rows require four member evaluations and swaps use both models.

Job 7806061 fitted the single model on 8,192 imagined hops drawn from a pool of 758 validation episodes excluding all 176 nominal evaluation episodes. The fitted scale was 0.316 and the bias was 0.455. The uncertainty term vanishes with one member. Calibration won on 90 starts and lost on 52 compared with the raw matched model. Ensemble minus calibrated single was +0.3 pp [−2.18, 2.82]. Calibrated single minus uniform was +1.8 [−1.37, 4.92]. The earlier shared-pool fit reached 74.9% and is archived separately under exploratory/.

Among completed searched hops, predicted versus observed failure moved from 0.19% versus 6.09% to 1.66% versus 5.85%. The gap persists. Rescaling logits also changes the effective penalty and which commands are selected, so task gains alone cannot identify calibration as the causal mechanism. The calibrated planner used 42.06 million single-model queries versus 42.96 million four-member queries for the ensemble. These are query counts, not measured speedups.

## Cross-episode PushT

The [sampler](../../scripts/phase2.py) assigns the goal pool before sampling, excludes geometry-fit episodes from that pool, shuffles before subsampling and preserves the original source-fold exclusions. These pairs differ from archived cross-episode evaluations. The offline proposer is the existing checkpoint. The stitched proposer follows the original 40k recipe with cross fraction 0.25, pool 16 and the fixed manifest. The comparison includes training recipe differences. The retrieval control snaps a point one arrival radius along the goal direction to the closest of 20,000 training latents. Geometry and matched planning share matched duration and probability outputs. The geometry arm still queries an option model.

Flat M8 reached 22.4% and retrieval reached 20.2%. Both are shared controls.

| Method | Offline | Stitched |
|---|---:|---:|
| Fixed k=2 | 22.8% | 13.6% |
| Uniform horizon | 25.8% | 14.0% |
| Geometry | 26.8% | 24.6% |
| M8 matched | 30.2% | 26.4% |
| M8 ensemble | 31.6% | 27.4% |

| Offline ensemble compared with | Wins / losses | Difference in pp | Paired 95% interval |
|---|---:|---:|---:|
| Flat M8 | 73 / 27 | +9.2 | [2.39, 16.07] |
| Offline uniform | 53 / 24 | +5.8 | [−0.18, 11.78] |
| Offline geometry | 48 / 24 | +4.8 | [−0.96, 10.78] |
| Offline matched | 45 / 38 | +1.4 | [−4.73, 7.71] |

The proposed 5–10 pp advantage over both uniform and geometry is unconfirmed. The offline ensemble used 52.30 million option queries and 182,880 predictor rows versus zero option queries and 81,320 predictor rows for uniform. The matched single model beat flat by 7.8 pp [1.27, 14.46] and trailed the ensemble by only 1.4 pp.

Within the stitched family, ensemble gained 13.4 pp [7.50, 19.63] over uniform and 2.8 [−3.33, 8.98] over geometry. Stitched uniform trailed offline uniform by 11.8 pp [6.07, 17.89]. The difference in ensemble gains over uniform between proposer families was +7.6 [−0.58, 15.73]. This is consistent with search compensating for weaker proposals, but the interaction remains uncertain.

## Next experiment

Replicate offline uniform, geometry, matched, calibrated single and ensemble across independent training seeds and fresh disjoint episode pools. Exclude both cross-episode pools from any new calibration fit. The nominal calibration exclusion only protects the nominal cohort. Compare learned continuation scores against scores with continuation improvements shuffled across first commands within each state, retaining the depth-one scores. This tests whether future information matters beyond randomizing the first-command ranking. Include a raw-logit failure-weight sweep to separate calibration from changing the strength of the failure penalty.

## Audit status

All 22 arms completed and 16,000 primary evaluations passed the paired trace audit. The replacement calibration run supersedes one 1,000-start exploratory run. The two arrays were 7805304 and 7805305, with calibration rerun 7806061. Run `python -m scripts.phase2_report` locally to regenerate the tables. The checker verifies ordered pairs, trace consistency, matched artifacts, disjoint cross-episode pools and the nominal evaluation exclusion for calibration.
