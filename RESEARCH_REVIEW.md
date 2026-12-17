# LeOM research assessment

16 December 2026 · fm-subgoal-proposer · archived code at 37e5da8 and separate local changes

**Recommendation.** Build the paper around when a model of a controller improves decisions. The best evidence is a reversal. On long-offset PushT, a planner that achieves fewer local arrivals solves more tasks. And the strongest Flow controller configuration uses an option model trained for a different controller. These observations challenge both local arrival as a training target and controller fidelity as the source of the gains. They suggest a testable question. **Which errors in a model of closed-loop behavior change the ordering of commands by eventual task success?**

## 1. Current state

### Scope and provenance

I inventoried the tracked tree, reviewed the main implementation, runners, tests, history and results guide, and examined the working changes separately. Across the 25 result directories I parsed 437 JSON files (427 with episode outcomes), checked column counts in 64 CSVs, inspected archive keys in 36 NPZs and checked loading of 11 saved hop tensors. No ragged CSVs or discrepancies above 0.01 percentage points between stored outcome means and associated row success rates surfaced. This checks internal consistency, not simulator correctness. I sampled individual traces and code paths for deeper analysis. No standalone manuscript, original planning document, raw training datasets, latent caches or trained run directories were available here. The external data sources and checkpoint names are in README.md, leom/fetch.py and setup_data.sh. I did not retrain or replay the cluster jobs.

The history matters. Commit 678a75f revised failed-hop constraints, f7595ed added held-out evaluation and frozen-environment handling, and 90ecdad is identified in results/README.md as the anisotropic fallback correction. Separate early sweeps from corrected runs. Commit 84ea1c5 adds the FM diagnostics/comparison archive, a795cd1 the Pillars results, and 51bf812 and eda2345 add and repair collection for cube-double. A collector is no evidence of multistage success. Scripts and results are interleaved across commits. An archive commit is a code reference, not proof of the exact executable used remotely.

### Working model and hypotheses

The motivating bottleneck is expensive, error-prone long action rollout from pixels. Can a frozen predictive representation support search over intentions by modeling what a goal-conditioned policy actually does? The subsidiary hypotheses are that predicted endpoints improve ranking over intended commands, directed controller time improves cost-to-go over symmetric distances, and controller changes can be accommodated through imagination alone.

* **Representation and behavior.** leom/encode.py, lowlevel.py, data.py and train_lowlevel.py provide released and scratch LeWM pathways, three-latent context and normalized five-action blocks. train_heads.py and controller.py support direct regression, conditional flow actions and model-based selection. train_subgoal.py fits hindsight proposals at different future offsets. Flow proposals and Flow actions are separate interventions.
* **Temporal abstraction.** leom/hops.py:48–74 rolls a controller inside LeWM until first entry into a latent ball or timeout. A high-level action is a command plus a controller and termination rule. leom/losses.py:153–175 combines endpoint regression or mixture likelihood, absolute duration error and arrival classification. train_option.py and stage2.py refresh simulated experience with planner queries, filter unreliable labels and support chaining. The imagined target is a model-generated outcome. The simulator provides a separate evaluation channel. “Real” in result fields means simulator execution.
* **Planning.** At 37e5da8, leom/planner.py:198–253 scores prefixes by accumulated predicted duration and negative log arrival probability plus weighted terminal distance. Landing uses the predicted endpoint for distance and subsequent transitions. Commanded uses the target itself. Both can still use predicted duration. Learned shooting, restricted retrieval, beam/tree search, direct gates, fallback and finishing policies change the intervention. leom/evaluate.py:205–254 samples demonstration windows or different-episode pairs. Goal offset H measures demonstration separation. Execution can have H or 2H steps.
* **Geometry.** leom/distance.py implements data-time and controller-hop quasimetric objectives, Hilbert learning, graph costs and temporal-difference variants. The toy in README.md and leom/toy_demo.py isolates coverage error with exact dynamics. Reported aggregate imagined ECE of 0.006 coexists with 0.98 predicted success on impossible wall commands. Coverage rounds raise crossing from 6% to 16%. This is a useful existence example, not a quantitative prediction for PushT.

### Independent reanalysis

Run `.venv/bin/python scripts/review_pairs.py`. Inputs are results/{pillars,om_ablation}/pusht/episodes/*.json and results/lewam/pusht/plan_off150.json. The script checks ordered episode and start identities, resamples whole episodes 10,000 times and retains window weighting. Differences are percentage points, with exploratory percentile 95% intervals conditional on the archived policies. All rows are PushT validation at offset 150, budget 300, 1,000 windows from **176 episodes**, except the final row at 100/200 with 477 episodes. No adjustment for method selection or multiple comparisons.

| First minus second | Success % | Difference [95% interval] | First-only / second-only wins |
|---|---:|---:|---:|
| Adapted hierarchy M1 vs flat Flow M1 | 71.2 / 62.3 | +8.9 [5.54, 12.25] | 167 / 78 |
| Flat Flow global M8 vs flat M1 | 50.2 / 62.3 | −12.1 [−16.54, −7.81] | 100 / 221 |
| Adapted M1 with goal snap vs without | 72.4 / 71.2 | +1.2 [−1.27, 3.72] | 102 / 90 |
| Adapted snap local M8 vs snap M1 | 72.5 / 72.4 | +0.1 [−2.32, 2.55] | 92 / 91 |
| Adapted snap M1 with odometry vs without | 73.5 / 72.4 | +1.1 [−1.43, 3.71] | 92 / 81 |
| Older vs adapted option model, snap local M8 | 76.6 / 72.5 | +4.1 [1.30, 6.88] | 119 / 78 |
| Older model configuration vs archived LeWAM Plan | 76.6 / 55.6 | +21.0 [16.63, 25.59] | 273 / 63 |
| Landing vs commanded with failure penalty, no fallback | 59.1 / 49.5 | +9.6 [6.47, 12.96] | 194 / 98 |
| Same comparison at offset 100 | 63.3 / 56.2 | +7.1 [3.71, 10.43] | 177 / 106 |

The cleanest practical finding is the M1 hierarchy advantage without odometry or best-of-eight selection. Equal weighting of episodes reduces +8.9 to +7.2 and the older-model advantage from +4.1 to +2.24. The archive's 72.5% adapted result includes goal snap and radius-gated M8. The 71.2% result is plain M1. run_pillars.sh:69–138 and leom/controller.py:50–55 show why flat global M8 is an inappropriate matched control for local M8. The older and adapted runs also use slightly different arrival radii (10.272 vs 10.213). The adapted model was trained in imagination. Calling that online simulator adaptation would be misleading.

**New trace check.** In results/pillars/pusht/episodes/hier_exp2b_adapt_om_flow_pi_m1_gsnap_off150_s0_s0.trace.npz, compare goal distance at closure to the previous command's goal distance, as in scripts/diag_arbitrage.py:82–116. Among 15,997 recorded arrived closures, the mean gap is +3.94 latent units. For 6,284 direct-goal commands the gap is nonnegative by construction. Excluding those leaves **9,713 arrivals, 81.8% positive, mean +2.32**. This is a hop-weighted description of selected, observed closures. Early stopping on the near side of a ball can generate it mechanically. It does not measure prediction error, prove exploitation, or establish a Hilbert-cost gap. Terminal transitions may be censored by leom/planner.py:1179–1190.

### Breadth and limits of the archived findings

These are archive summaries from results/README.md §§3–4 and the listed suites, separate from the new paired analysis.

| Evidence | Reading |
|---|---|
| results/flow_subgoal_ice/{pusht,cube,tworoom}/eval.csv | At PushT 150, FM proposer alone reaches 51%, MLP 41.9%, FM Hilbert 53%. At 100 the MLP hierarchy leads FM 61.6 to 60.2. Cube 100 at 2H favors flat 92% over FM Hilbert 86%. TwoRoom 75 at H favors flat 98.4% over FM Hilbert 86%. No universal hierarchy or flow advantage. |
| results/paper_controls/pusht/eval.csv and results/smdp_controls/pusht/dh_scale_s0.json | Nominal 150 Hilbert 57.8%, dH 50.1%, linearized dH 48.1%. Batched reference 59.3%, ensemble tree 59.1% without risk penalties and 58.8% with them despite 96.1% local success and ECE 0.030. Extra search has no clear demonstrated advantage here. |
| results/paper_controls/{tworoom,cube}/eval.csv and results/step1_fix/ | TwoRoom 75 under CEM adaptation reaches 32.2% vs stale dH 21.6%, yet adapted Hilbert reaches 28.6% and the directed advantage interval crosses zero. The nominal flat head is much stronger. Cube CEM swap tops out at 9% among reported arms. Corrected anisotropic evidence is inconclusive. |
| results/paper_controls/pusht/diag/cross_pusht_diag.json and results/pillars/pusht/eval.csv | Cross-episode PushT reaches 25.4% with the reported head stack and 35.2% with head+CEM at much higher predictor cost. Stitched FM without the same stack has 94.1% hop success and 18.8% task success. Different source and goal episodes do not establish that composition is necessary or feasible. |
| results/fail_diag/pusht/failures_off150.json and results/paper_controls/pusht/diag/off150_diag.json | Four runs jointly solve 79.2%, 19 heterogeneous runs jointly solve 91.2%. This is hindsight coverage. A deployable selector must identify a winner before observing outcomes. The demonstration waypoint agent is also fallible. |

## 2. Critical assessment

### What could be original?

[Temporally Abstract Partial Models](https://arxiv.org/abs/2108.03213) already studies option applicability and planning. [SkiMo](https://arxiv.org/abs/2207.07560) directly predicts skill outcomes. [Hi-LeWM](https://arxiv.org/abs/2607.12547) already freezes LeWM and investigates high-level subgoals and mismatch. [LeWAM](https://arxiv.org/abs/2610.12818) integrates action flow matching with JEPA prediction. Neither temporal abstraction, skill prediction, frozen hierarchy nor action flow alone sustains a priority claim.

The distinctive combination worth testing is distilling a replaceable closed-loop controller inside a frozen pixel model, then measuring which simulated command comparisons survive execution and controller changes. [Value equivalence](https://arxiv.org/abs/2011.03506) motivates evaluating decision-relevant predictions. Agreement on a sampled ranking is weaker than general Bellman equivalence. [QRL](https://proceedings.mlr.press/v202/wang23al.html) motivates directed optimal goal-reaching geometry. An observed policy timeout is weak evidence about optimal reachability. This literature screen establishes overlap, not exhaustive novelty.

### Threats that change the interpretation

1. **The archived ablation bundles several effects.** results/om_ablation records five planned hops, p_direct=0. At 84ea1c5 and HEAD, plan_learned injects the goal for both arms and generates later proposals from predicted landings even for commanded scoring. evaluate then changes both terminal evaluation and the state passed to subsequent duration and probability predictions. A direct goal gets zero commanded terminal distance. A score can therefore favor immediate goal attempts regardless of actual progress. The current uncommitted planner.py:356–420 removes the goal candidate and changes proposal rollout for commanded. Rerunning it would answer a different question. Also, “one-hop” in the guide can describe receding execution of the first command of a five-hop prefix search. It cannot establish that lookahead is unnecessary.
2. **Local reliability and task value diverge.** At 150 the commanded_wfail arm arrives 95.5% vs landing 93.1% yet loses 9.6 points. Short, easy hops, repeated goal attempts and differing numbers of closures per episode all change these rates. ECE is policy-selected. Compare on common exposures and include interrupted and terminal hops. In leom/losses.py the endpoint target includes failures. Charging another failure penalty may represent risk preference or double-count poor outcomes. The absolute-error duration head estimates a conditional median, which need not be expected time.
3. **The state and objective are questionable.** Dynamics see history while the option model generally sees only z and c. Two visually similar contacts with different velocities can imply opposite next actions. The actual objective is hitting a task goal before the budget expires. A weighted sum of time, log arrival and distance does not follow from that objective without extra assumptions. Neither distance at a mean endpoint nor a product of marginal hit probabilities generally gives multistep success.
4. **The geometry may be ill-posed.** In leom/distance.py:46–65, reaching a ball also pulls down distance to its center. On a line with radius 1, positions 0, 0.9 and 1.8 have successive zero first-entry times but positive end-to-end time if initial occupancy counts. Triangle inequality fails for that target. Code takes at least one block, so this illustrates the conceptual mismatch rather than a literal test failure. Reaching a set does not restart the controller at its center. The log inverse in make_cost also saturates under clamping. For random duration T, inverting expected discounted cost gives log(E[γ^T])/log γ, generally below E[T] by Jensen. Report clipping and duration dispersion before interpreting linearized costs as time.
5. **Split integrity needs repair before scaling seeds.** leom/data.py:80–90,119–124 uses the supplied seed to shuffle episodes. train_heads.py:187, train_subgoal.py:150, train_option.py:201 and evaluate.py:487 use args.seed for training or bank selection. evaluate.py:217,242 fixes evaluation membership at zero. With independent 95% training splits, roughly 95% of seed-zero validation episodes would be expected in another full training split. This is an expectation, not a measured historical leak. Seed-zero matched analyses avoid this particular issue. Check each checkpoint's vintage and whether a seed varied planning alone. Released backbone exposure remains unknown. Reused validation windows are development data.
6. **The unit of inference and the resource budget matter.** scripts/stats_audit.py:18–41 checks episode IDs only, omits starts and goal identities, and can print zero Monte Carlo p-values. Use exact pair keys and plus-one permutation estimates. Cross-episode evaluations reuse goals, requiring dependence-aware inference. The 64 selected contrasts in results/paper_controls/stats_summary.json are exploratory. Repeated tags can overwrite JSON while CSV retains both runs. The LeWAM pair comparison is real but results/lewam/eval_pairs.py and lewam_episodes_patch.diff cannot establish equal optimization effort, pretraining, hardware or latency. Count encoding, proposals, options, controller, training and simulator calls. Predictor rows alone miss most of some policies' work.

### Implementation readiness

The working tree extends seven modules with model-based Bellman targets, residual adaptation, risk scoring, controller routing and related changes. Treat these as prototypes. Local `.venv/bin/python -m pytest -q` gave **78 passed, 1 skipped, 4 failed**. All failures were in the pre-existing untracked tests/test_opportunities.py. Two proposer doubles lack k_max, HilbertTrainer lacks the invoked step method, and routing hits an out-of-range selection. Fix fixtures and check the production candidate count before interpreting these tests. They neither validate the new mechanisms nor invalidate archived runs. No existing research code was changed for this review.

## 3. Independent research opportunities

Scores are judgment calls from 1 to 5, higher is better. Rank favors information gained per experiment and dependencies. Each novelty rating concerns a potential result conditional on validation.

| Rank | Question | Impact | Novelty | Feasibility | Information gain |
|---|---|---:|---:|---:|---:|
| 1 | Does ranking survive a change of controller better than endpoint prediction? | 5 | 4 | 4 | 5 |
| 2 | Is the landing advantage a consequence of stopping geometry? | 5 | 4 | 5 | 5 |
| 3 | Can planning predict success within the remaining budget from contact history? | 5 | 4 | 3 | 5 |
| 4 | Can option models compose skills when training omits their composition? | 5 | 4 | 2 | 5 |
| 5 | Can a policy predict where additional computation helps? | 4 | 3 | 4 | 4 |

The first two can support a mechanism paper even with no new success record. The third changes the learning target. The fourth is the most consequential external validity test. The fifth has practical value if paired interventions reveal predictable differences. Defer another broad beam, ensemble or distance-weight sweep until a diagnostic indicates that search, uncertainty or scaling is limiting.

## 4. Experimental proposals

### A. Cross controller identity with model identity

**Hypothesis.** An older model can be a better command ranker because it discounts optimistic commands, even while predicting less accurate endpoints. Alternative explanations include unmatched training coverage, sample selection at execution, radius and plain checkpoint variance.

Train option models for regression, Flow M1 and radius-gated Flow M8 controllers using identical start-command pools, compute, termination and frozen backbone. Cross all three models with all three executing controllers. Include flat, proposer-only, shuffled endpoint residuals, direct short LeWM rollout and a scalar ranker with no endpoint decoder. Fix proposal RNG separately from action RNG. Repeat with planner-derived pools to isolate distribution shift. Verify whether M8 reranking was active during option generation.

Start with 200 held-out simulator states stratified by contact and remaining budget, eight shared commands including direct, and four stochastic repetitions per controller. Save complete physics and controller histories, verify deterministic replay, then branch one hop and continue with the same frozen policy to deadline. Reuse these 19,200 branches across scorers. Use separate replicates for choosing and evaluating the empirical best to reduce winner bias. Add repeats where estimates remain noisy.

Measure endpoint error, task-success calibration, pairwise ordering and **regret** (success probability of the best candidate minus that of the selected one). Include the best candidate's absolute success to expose proposal failure. If the older model wins on regret while losing prediction accuracy across seeds, train a pairwise continuation-value head using imagined branches and compare a separately labeled simulator-supervised upper bound. If the diagonal wins after controls, the old advantage was conditional. If all scorers have low attainable success, improve proposals or behavior first.

### B. Isolate the arrival-radius mechanism

**Hypothesis.** Scoring intended centers creates fictitious progress that grows with radius. A simple geometric correction could explain the apparent need for a learned endpoint model.

For a distance V that is L-Lipschitz in latent space, an arrived command obeys |V(landing)−V(command)| ≤ Lε. For Euclidean V, L=1. This bound gives neither a sign nor a Hilbert constant. For two candidates with equal running terms and errors bounded by Lε, a command margin above 2Lε cannot reverse their ordering on successful one-hop executions. Test rank reversals by margin, including violations on timeout separately.

Use a one-hop shared candidate tensor with identical duration, failure penalty and goal inclusion. Cross terminal input (command, predicted endpoint, observed endpoint diagnostic, and a near-side ball projection from the start) with direct goal included/excluded and ε multipliers 0.5, 1, 1.5. For projection move from command toward start by min(ε, command distance). Add fixed-duration termination and a distance-matched random residual. First rescore locked trajectories, then regenerate labels and retrain at each radius for end-to-end comparisons. At depth five separately vary proposal state, transition state and terminal argument. Log selected prefix length, repeated goals, net object displacement, Hilbert and physical gaps and success at fixed environment budget.

A radius interaction erased by projection supports a stopping-rule explanation. A residual advantage over projection on contact-rich states supports learning dynamics. Test on the exact toy with a wall and a wall-free version before expensive runs.

### C. Replace time-to-command with deadline-aware control

**Hypothesis.** History and joint endpoint-duration uncertainty are more useful than stronger directionality. For history h, goal g and b blocks left, evaluate a command by the expectation of immediate task hit before b plus, only on no hit and duration τ < b, continuation value V(h′,g,b−τ). Timeout can still lead to a useful state. Record within-hop hits because terminal position alone can miss them.

Compare current z-only models, a three-frame/action history encoder, a matched-capacity z-only model, and a simulator-state diagnostic. Cross scalar expected progress with a joint empirical distribution over outcomes and a direct finite-budget success critic. Use identical training labels where possible. Keep privileged task labels in a clearly separate arm. Compare Hilbert, scale-calibrated dH, graph distance and flat Flow at identical budgets. Fit scales only on development episodes and report saturation. Evaluate Brier score, conditional calibration, regret and area under the success-versus-budget curve at H, 1.5H and 2H. Split by matched appearance with divergent velocities. If history closes the privileged gap, change the option state. If a scalar critic matches the distributional model, prefer it.

### D. Establish that a task actually needs composition

**Hypothesis.** A transferable option model can combine familiar transitions into unseen routes. Construct one-way mazes with known shortest paths and a withheld route composed of seen edges. Then use leom/collect_cube_double.py to collect both object orders and withhold selected start-layout/order combinations from all fitted stages. Audit nearest train paths and verify reachability with a simulator oracle. Include impossible reverse routes to test abstention. Match feasible direct controls by physical distance and available slack. Vary minimum required stages independently of demonstration offset.

Compare flat history-conditioned Flow with equal data and parameter budget, proposer-only, retrieval graph, direct CEM, restricted macro-action search, one-hop and depth-matched LeOM. Include oracle proposal and oracle transition substitutions separately. Report per-stage completion, first irreversible mistake, recovery, unseen-order success and impossible-route false positives. A hierarchy-by-required-stage interaction that survives retrieval and compute controls would support composition. If the oracle proposer alone rescues performance, invest in proposing bottleneck states. If flat control ties on verified tasks, narrow the claim to efficient policy improvement.

### E. Learn the benefit of computation

**Hypothesis.** Failure uncertainty does not identify tasks that more search can rescue. From identical states randomize cheap Flow, local M8, CEM and one additional independent cheap attempt. Log incremental task success and measured latency. Learn the conditional gain over cheap control per millisecond on disjoint episodes. Compare random matched-rate routing, distance, ensemble uncertainty, predicted failure, always-cheap, always-expensive and a hindsight ceiling. Give each method equal total latency and environment steps, including restarts. Report success-cost frontiers, tail latency and rescued minus spoiled cases on cross-episode PushT. If gain prediction cannot beat random routing, the 91.2% union likely offers limited actionable selection information under these inputs.

## 5. Research roadmap

1. **Immediately, before new training.** Freeze historical and working variants separately. Save immutable split manifests and hashes for backbone, controller, proposer, bank, option model and tests. Separate split, initialization, window, planning and execution seeds. Verify no unintended intersection. Fix the four prototype tests. Make run IDs immutable and log full resolved configuration, including actual sample radius, prefix depth, RNG streams and hardware. Reserve untouched episodes or collect fresh ones since the old validation set informed development.
2. **First experimental cycle.** Reproduce M1 flat vs M1 hierarchy, older vs adapted local M8, and landing vs commanded_wfail with radius fixed. Add flat radius-gated M8 and older-model M1. Run B on the toy and A's branch pilot on PushT. Stop scaling search if the empirical best command scarcely improves on flat behavior. Report a negative mechanism result if projection removes the advantage.
3. **Confirmation.** Prespecify success at 150/300 on fresh PushT windows as the primary endpoint, with M1 hierarchy minus flat M1 and learned endpoint minus projection as primary contrasts. Set a practical target before seeing new results, provisionally 3 points at matched latency. Use pilot episode and seed variance to simulate power for that target. Start with five independently trained pipelines and multiple execution streams, then choose sample size from the pilot before unblinding confirmation. More windows from the same episodes cannot replace independent pipelines. Pair starts and goals across methods. Resample seeds and episodes as crossed factors, report per-seed effects and both episode and window weighting, use disjoint start/goal groups or multiway clustering for stitched tests, and apply Holm correction to primary contrasts. If precision is insufficient, report uncertainty without declaring equivalence.
4. **Next cycle.** Use the branch data to choose between C and E. Pursue history if matched states disagree systematically, routing if expensive interventions show predictable benefit, and a different controller or proposer if no candidate works. Repeat the selected result on an independently trained backbone and one non-PushT task.
5. **Longer term.** Run D first in exact geometry, then on double manipulation after basic single-stage competence and coverage are verified. Release branch manifests, seed-level outcomes, timing and negative controls. Make any composition claim depend on out-of-distribution stages and strong flat baselines.

## 6. Highest-leverage decisions

1. **Use identical simulator branches to evaluate command ranking.** One dataset can distinguish a deficient proposer, inaccurate world model, poor ranker and weak controller.
2. **Try to eliminate the learned endpoint advantage with a geometric baseline.** This is the cheapest serious falsification of the central mechanism.
3. **Treat the older-model win as a replication target.** If it persists, the mismatch between predictive fidelity and control utility becomes the central scientific result.
4. **Anchor long-horizon claims in withheld compositions.** Until then, describe the evidence as improvement on long-offset PushT windows, with mixed transfer.

The strongest current claim is modest and useful. On the archived PushT protocol, a hierarchy improves a strong single-sample Flow controller. Establishing why it works, when it transfers, and whether a simpler correction suffices would add substantially more scientific value than another selected validation maximum.
