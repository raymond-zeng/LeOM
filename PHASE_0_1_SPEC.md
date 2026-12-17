# LeOM split integrity and counterfactual PushT collection

Design for steps 0.1 and 1.1 against 37e5da8 plus the existing working edits. The split CLI, cache and training integration are implemented. The four-anchor collector and mechanical audit are implemented. The full campaign and inferential analysis remain proposed. No cluster run is implied. The first deliverable is a verified replay fixture. The second is a reusable dataset of outcomes under fixed candidate interventions.

## 0.1 | Make episode membership independent of optimization

### Contract

Keep the current sorted unique episode IDs, NumPy shuffle, rounding, validation-first partition and training fraction semantics in leom/data.py:80–90. Use a single canonical population from the raw episode_idx or ep_idx column, before filtering short episodes, invalid windows or missing features. Intersect eligible rows with that partition. Never repartition a reduced set of IDs. Fail on unknown IDs or an empty requested split. Report missing cache IDs and require the manifest when the cache lacks the full population.

Proposed signatures (existing positional arguments retained)

~~~python
episode_split(episodes, frac=1.0, val_frac=0.05, seed=0)  # low-level partition RNG
LatentBuffer.load(path, device='cpu', split='train', frac=1.0,
                  val_frac=0.05, seed=None, *, split_seed=None, manifest=None)
eval_starts(dataset, n, goal_offset, seed, split='val', val_frac=0.05,
            frac=1.0, *, split_seed=0, manifest=None)
cross_episode_pairs(dataset, n, seed, split='val', val_frac=0.05,
                    frac=1.0, min_rem=1, *, split_seed=0, manifest=None)
~~~

Resolve omitted split_seed to zero. For legacy LatentBuffer callers only, seed is a deprecated alias for split_seed. Warn on use, reject conflicting explicit values. All repository calls use split_seed by keyword. Keep eval_starts seed as the window RNG. Pass split_seed and manifest through the internal cross_episode_pairs → eval_starts call and the independent goal pool. Preserve split='all' as an explicitly non-held-out diagnostic.

| CLI flag | Default | Sole responsibility |
|---|---|---|
| --split-seed | 0 | Episode partition and nested training fraction |
| --seed | existing per entry point | Initialization and training stochasticity, evaluation execution RNG |
| --pair-seed | omitted → --seed | Evaluation pair sampling only. Explicitly set 0 for paired campaigns |
| --plan-seed | existing behavior | Planner stream in legacy evaluation. The collector isolates streams separately |
| --split-manifest | path, optional for legacy runs | Immutable partition, required for confirmatory jobs |

### Patch map

1. Add manifest creation and validation in leom/data.py and a CLI in scripts/make_split.py. Read raw dataset metadata directly via stable_worldmodel.data.load_dataset and the same episode column discovery as leom/evaluate.py. Resolve the split once per job. Keep episode IDs as integers.
2. Update both buffers in leom/train_heads.py:187–188, train_subgoal.py:150–151, train_option.py:201–202, train_odom.py:109–110, diagnose.py:57–58 and scripts/diag_dh_scale.py:49. Preserve seed_all(args.seed) and model RNGs. Audit shell launchers for seed-derived caches, implicit resumes and checkpoint collisions.
3. In leom/evaluate.py:205–254,487,517–530 use the same manifest for starts, goals, training buffer, graph and retrieval bank. Save resolved seeds, partition hash, pair hash and checkpoint hashes to the row and episode JSON. Add a distinct run ID to filenames. Validate input provenance at evaluation. In train_lowlevel, train_heads, train_subgoal, train_option and train_odom reject mismatched state hashes before restoring optimizer state or skipping a finished run. Mark legacy checkpoints with unknown membership as unverified. Do not retroactively certify them by assigning a default seed.
4. Require a separate manifest for each (split_seed, frac). Reject conflicting explicit --frac values. leom/encode.py and leom/data.py:encode_dataset must embed split_sha256, backbone_exposure and normalization_provenance. Match scratch training via per-dimension float64 nanmean/nanstd (population std) on manifest.train_ids only. The installed stable_worldmodel/data/dataset.py uses clip_indices with optional transform=None and reshapes action blocks. Reject transforms in strict mode and normalize raw actions explicitly. leom/train_lowlevel.py:139–147 currently loads all windows and global action statistics. For a strict scratch experiment filter dataset **sequence indices** by source episode before DataLoader sampling, assert every frame in a sequence belongs to that episode, and compute action statistics from retained train rows. Propagate the same normalization to encoding and evaluation. Preserve released-model statistics for historical reproduction. Record backbone exposure as train_only, full_dataset or unknown and normalization provenance independently. A released backbone with unknown exposure supports a downstream holdout claim only.
5. In scripts/stats_audit.py and scripts/mcnemar_audit.py share a pair validator. Compare ordered tuples (start episode, start step, goal episode, goal step), including duplicates. Derive same-episode goals from start + offset. Require explicit goal arrays for cross-episode data. Check task, dataset, budget, partition and pairing mode. Reject missing keys except through a documented legacy adapter. Cluster by source episode for ordinary windows. For stitched tests use paired differences with Cameron–Gelbach–Miller variance (start + goal − ordered pair cluster contributions) for disjoint roles. When episodes recur across roles, also use dyadic variance allowing shared endpoints in either role: sum squared centered incident score totals by episode minus sum squared totals by unordered edge, scaled by N² in the denominator. Report cluster counts, degree concentration and both estimates. Flag nonpositive variance or sparse effective clusters as inconclusive. Do not use connected components or independent row tests. Reserve disjoint role pools for prespecified confirmation. Use (extreme + 1)/(draws + 1) for Monte Carlo p-values.

### Manifest schema v1

One UTF-8 JSON object per partition. Required fields are schema_version=1, task:string, dataset_id:string, dataset_revision:string, population_sha256:string, split_seed:int, val_frac:number, frac:number, train_ids:int[], val_ids:int[], unused_ids:int[], split_sha256:string. Population hash covers sorted (episode ID, row count, max step) tuples. Dataset revision identifies source content independently of that structural hash. Split hash covers the canonical JSON excluding split_sha256, using sorted keys, compact separators, sorted ID arrays and no NaNs. Unused IDs are withheld by frac. Require pairwise disjointness and union equal to the population. Fit all hyperparameters on train-derived calibration episodes or prior development data. Reserve a fresh independent test collection for confirmation.

Proposed invocation from repository root

~~~bash
.venv/bin/python -m scripts.make_split --task pusht --dataset-revision "$DATASET_REVISION" --split-seed 0 --frac 1 --out splits/pusht-v1.json
.venv/bin/python -m pytest -q
~~~

### Acceptance tests

- In tests/test_split_integrity.py construct 200 uneven, noncontiguous episode IDs with shuffled rows. At seeds 0, 1 and 2, require identical training membership, identical validation membership, zero intersection, identical pair arrays with pair seed 0, and unchanged membership when only the pair seed varies. Repeat with split seed 17, frac 0.1 and cross-episode goals. Verify training subsets nest, val stays fixed, and short episodes do not shift membership.
- Compare against historical seed-zero indices exactly. Test manifest mismatch, partial cache, incompatible resume, shuffled starts within an episode and a changed goal with identical starts. Repeat set-intersection checks against actual cache and dataset before launch. Store observed counts and hashes.
- Separate regression gate for the existing prototypes. leom/stage2.py:50–66 already intersects prefix masks in the working tree. Verify finite u_max is actually forwarded from training, an unreliable middle hop excludes all later chain labels, and a reliable independent row still contributes gradients. Test all-masked batches and timeout handling. leom/heads.py:727–746 already returns multiple landings but landing is sample zero. Test explicit terminal reducers on a deterministic bimodal fixture and specify recursive state separately. Preserve M=1 behavior. Check leom/planner.py:_query_om and _terminal_cost rather than globally replacing sample zero with a mean.
- Check the four previously failing tests/test_opportunities.py cases (proposer k_max fixtures, HilbertTrainer API, routing top-k bounds). Full suite must have no failures. Explain skips and run the environment-dependent replay test on the target machine.

## 1.1 | Counterfactual branching collector

### Estimand and cohort

Estimate one forced command under a specified controller, followed by a specified continuation, conditional on the exact same observed history, physics state, goal and remaining deadline. No planner selects the executed first command. All scorers see the same candidate tensor. Treat the archived val split as exploratory.

Default pilot uses offset 150, budget 300 environment steps, frameskip 5, T_max 8 blocks and one fixed numeric epsilon per campaign (initial proposal 10.21). Select 200 live block boundaries with at least 80 environment steps left (40 for the option and 40 for continuation). Sample eligible source windows first with pair seed 0. Choose at most one anchor per window, cap two per source episode when feasible and report actual episode count. The archived 1,000 windows cover only 176 episodes. Balance early vs later history and contact vs free motion using an anchor-time Pymunk agent vs block shape overlap query (any nonpositive signed separation, record shapes, tolerance and implementation in run.json). Apply at t=0 too. Separately log preceding block displacement >1e−3, null at startup. Log sampling probabilities and shortfalls. Do not select on future success. Use a frozen Flow M1 goal-directed prefix policy for the pilot. Collect a separate hierarchical-prefix cohort for distribution sensitivity.

### Step 2 smoke gate

The smoke command is limited to four anchors. The local fixture uses real PushT physics, synthetic inputs, tiny models and a shortened two-block budget. Run `.venv/bin/python -m pytest -q tests/test_branch_replay.py tests/test_branch_regressions.py`. This exercises the mechanics only. The PACE config uses 300 steps, eight-block hops and the released checkpoints. Check paths in configs/branches/pusht-v1.json and set DATASET_REVISION to the immutable dataset revision. Run from the repository root in the project environment. Create the manifest once, then reuse it unchanged.

~~~bash
.venv/bin/python -m scripts.make_split --task pusht --dataset-revision "$DATASET_REVISION" --out splits/pusht-v1.json
.venv/bin/python -m scripts.audit_pusht_split --manifest splits/pusht-v1.json --cache latents/pusht.pt
.venv/bin/python -m leom.collect_branches --config configs/branches/pusht-v1.json --stage anchors --limit 4
.venv/bin/python -m leom.collect_branches --config configs/branches/pusht-v1.json --stage verify --limit 4
.venv/bin/python -m leom.collect_branches --config configs/branches/pusht-v1.json --stage run --limit 4
.venv/bin/python -m scripts.audit_branches --root results/branches/pusht-smoke-v1 --limit 4
~~~

The preflight checks raw/cache row alignment and reconstructs each archived ordered (episode, start) array at its own offset. Archived episodes are samples of validation, not a complete validation ID list. Verify the real non-direct firing rate before choosing a radius. For a global M8 sensitivity run use radius 0 in a copied config with a new output root. Use the same immutable config throughout each run. Resume the run stage by repeating it. Only complete shards passing checksums are reused.

Capture saves source Window tensors, reset payload and action prefix. World.evaluate overrides the initial pixel input with the dataset frame. Keep that frame separate from the simulator render. If the dataset has no seed, this collector explicitly uses reset seed zero. Historical unseeded physics cannot be certified identical. Compare B=1 with TF32 disabled for captured and reconstructed windows. Log the separate B=8 versus B=1 error with normal device settings. Require exact RGB and verify all bodies at each reference step on both fresh and reused environments. Record signed separation across all circle/polygon pairs and agent-block post-solve counts per preceding primitive step. Paired Flow M1/M8 share the first noise draw. Near-only selection now avoids a discarded draw, so global RNG trajectories can differ from historical runs.

### Full campaign extensions (pending)

After the smoke gate, implement the larger sampler and hierarchical continuation subset. Support --shard-index i --num-shards n, assigning complete anchors by sorted ordinal modulo n. The production limit should select a prefix of the full precomputed anchor manifest. Resume only verified complete shards. Compute IDs and RNG keys before sharding.

- leom/collect_branches.py owns config validation, checkpoint loading, anchor sampling and the stage CLI. Reuse leom/evaluate.py:487–530 for loading semantics and leom/tasks.py:PUSHT_CALLABLES for initial dataset resets.
- leom/branch_replay.py provides capture_anchor, restore_by_replay, verify_replay, execute_hop and continue_to_deadline. Expose an optional pre-action observer in LatentPolicy.get_action after Window initialization/push and before agent.act. Existing _record runs after action choice and cmd is summed raw movement. It cannot recover the candidate latent. Disable finetuning, displacement, action noise, fallback, finishers and auto-reset for forced branches.
- leom/planner.py exposes a pure propose_candidates(window, goal, generator) adapter for the configured proposer and a score_candidates adapter. No implicit direct injection, resampling by score, command mutation or forced execution through HierAgent. Use CommandPlanner.evaluate with shape [B,8,1,D] for one-hop diagnostics and export individual score terms. For later depths distinguish proposal state, recursive state and terminal input.
- scripts/audit_branches.py validates keys, replay and censoring, then produces paired estimates. It must work without checkpoints once predictions are exported.

### Required config fields

JSON config contains task, dataset_id, dataset_revision, split_manifest, eval_split, goal_offset, budget_steps, frameskip, t_max_blocks, eps, n_anchors, draws, hier_subset_size, pair_seed, anchor_seed, proposal_seed, execution_seed, continuation_seed, output_root and checkpoint paths keyed by lewm, mse_heads, flow_heads, hilbert_heads, proposer, stale_om, adapted_om. Require an explicit hierarchical continuation config with checkpoint IDs, planner parameters and cost. Resolve paths and record SHA-256 hashes, Git revision and working diff hash, package versions, hardware, normalization arrays, action convention, tensor dimensions, proposal settings, RNG algorithm and replay tolerances in run.json. Exclude output path, shard indices and limit from the scientific config hash.

### Replay is a hard gate

The installed stable_worldmodel/envs/pusht/env.py:358–367 returns seven observation values. It omits block linear and angular velocity. Its _set_state at lines 514–528 also calls space.step(dt). Restoring a mid-episode observation through that setter is unsafe for this experiment.

1. Save the exact initial dataset reset payload, goal payload and pixels, reset seed/options, wrapper configuration, and raw float32 action prefix at every environment step. Recreate the original reset and callable order in a clean environment, then replay those actions. Never reapply _set_state at the branch point. Snapshot acceleration is optional only after replay equivalence tests.
2. Save both bodies' position, velocity, angle and angular velocity, the environment clock, done flags and contact observations for verification. Compare the replayed physical state and rendered pixels at the anchor. Preserve the true Window from leom/lowlevel.py:67–84 with n=1,2,3 depending on startup. It contains n latents and n−1 normalized flattened action blocks. Never fabricate history. Check that the final encoded frame matches window.last. Store the encoded final goal separately.
3. In a disposable replay, execute two recorded reference blocks including contact transitions where available. Compare physical state after each primitive action, termination flags, frame hashes and the next Window against the uninterrupted source trajectory. Restore afresh before each intervention. Initial tolerances are absolute 1e−6 for physical components, 1e−5 for float32 latents, exact pixel hashes and flags on the same stack. Record maximum discrepancies. Stop on mismatch and investigate before relaxing tolerances.
Compare fresh construction against reset of a previously contact-active instance on the same replay and two reference blocks. Allow reuse only after equivalence on active contacts, including flags and velocities. Otherwise use fresh instances.
4. Derive random streams from SHA-256 of canonical tuples (run seed, anchor ID, candidate ID, controller ID, replicate, phase, block, sample index). Use separate namespaces for proposal, model sampling, execution and continuation. Use explicit generators or isolated framework RNG contexts. For paired M1/M8 draws share sample zero only if the implementation supports exact alignment. Verify batch order and shard independence. Physics replay RNG is independent of policy draws.

### Intervention protocol

For each anchor freeze eight candidates once. Slot 0 is the goal. Slots 1–7 are raw FM proposals with recorded k sampled as the first seven entries of a uniformly random permutation of 1..k_max (require k_max ≥7). For k_max=8 this misses exactly one horizon and always covers both short and long pairs. For larger sets check actual coverage. No bank snapping or minimum-distance retries in the primary pool. Preserve duplicate draws and flag them. Evaluate direct-excluded policies on slots 1–7 and add an eighth FM draw in a separately labeled equal-count sensitivity run. A max over this pool is a sampled candidate ceiling, not a global optimum.

Use leom/controller.py:HeadController with regression M1, Flow M1 and Flow M8 with select_radius=12 and lowlevel supplied only for M8. The radius compares the current latent to the forced command. Record eligible and selected blocks. Smoke gate: m8_fire_rate = fraction of local M8 branches with m8_blocks > 0, stratified by direct vs FM and start_command_norm <12 vs ≥12, with raw counts. If pooled FM rate <25%, replace local M8 with unconditional M8 (select_radius=0) in a new versioned campaign, retaining three arms. Keep the local M8 smoke results separate. Empty cells are undefined. Four anchors diagnose exposure, not population rates. Execute four repeats per controller. Deterministic first hops can reuse identical verified transitions, but independent continuation seeds remain required. These arms estimate the value of local M8. Estimating the CEM intervention requires adding an explicit head+cem arm.

At every full block query controller(window,c), undo action normalization exactly as LatentPolicy.get_action does, step each primitive action and record first task hit. After each completed block encode the actual frame and push the normalized block. Check strict norm(z−c) < eps only after at least one full block. End on task hit, deadline, environment truncation, arrival or timeout. Keep separate flags for simultaneous events. If task success occurs mid-block, record the terminal observation before reset, count task success and leave block-level landing and arrival labels missing. Never label a partial block a failed arrival. Treat truncation before deadline as censored. Save timeouts as valid endpoint outcomes. Optionally record the first arrival over other radii on uninterrupted reference trajectories in a separate study.

Continue each nonterminal branch from its exact post-hop Window and remaining primitive-step budget with Flow M1 directed to the final goal. For 50 preselected stratified anchors also replay to the identical post-hop state, then initialize a fresh frozen HierAgent with no inherited plan, using the same Window and deadline. Count hits during the forced hop for both continuations. Primary design yields 19,200 forced branches and at most 4,800 additional hierarchical continuations. Do not count continuations as independent first-hop observations.

### On-disk schema v1

Use one atomic directory per anchor under output_root/anchors/<anchor_id>/. Write temporary files, validate shapes and checksums, then publish a completion marker last. JSON uses null for missing scalars. NPZ uses numeric arrays only, allow_pickle=False, with explicit validity masks for missing observations. D is latent dimension, A raw action dimension, F frameskip, n actual history length, B=96 forced branches per anchor, S model sample count. All timestamps are integer primitive steps unless explicitly labeled blocks.

| File | Key and typed fields |
|---|---|
| run.json | Resolved config and provenance above, schema_version:int, run_id:hex, split_sha256:hex |
| anchors.jsonl | anchor_id:hex, episode:int, start:int, goal_episode:int, goal_step:int, t:int, remaining:int, prefix_policy:str, stratum:str, inclusion_probability:float, hier_subset:bool |
| reset.json | reset_seed:int, options:object, callables:array, elapsed_steps:int, package and wrapper IDs, replay status and per-field maximum errors |
| anchor.npz | reset_state:f64[R], goal_state:f64[G], prefix_raw:f32[t,A], bodies:f64[2,6] ordered agent/block and x,y,vx,vy,angle,omega, window_z:f32[n,D], window_a:f32[n−1,F*A], goal_z:f32[D], anchor_rgb and goal_rgb:u8[H,W,3], reference_raw:f32[L,A], reference_bodies:f64[L,2,6], reference_done:bool[L], reference_rgb:u8[L,H,W,3], L≤2F |
| candidates.npz | command:f32[8,D], source:i8[8] (0 goal, 1 FM), k:i32[8] (0 direct), duplicate_of:i32[8] (−1 unique), pool_seed:u64 |
| predictions/<model_id>.npz | landing_samples:f32[8,S,D], weights:f32[8,S], tau_blocks:f32[8], p_arrive:f32[8], unc_land, unc_aleatoric, unc_p, unc_tau each f32[8] with individual validity masks. Use RMS L2 deviation of member means, RMS within-member L2 deviation, population std of member probabilities and durations respectively. Absent replication is missing, not zero |
| costs/<cost_id>/actual.npz | Once per cost head for hilbert, dH, dH_linear and l2. start scalar, command:f32[8], lambdas:f32[L], geometric:f32[L,8], actual_endpoint:f32[B], valid:bool[B]. Smoke uses four fixed λ values. Add the separately fitted calibration value before confirmation. |
| costs/<cost_id>/<model_id>.npz | mean_endpoint, mean_cost, upper_tail_cost f32[8], sample_cost:f32[8,S]. Smoke uses weighted upper-tail mass 0.5. Weights are in predictions. |
| branches.jsonl | branch_id:hex, row:int, candidate:int, controller:str, draw:int, execution_seed:uint64, steps:int, full_blocks:int, first_hit_step:int?, arrived:bool?, timeout:bool, truncated:bool, deadline:bool, endpoint_valid:bool, stop_reason:str, start_command_norm:float, started_inside_eps:bool (strict <), m8_blocks:int, predictor_rows:int, elapsed_ms:float, hilbert_start/command/end:float?, err_pos/agent/block/angle before and after:float?, end_command_norm:float? |
| endpoints.npz | landing:f32[B,D], valid:bool[B], bodies:f64[B,2,6], raw_actions:f32[B,T_max*F,A], action_count:i32[B], normalized_blocks:f32[B,T_max,F*A], full_blocks:i32[B]. Ignore padding. Reconstruct post-hop Window using stored block-end latents z_blocks:f32[B,T_max,D] |
| continuations.jsonl | branch_id:hex, policy_id:str, seed:uint64, success:bool?, first_hit_step:int?, censored:bool, extra_steps:int, predictor_rows:int, elapsed_ms:float. Hit times measured from anchor |
| complete.json | run_id, anchor_id, row counts and per-file SHA-256 hashes |

Use SHA-256 of (dataset revision, episode, start, goal episode, goal step, t, prefix digest) for anchor_id. Hash (run_id, anchor_id, candidate, controller, draw) for branch_id. Continuation key is (branch_id, policy_id). Explicitly mark unobserved endpoint values. Reject duplicate keys, wrong budgets, inconsistent flags and missing continuations.

### Analysis and acceptance

- Report endpoint error, duration error, calibration, distance-to-command divided by epsilon, and Hilbert(end,g)−Hilbert(command,g). Split direct vs non-direct, arrival vs timeout, near vs far and contact vs free. Report task hits and censored endpoints separately. Hilbert progress is a learned proxy. Physical error reductions are observable but can penalize useful setup motions.
- Fit the geometric retraction separately for starts inside and outside (including equality) on disjoint calibration hops. Primary directional test uses successful non-direct outside starts only. Report radial and orthogonal residuals separately by start stratum, with zero-length directions undefined. For u=min(eps,||z−c||)(z−c)/||z−c||, set u=0 at equality. Squared-error optimum λ*=clip(sum u·(landing−c)/sum ||u||²,0,1). A zero denominator is unidentified. Compare 0, .25, .5, .75, 1 and λ*. A median displacement is no hard bound on shell penetration. Measure signed radial and orthogonal residuals separately.
- Estimate fixed-policy success and paired rescues minus spoils at matched deadlines. Compare scorer choices on identical candidates. Four Bernoulli draws give coarse estimates. Use two draws to choose a reference candidate and two to evaluate, then swap halves. Label this a held-out empirical comparator, not unbiased optimal regret. Report ties and uncertainty. Allocate more independent draws before making small-effect claims. Compare continuation rankings and selected-policy effects on the same 50 anchors. Cluster by episode and aggregate draws within anchors.
- Smoke test four anchors including contact, startup and full history. Require 384 unique branch rows, eight shared candidate IDs per anchor, exactly one Flow continuation per branch, no replay failures and matching results after reordered execution. Test partial-block task success, strict radius equality, timeout, duplicate candidate, interrupted shard resume and M8 radius crossing. Compare forced direct execution against the unmodified flat evaluator with aligned RNG.
- For the geometry gate estimate S_geo−S_cmd−0.8(S_OM−S_cmd) and S_OM−S_geo with paired episode-clustered intervals side by side. Interpret only when the learned advantage itself is positive and practically meaningful. Evidence that geometry explains most of a gain can coexist with a smaller reliable learned advantage. Prespecify a practically relevant margin and allow an inconclusive outcome.

### Offline model exports

Use a copy of the source config with the same output_root and an options object mapping new model IDs to checkpoint paths. Run `python -m leom.collect_branches --stage predict --config <copy.json>`. Omit --limit to process every complete anchor. The exporter checks the original shard checksums, reference Hilbert and dH checkpoint hashes, then evaluates the saved window's final latent and the frozen candidate pool. It loads no simulator, source dataset or LeWM checkpoint. Immutable exports live under exports/<model_id>/<export_id>/<anchor_id>/ with their own completion manifests. The original cost heads remain fixed for comparison. New cost architectures require a separate adapter. Ground truth stays in the original costs/<cost_id>/actual.npz.

The smoke audit counts an action change when any common executed primitive action component differs by more than 1e-5 between paired M1 and M8. Exposure uses draws, while the inside-ε horizon table counts unique candidate slots. The one-hop ranking diagnostic uses predicted duration − 5 log(p) + 4 E[Hilbert], without minimum-distance penalties or retries. Serial runtime projections omit the optional hierarchical subset. For an additional 50 × 96 hierarchical continuations, add 4,800 times the measured average extra continuation cost, including replays. No estimate for these can be measured from Flow-only continuations.
