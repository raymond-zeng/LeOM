# PACE PushT preflight

Workspace `~/scratch/LeOM/branch_smoke_01` on ICE. Dataset revision was pinned using the SHA-256 of Lance manifest 18446744073709551614.manifest, c016bf98edd580bd967ceacd4f35fb98abbb150abfaf65457b7e9652dc178f4e.

- Job 7792913 checked the raw reader, cache and all twelve archived start arrays. See split-audit.json. These checks establish membership and pairing, without certifying historical checkpoint training exposure.
- Job 7793030 measured four reset discrepancies with the released LeWM on CPU, using four distinct seed-zero off150 episodes. See reset-probe.jsonl.
- Job 7793541 repeated those observations and shifted the initial pusher position back by the recorded velocity times the simulator timestep before applying the dataset setter. See reset-control.jsonl. The compensated positions match the source positions. Differences in rendering, compression and other latent inputs remain possible. This diagnostic does not measure the causal effect on eventual task success or calibration.

The reset probes are distinct from the four contact-stratified branch anchors. They do not enter the M8 firing statistics.

## Replication jobs

The archived Flow policy, original regression-policy option checkpoint and adapted Flow option checkpoint were absent from this scratch tree. Replacement training uses the run_pillars.sh and run_flow_released.sh recipes in scripts/pace_replication.sh, writing only to the isolated workspace. This is a new replication with the current code. No checkpoint identity with the historical runs is asserted.

The first GPU allocation failed on unsupported Tesla V100 devices. CUDA 13 replacement jobs are 7794152 (Flow controller then adapted T8), 7794153 (baseline T8) and 7794154 (dependent smoke). The smoke job uses configs/branches/pusht-replica.json and writes branch-audit.json under the isolated workspace only after the collection stages complete. No 200-anchor job was submitted.

## Four-anchor GPU result

All three replacement jobs completed. Training and adaptation took 22m07s on the Flow path and 28m07s on the baseline path, running concurrently. Job 7794154 completed capture, verification, execution and audit in 5m41s on an A100. See [branch-audit.json](branch-audit.json), [run.json](run.json) and [anchors.jsonl](anchors.jsonl). The raw shards remain in results/branches/pusht-replica inside the PACE staging workspace.

**Keep M8 at radius 12 for FM commands.** It fired on 83/112 paired FM branches (74.1%), including 59/88 outside the arrival radius (67.0%) and 51/80 starting at distance ≥12 (63.8%). All 83 had at least one paired raw-action component differ by >1e-5 over their common prefix. The test detects numeric differences and does not prove a meaningful policy improvement. Direct commands had no exposure (0/16). Only 24/83 fired branches were one-block FM hops starting inside ε. Of 28 unique FM slots, 6 started inside ε (2/3 at k=1, 3/4 at k=2, 1/3 at k=3 and none at k=4–8).

| Episode | Anchor step | Contact in last block | Ranking reversals among 21 FM pairs | Top changed |
|---|---:|---|---:|---|
| 13140 | 0 | no prior block | 1 | no |
| 6469 | 5 | no | 1 | no |
| 7484 | 35 | yes | 11 | yes |
| 5121 | 25 | yes | 1 | no |

All reference physics errors were zero and exact RGB gates passed. Maximum absolute batch-vs-single encoder discrepancy was 0.000913. The four-anchor signal is concentrated in episode 7484. This supports retaining contact stratification. Four selected anchors cannot identify a winning model.

Measured serial collection time averaged 45.66 s/anchor, ranging from 30.89 to 59.75 s. The 200-anchor linear projection is 2.54 A100 hours and 571 MB for published shards alone. Neither figure includes cohort selection, staging, independent verification, or 4,800 optional hierarchical continuations. A planning estimate of four 50-anchor shards leaves room for measured base collection under two-hour allocations. Benchmark hierarchical continuations separately before assigning wall time. The current CLI remains smoke-only.
