# Parallel LeOM work and PR scope

Snapshot of the four live GitHub heads and the PACE checkout on 17 December 2026. The review base for this branch is `fm-subgoal-proposer` at `49edbb4`. Comparing directly against `main` also includes 115 earlier commits.

| Branch | Tip | Relationship and work |
|---|---|---|
| main | `8064857` | Ancestor of all three research heads. |
| claude/project-thread-rkp112 | `276ee10` | Same head as PR 1. The reached-command distance correction is already in both later lines. |
| pr1-dh-fix | `b0fc680` | Shares code through `cf408b6` with the FM line, including controller swaps, dH experiments, direct gating, bank controls and audit runners. Its one unique commit adds 80 result paths and changes six CSVs. The two branches have different result snapshots. Keep their provenance separate. |
| fm-subgoal-proposer | `49edbb4` | Adds flow proposals, adaptation, SMDP controls and pillar experiments. The 15 commits after the local starting point `37e5da8` extend Cube Double and visual AntMaze, and archive additional results. |

PACE had the FM checkout at `37e5da8`, the same PR 1 and dH tips and an older main. Its branch heads contained no additional code. This comparison does not inventory untracked experiments in other people's workspaces.

## Results relevant to the next experiments

| Evaluation | Flat Flow M1 | Proposer | Hierarchical Hilbert | Hierarchical linear dH |
|---|---:|---:|---:|---:|
| [Visual AntMaze, five OGBench tasks](results/pillars/antmaze-medium/ogbench_5tasks.csv), budget 1,000 | 6.0% | 14.0% | 38.7% | 38.0% |
| [Visual AntMaze, H-JEPA grid d3](results/pillars/antmaze-medium/hjepa_d3_eval.csv), budget 350 | 67.3% | 16.0% | 28.0% | 35.3% |
| [Visual AntMaze, cross-episode](results/pillars/antmaze-medium/eval.csv), budget 600 | 58.0% | 27.0% | 61.5% | 60.0% |

The ordering reverses across the first two protocols. Goal distribution, budget and evaluation procedures differ. These rows cannot isolate which factor caused the reversal. The [OGBench runner](leom/eval_ogbench_tasks.py) leaves the [proposer](leom/planner.py) at its default execution horizon of two. The `k16` tag refers to the proposal checkpoint. Rerun the uniform-horizon control before attributing the full gain to model search.

[Cube Double](results/pillars/cube-double/eval.csv) already has 200-start evaluations. Flat Flow scored 24.0% and 15.5% at offsets 100 and 150. The goal-snap hierarchy scored 23.5% and 15.0%. These offset comparisons do not establish held-out compositional generalization. Reuse the parallel collector and evaluator before adding an explicit composition holdout.

## This branch

The local work adds split integrity, deterministic replay, paired PushT experiments and controls for search width, depth and calibration. Read [Stage 1](results/phase1/stage1/README.md), [Phase 2](results/phase2/README.md) and the [Phase 3 preflight](results/phase3/README.md) in sequence. The earlier research assessment and design are historical. Phase 3 contains CPU diagnostics and a proposed GPU matrix.

This branch carries compact results and the code to analyze the experiments. Large trace bundles, per-start exports and machine-specific manifests remain in the research workspace. Regeneration of the tables requires those artifacts. Set `PACE_HOST` to the SSH destination for the appropriate account when using the Phase 2 retrieval script.
