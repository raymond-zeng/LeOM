#!/usr/bin/env bash
# Submit one pillar experiment at a time on ICE with Slurm dependencies.
#
# Usage:
#   ./submit_pillars_ice.sh exp1   # Finisher-free FlowActionHead (train + eval)
#   ./submit_pillars_ice.sh exp2   # Re-adapt O to FlowActionHead in frozen LeWM (T=8)
#   ./submit_pillars_ice.sh exp3   # Pillar 1: T=16 FlowOptionModel + compositional chained O
#   ./submit_pillars_ice.sh exp4   # Pillar 2B: Residual d_H + future-goal SMDP-TD (nominal + aniso)
#   ./submit_pillars_ice.sh exp5   # Pillar 3: Cross-episode stitched proposer (independent)

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

EXP="${1:?usage: $0 <exp1|exp2|exp3|exp4|exp5>}"

sub() {
  local name="$1"; shift
  local extra=()
  while [[ $# -gt 0 && "$1" == -* ]]; do
    extra+=("$1"); shift
  done
  local stage="$1"
  local jid
  jid=$(sbatch --parsable --job-name="$name" "${extra[@]}" run_pillars.sh "$stage")
  echo "  submitted $name ($stage) -> job $jid" >&2
  echo "$jid"
}

case "$EXP" in
  exp1)
    echo "=== Exp 1: Finisher-Free Multimodal FlowActionHead ==="
    j=$(sub p-e1-train --time=02:00:00 exp1_train_flow_pi)
    sub p-e1-pi100 --dependency=afterok:$j --time=01:30:00 exp1_eval_pi_100 >/dev/null
    sub p-e1-pi150 --dependency=afterok:$j --time=02:00:00 exp1_eval_pi_150 >/dev/null
    sub p-e1-stale --dependency=afterok:$j --time=02:00:00 exp1_eval_hier_stale_150 >/dev/null
    ;;
  exp2)
    echo "=== Exp 2: Pillar 2A — Re-adapt O to FlowActionHead in Frozen LeWM ==="
    j=$(sub p-e2-opt --time=03:00:00 exp2_adapt_om_flow_pi)
    sub p-e2-ev100 --dependency=afterok:$j --time=02:00:00 exp2_eval_100 >/dev/null
    sub p-e2-ev150 --dependency=afterok:$j --time=02:00:00 exp2_eval_150 >/dev/null
    ;;
  exp2b)
    echo "=== Exp 2b: Finisher Ablation (goal_snap M=1 + trace vs + HomingFinisher) ==="
    sub p-e2b-m1   --time=01:30:00 exp2b_gsnap_m1_150 >/dev/null
    sub p-e2b-odom --time=01:30:00 exp2b_gsnap_m1_odom_150 >/dev/null
    ;;
  exp3)
    echo "=== Exp 3: Pillar 1 — T=16 FlowOptionModel + Chained O ==="
    j1=$(sub p-e3-sg16 --time=02:00:00 exp3_subgoal_k16)
    j2=$(sub p-e3-fom  --dependency=afterok:$j1 --time=04:00:00 exp3_train_flow_om_T16)
    sub p-e3-ev100 --dependency=afterok:$j2 --time=02:00:00 exp3_eval_100 >/dev/null
    sub p-e3-ev150 --dependency=afterok:$j2 --time=02:00:00 exp3_eval_150 >/dev/null
    ;;
  exp4)
    echo "=== Exp 4: Pillar 2B — Residual d_H + Trajectory-Future SMDP-TD ==="
    j1=$(sub p-e4-nom  --time=03:00:00 exp4_train_res_dH)
    sub p-e4-evnom --dependency=afterok:$j1 --time=02:00:00 exp4_eval_res_dH_150 >/dev/null
    j2=$(sub p-e4-ani  --dependency=afterok:$j1 --time=02:30:00 exp4_train_res_dH_aniso)
    sub p-e4-evani --dependency=afterok:$j2 --time=02:00:00 exp4_eval_res_dH_aniso >/dev/null
    ;;
  exp5)
    echo "=== Exp 5: Pillar 3 — Cross-Episode Stitched Proposer ==="
    j=$(sub p-e5-sg --time=02:00:00 exp5_train_cross_subgoal)
    sub p-e5-ev --dependency=afterok:$j --time=02:00:00 exp5_eval_cross_pusht >/dev/null
    ;;
  cd_smoke)
    echo "=== Cube-Double Smoke Test (collect + train_lowlevel + encode + heads + eval) ==="
    sub cd-smoke --cpus-per-task=4 --time=00:20:00 cd_smoke >/dev/null
    ;;
  cd_prep)
    echo "=== Cube-Double Prep (collect 5000 eps -> fine-tune LeWM -> encode) ==="
    j1=$(sub cd-col  --cpus-per-task=8 --mem=64G --time=04:00:00 cd_collect)
    j2=$(sub cd-lewm --dependency=afterok:$j1 --cpus-per-task=6 --mem=64G --time=04:00:00 cd_lewm)
    sub cd-enc --dependency=afterok:$j2 --cpus-per-task=4 --mem=64G --time=02:00:00 cd_encode >/dev/null
    ;;
  cd_train_eval)
    echo "=== Cube-Double Encode -> Train (FlowActionHead, Subgoal k16, FlowOM T16) -> Eval ==="
    j0=$(sub cd-enc   --cpus-per-task=4 --mem=64G --time=02:00:00 cd_encode)
    j1=$(sub cd-head  --dependency=afterok:$j0 --time=02:00:00 cd_heads_flow)
    j2=$(sub cd-sg16  --dependency=afterok:$j0 --time=02:00:00 cd_subgoal_k16)
    j3=$(sub cd-fom   --dependency=afterok:$j1:$j2 --time=04:00:00 cd_flow_om_T16)
    sub cd-ev-base --dependency=afterok:$j1:$j2 --mem=64G --time=02:00:00 cd_eval_baselines >/dev/null
    sub cd-ev-cem  --dependency=afterok:$j0     --mem=64G --time=02:00:00 cd_eval_cem >/dev/null
    sub cd-ev-hier --dependency=afterok:$j3     --gres=gpu:l40s:1 --mem=64G --time=02:00:00 cd_eval_hier >/dev/null
    ;;
  cd_diag)
    echo "=== Cube-Double Zero-Retrain Diagnostic (no-gsnap + eps=5.0 + per-cube probe R2) ==="
    sub cd-diag    --mem=64G --time=00:30:00 cd_diagnose >/dev/null
    sub cd-ev-nogs --gres=gpu:l40s:1 --mem=64G --time=01:30:00 cd_eval_hier_nogsnap >/dev/null
    ;;
  cd_lewm_resume)
    echo "=== Cube-Double Resume LeWM (4 epochs total on L40S) ==="
    sub cd-lewm-r  --gres=gpu:l40s:1 --cpus-per-task=6 --mem=64G --time=04:00:00 --export=ALL,CD_LEWM_EPOCHS=4 cd_lewm >/dev/null
    ;;
  cd_lewm_idm)
    echo "=== Cube-Double LeWM Fine-Tune with --arm idm (3 epochs on L40S) ==="
    sub cd-lewm-i  --gres=gpu:l40s:1 --cpus-per-task=6 --mem=64G --time=04:00:00 --export=ALL,CD_LEWM_EPOCHS=3 cd_lewm_idm >/dev/null
    ;;
  am_smoke)
    echo "=== Visual AntMaze-Medium Smoke Test (fetch + visual parity + train + encode + heads + eval) ==="
    sub am-smoke --cpus-per-task=4 --mem=32G --time=00:20:00 am_smoke >/dev/null
    ;;
  am_prep)
    echo "=== Visual AntMaze-Medium Prep (fetch official OGBench -> LeWM 4ep L40S -> encode -> diagnose) ==="
    j1=$(sub am-fetch --cpus-per-task=4 --mem=64G --time=00:45:00 am_fetch)
    j2=$(sub am-lewm  --dependency=afterok:$j1 --gres=gpu:l40s:1 --cpus-per-task=6 --mem=64G --time=04:00:00 am_lewm)
    j3=$(sub am-enc   --dependency=afterok:$j2 --cpus-per-task=4 --mem=64G --time=02:00:00 am_encode)
    sub am-diag       --dependency=afterok:$j3 --mem=64G --time=00:30:00 am_diagnose >/dev/null
    ;;
  am_train_eval)
    echo "=== Visual AntMaze-Medium Stage 2 Train + Eval ==="
    j1=$(sub am-head --time=02:00:00 am_heads_flow)
    j2=$(sub am-sg16 --time=02:00:00 am_subgoal_k16)
    j3=$(sub am-fom  --dependency=afterok:$j1:$j2 --time=04:00:00 am_flow_om_T16)
    sub am-ev-base   --dependency=afterok:$j1:$j2 --mem=64G --time=02:00:00 am_eval_baselines >/dev/null
    sub am-ev-cem    --mem=64G --time=02:00:00 am_eval_cem >/dev/null
    sub am-ev-hier   --dependency=afterok:$j3     --gres=gpu:l40s:1 --mem=64G --time=02:00:00 am_eval_hier >/dev/null
    ;;
  am_followup)
    echo "=== Visual AntMaze-Medium Follow-up (--goal-snap + dH_linear + --cross-episode) ==="
    sub am-ev-fup --gres=gpu:l40s:1 --mem=64G --time=01:30:00 am_eval_followup >/dev/null
    ;;
  am_ogbench5)
    echo "=== Visual AntMaze-Medium Official OGBench 5-Task Eval (30 eps x 5 tasks = 150 eps) ==="
    sub am-ogb5 --gres=gpu:l40s:1 --mem=64G --time=01:00:00 am_eval_ogbench5 >/dev/null
    ;;
  am_hjepa_d3)
    echo "=== Visual AntMaze-Medium H-JEPA Exact 50-Ep x 3-Seed Eval (expert_grid_d3_n50.pt, b=350) ==="
    sub am-hjepa --gres=gpu:l40s:1 --mem=64G --time=01:00:00 am_eval_hjepa_d3 >/dev/null
    ;;
  *)
    echo "Unknown experiment: $EXP (expected exp1..exp5, cd_*, am_smoke, am_prep, am_train_eval)" >&2
    exit 1
    ;;
esac
