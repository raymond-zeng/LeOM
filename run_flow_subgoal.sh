#!/bin/bash
#SBATCH --job-name=fm-subgoal
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log

# Bank-free Flow Matching Subgoal Proposer + Imagination Adaptation runner.
# Stages (each sized for 2h backfill slots):
#   pusht_train        train PushT OT-CFM subgoal proposer (kind=flow)
#   pusht_eval_100     PushT off100 N=1000 zero-bank eval (proposer, hilbert, dH)
#   pusht_eval_150     PushT off150 N=1000 zero-bank eval (proposer, hilbert, dH)
#   pusht_aniso_train  PushT anisotropic swap (v_x^-=0.2) with --adapt-subgoal, mix-bank=0
#   pusht_aniso_eval   PushT anisotropic swap zero-bank eval (off50/100, N=500)
#   cube_train         train Cube Single OT-CFM subgoal proposer (kind=flow)
#   cube_eval          Cube Single zero-bank eval (off50/100/150, budget=2H & budget=H)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

if command -v module >/dev/null 2>&1; then
  module load python/3.12
  module load cuda/13.0
fi
[ -f .venv/bin/activate ] && source .venv/bin/activate

STAGE="${1:-pusht_train}"
SUBSTAGE="${2:-all}"
SEED="${SEED:-0}"
FLOW_STEPS="${FLOW_STEPS:-8}"
FLOW_TEMP="${FLOW_TEMP:-1.0}"

echo "=========================================="
echo "Flow Matching Subgoal Runner (STAGE=$STAGE, SUBSTAGE=$SUBSTAGE, SEED=$SEED, steps=$FLOW_STEPS, temp=$FLOW_TEMP)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Date: $(date)"
echo "Node: $(hostname)"
command -v nvidia-smi >/dev/null 2>&1 && echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

PUSHT_LEWM="runs/pusht_scratch/lewm"
PUSHT_LAT="latents/pusht_scratch.pt"
PUSHT_HEADS="runs/pusht_scratch/heads_s${SEED}.pt"
PUSHT_OPT="runs/pusht_scratch/option_pr1_s${SEED}.pt"
PUSHT_SUB_FM="runs/pusht_scratch/subgoal_fm_s${SEED}.pt"
PUSHT_OPT_ANISO="runs/pusht_scratch/option_aniso_fm_x0p2_s${SEED}.pt"
PUSHT_SUB_ANISO="runs/pusht_scratch/option_aniso_fm_x0p2_s${SEED}.subgoal.pt"

CUBE_CKPT="quentinll/lewm-cube"
CUBE_LAT="latents/cube.pt"
CUBE_HEADS="runs/cube/heads_s${SEED}.pt"
CUBE_OPT="runs/cube/option_pr1_s${SEED}.pt"
CUBE_SUB_FM="runs/cube/subgoal_fm_s${SEED}.pt"

export LEOM_RESULTS=results/flow_subgoal
mkdir -p results/flow_subgoal/pusht results/flow_subgoal/cube

case "$STAGE" in

pusht_train)
  python -m leom.train_subgoal \
    --task pusht --latents "$PUSHT_LAT" \
    --kind flow --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --steps 30000 --batch 1024 --out "$PUSHT_SUB_FM" --seed "$SEED"
  ;;

pusht_eval_100|pusht_eval_150)
  OFF="${STAGE#pusht_eval_}"
  BUD=$((2 * OFF))
  COMMON=(
    --task pusht --lewm "$PUSHT_LEWM" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val
    --subgoal "$PUSHT_SUB_FM" --snap 0 --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "p1" ] || [ "$SUBSTAGE" = "proposer" ]; then
    python -m leom.evaluate "${COMMON[@]}" --method proposer \
      --tag "fm_proposer_off${OFF}_snap0_s${SEED}"
  fi
  for cost in hilbert dH; do
    if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "$cost" ] || { [ "$SUBSTAGE" = "p1" ] && [ "$cost" = "hilbert" ]; }; then
      python -m leom.evaluate "${COMMON[@]}" \
        --method hier --option "$PUSHT_OPT" --cost "$cost" --w-dist 4 \
        --search learned --mix-bank 0.0 --p-direct 0.8 --min-hop-dist 5.0 \
        --tag "fm_${cost}_w4p0_off${OFF}_snap0_direct0p8_s${SEED}"
    fi
  done
  ;;

pusht_eval_150_nogate)
  COMMON=(
    --task pusht --lewm "$PUSHT_LEWM" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val
    --subgoal "$PUSHT_SUB_FM" --snap 0 --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
  )
  for cost in hilbert dH; do
    if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "$cost" ]; then
      python -m leom.evaluate "${COMMON[@]}" \
        --method hier --option "$PUSHT_OPT" --cost "$cost" --w-dist 4 \
        --search learned --mix-bank 0.0 --p-direct 0.0 --min-hop-dist 5.0 \
        --tag "fm_${cost}_w4p0_off150_snap0_nogate_s${SEED}"
    fi
  done
  ;;

pusht_aniso_train)
  python -m leom.train_option \
    --task pusht --lewm "$PUSHT_LEWM" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --init "$PUSHT_OPT" --subgoal "$PUSHT_SUB_FM" --adapt-subgoal \
    --subgoal-out "$PUSHT_SUB_ANISO" \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --controller weak --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
    --chained-hops 25000 --chain-len 2 --plan-cost dH --mix-bank 0.0 \
    --out "$PUSHT_OPT_ANISO" --seed "$SEED"
  ;;

pusht_aniso_eval)
  case "$SUBSTAGE" in
    all) PAIRS=("50:150" "100:300") ;;
    50)  PAIRS=("50:150") ;;
    100) PAIRS=("100:300") ;;
    *) echo "Unknown SUBSTAGE=$SUBSTAGE for pusht_aniso_eval"; exit 1 ;;
  esac
  for pair in "${PAIRS[@]}"; do
    OFF="${pair%%:*}"
    BUD="${pair##*:}"
    COMMON=(
      --task pusht --lewm "$PUSHT_LEWM" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
      --goal-offset "$OFF" --budget "$BUD" --num-eval 500 --seed "$SEED" --eval-split val
      --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
      --snap 0 --mix-bank 0.0 --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
    )
    # 1. Relearned option/dH with offline (unadapted) FM proposer
    python -m leom.evaluate "${COMMON[@]}" \
      --method hier --option "$PUSHT_OPT_ANISO" --cost dH --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_FM" --p-direct 0.8 --min-hop-dist 5.0 \
      --tag "aniso_fm_offline_dh_off${OFF}_b${BUD}_s${SEED}"
    # 2. Relearned option/dH + imagination-adapted FM proposer (zero bank!)
    python -m leom.evaluate "${COMMON[@]}" \
      --method hier --option "$PUSHT_OPT_ANISO" --cost dH --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_ANISO" --p-direct 0.8 --min-hop-dist 5.0 \
      --tag "aniso_fm_adapted_dh_off${OFF}_b${BUD}_s${SEED}"
    # 3. Adapted FM proposer alone (ablation without option scoring)
    python -m leom.evaluate "${COMMON[@]}" \
      --method proposer --subgoal "$PUSHT_SUB_ANISO" \
      --tag "aniso_fm_adapted_prop_off${OFF}_b${BUD}_s${SEED}"
  done
  ;;

cube_train)
  python -m leom.train_subgoal \
    --task cube --latents "$CUBE_LAT" \
    --kind flow --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --steps 30000 --batch 1024 --out "$CUBE_SUB_FM" --seed "$SEED"
  ;;

cube_eval)
  case "$SUBSTAGE" in
    all)    CUBE_OFFS=(50 100 150) ;;
    50_100) CUBE_OFFS=(50 100) ;;
    150)    CUBE_OFFS=(150) ;;
    50)     CUBE_OFFS=(50) ;;
    100)    CUBE_OFFS=(100) ;;
    *) echo "Unknown SUBSTAGE=$SUBSTAGE for cube_eval"; exit 1 ;;
  esac
  for off in "${CUBE_OFFS[@]}"; do
    for mult in 2 1; do
      bud=$((mult * off))
      COMMON=(
        --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS"
        --goal-offset "$off" --budget "$bud" --num-eval 100 --seed "$SEED" --eval-split val
        --subgoal "$CUBE_SUB_FM" --snap 0 --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
      )
      python -m leom.evaluate "${COMMON[@]}" --method proposer \
        --tag "cube_fm_proposer_off${off}_b${bud}_snap0_s${SEED}"
      for cost in hilbert dH; do
        python -m leom.evaluate "${COMMON[@]}" \
          --method hier --option "$CUBE_OPT" --cost "$cost" --w-dist 4 \
          --search learned --mix-bank 0.0 --p-direct 0.8 \
          --tag "cube_fm_${cost}_w4p0_off${off}_b${bud}_snap0_direct0p8_s${SEED}"
      done
    done
  done
  ;;

*)
  echo "Unknown STAGE=$STAGE"
  echo "Valid: pusht_train, pusht_eval_100, pusht_eval_150, pusht_eval_150_nogate, pusht_aniso_train, pusht_aniso_eval, cube_train, cube_eval"
  exit 1
  ;;
esac

echo "=========================================="
echo "Flow Matching Subgoal Runner ($STAGE) Completed!"
echo "Date: $(date)"
echo "=========================================="
