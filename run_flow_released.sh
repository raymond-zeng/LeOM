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
#SBATCH --output=logs/%x-%j.log

# End-to-end released-checkpoint pipeline for Flow Matching Subgoal Proposer +
# Option-Aligned Imagination Adaptation across PushT, Cube Single, and TwoRoom.
#
# Stages (each sized for 2h ICE backfill slots; override --mem=128G for cube_prep):
#   pusht_prep          encode + heads + subgoal(mlp & flow) on released lewm-pusht
#   pusht_option        option model + PR #1 d_H (chained hops, flow coverage)
#   pusht_eval_100      PushT off100 N=1000 zero-bank eval (pi, mlp vs flow, snap=0 & 8)
#   pusht_eval_150      PushT off150 N=1000 zero-bank eval (pi, mlp vs flow, snap=0 & 8)
#   pusht_aniso_train   PushT anisotropic swap (v_x^-=0.2) with --adapt-subgoal, mix-bank=0
#   pusht_aniso_eval    PushT anisotropic swap zero-bank eval (off50/100, N=500)
#
#   cube_prep           encode (5k eps) + heads + subgoal(mlp & flow) on released lewm-cube
#   cube_option         option model + PR #1 d_H on Cube Single
#   cube_eval           Cube Single eval (off50/100/150, budget=2H & H, N=100)
#
#   tworoom_prep        encode + heads + subgoal(mlp & flow) on released lewm-tworooms
#   tworoom_option      option model + PR #1 d_H on TwoRoom
#   tworoom_eval        TwoRoom budget=H eval (off50/75, N=500, mlp vs flow)
#   tworoom_aniso_train TwoRoom anisotropic swap (v_x^-=0.2) with --adapt-subgoal, mix-bank=0
#   tworoom_aniso_eval  TwoRoom anisotropic swap zero-bank eval (off75/B=100, N=500)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs latents runs/pusht runs/cube runs/tworoom

export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
export PYTHONUNBUFFERED=1

if command -v module >/dev/null 2>&1; then
  module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
fi
[ -f .venv/bin/activate ] && source .venv/bin/activate

STAGE="${1:-pusht_prep}"
SUBSTAGE="${2:-all}"
SEED="${SEED:-0}"
FLOW_STEPS="${FLOW_STEPS:-8}"
FLOW_TEMP="${FLOW_TEMP:-1.0}"

echo "=========================================="
echo "Flow Matching Subgoal Runner (STAGE=$STAGE, SEED=$SEED, steps=$FLOW_STEPS, temp=$FLOW_TEMP)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Date: $(date)"
echo "Node: $(hostname)"
command -v nvidia-smi >/dev/null 2>&1 && echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

PUSHT_CKPT="${PUSHT_CKPT:-quentinll/lewm-pusht}"
PUSHT_LAT="${PUSHT_LAT:-latents/pusht.pt}"
PUSHT_HEADS="runs/pusht/heads_s${SEED}.pt"
PUSHT_SUB_MLP="runs/pusht/subgoal_mlp_s${SEED}.pt"
PUSHT_SUB_FM="runs/pusht/subgoal_fm_s${SEED}.pt"
PUSHT_OPT="runs/pusht/option_fm_s${SEED}.pt"
PUSHT_OPT_ANISO="runs/pusht/option_aniso_fm_x0p2_s${SEED}.pt"
PUSHT_SUB_ANISO="runs/pusht/option_aniso_fm_x0p2_s${SEED}.subgoal.pt"

CUBE_CKPT="${CUBE_CKPT:-quentinll/lewm-cube}"
CUBE_LAT="${CUBE_LAT:-latents/cube.pt}"
CUBE_HEADS="runs/cube/heads_s${SEED}.pt"
CUBE_SUB_MLP="runs/cube/subgoal_mlp_s${SEED}.pt"
CUBE_SUB_FM="runs/cube/subgoal_fm_s${SEED}.pt"
CUBE_OPT="runs/cube/option_fm_s${SEED}.pt"

TWOROOM_CKPT="${TWOROOM_CKPT:-quentinll/lewm-tworooms}"
TWOROOM_LAT="${TWOROOM_LAT:-latents/tworoom.pt}"
TWOROOM_HEADS="runs/tworoom/heads_s${SEED}.pt"
TWOROOM_SUB_MLP="runs/tworoom/subgoal_mlp_s${SEED}.pt"
TWOROOM_SUB_FM="runs/tworoom/subgoal_fm_s${SEED}.pt"
TWOROOM_OPT="runs/tworoom/option_fm_s${SEED}.pt"
TWOROOM_OPT_ANISO="runs/tworoom/option_aniso_fm_x0p2_s${SEED}.pt"
TWOROOM_SUB_ANISO="runs/tworoom/option_aniso_fm_x0p2_s${SEED}.subgoal.pt"

export LEOM_RESULTS="${LEOM_RESULTS:-results/flow_subgoal}"
mkdir -p "$LEOM_RESULTS/pusht" "$LEOM_RESULTS/cube" "$LEOM_RESULTS/tworoom"

case "$STAGE" in

# ---------------------------------------------------------------------------
# PushT
# ---------------------------------------------------------------------------
pusht_prep)
  [ -f "$PUSHT_LAT" ] || python -m leom.encode --task pusht --lewm "$PUSHT_CKPT" --out "$PUSHT_LAT"
  python -m leom.train_heads --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --out "$PUSHT_HEADS" --seed "$SEED"
  python -m leom.train_subgoal --task pusht --latents "$PUSHT_LAT" \
    --kind mlp --steps 30000 --batch 1024 --out "$PUSHT_SUB_MLP" --seed "$SEED"
  python -m leom.train_subgoal --task pusht --latents "$PUSHT_LAT" \
    --kind flow --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --steps 30000 --batch 1024 --out "$PUSHT_SUB_FM" --seed "$SEED"
  ;;

pusht_option)
  python -m leom.train_option \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --subgoal "$PUSHT_SUB_FM" --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --chained-hops 25000 --chain-len 2 --plan-cost dH \
    --out "$PUSHT_OPT" --seed "$SEED"
  ;;

pusht_eval_100_mlp|pusht_eval_150_mlp)
  OFF="${STAGE#pusht_eval_}"; OFF="${OFF%_mlp}"
  BUD=$((2 * OFF))
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val
  )
  python -m leom.evaluate "${BASE[@]}" --method pi --tag "pi_off${OFF}_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$PUSHT_SUB_MLP" --snap 0 \
    --tag "mlp_proposer_off${OFF}_snap0_s${SEED}"
  for cost in hilbert dH; do
    python -m leom.evaluate "${BASE[@]}" \
      --method hier --option "$PUSHT_OPT" --cost "$cost" --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_MLP" --snap 0 --mix-bank 0.0 \
      --p-direct 0.8 --min-hop-dist 5.0 \
      --tag "mlp_${cost}_w4p0_off${OFF}_snap0_direct0p8_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" \
      --method hier --option "$PUSHT_OPT" --cost "$cost" --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_MLP" --snap 8 --mix-bank 0.0 \
      --p-direct 0.8 --min-hop-dist 5.0 \
      --tag "mlp_${cost}_w4p0_off${OFF}_snap8_direct0p8_s${SEED}"
  done
  ;;

pusht_eval_100_fm|pusht_eval_150_fm)
  OFF="${STAGE#pusht_eval_}"; OFF="${OFF%_fm}"
  BUD=$((2 * OFF))
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val
  )
  python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$PUSHT_SUB_FM" --snap 0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --tag "fm_proposer_off${OFF}_snap0_s${SEED}"
  for cost in hilbert dH; do
    python -m leom.evaluate "${BASE[@]}" \
      --method hier --option "$PUSHT_OPT" --cost "$cost" --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
      --p-direct 0.8 --min-hop-dist 5.0 \
      --tag "fm_${cost}_w4p0_off${OFF}_snap0_direct0p8_s${SEED}"
  done
  ;;

pusht_eval_150_fm_nogate)
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val
  )
  for cost in hilbert dH; do
    if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "$cost" ]; then
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$PUSHT_OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
        --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
        --p-direct 0.0 --min-hop-dist 5.0 \
        --tag "fm_${cost}_w4p0_off150_snap0_nogate_s${SEED}"
    fi
  done
  ;;

pusht_aniso_train)
  python -m leom.train_option \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --init "$PUSHT_OPT" --subgoal "$PUSHT_SUB_FM" --adapt-subgoal \
    --subgoal-out "$PUSHT_SUB_ANISO" \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --controller weak --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
    --chained-hops 25000 --chain-len 2 --plan-cost dH --mix-bank 0.0 \
    --out "$PUSHT_OPT_ANISO" --seed "$SEED"
  ;;

pusht_aniso_eval)
  for pair in "50:150" "100:300"; do
    OFF="${pair%%:*}"
    BUD="${pair##*:}"
    COMMON=(
      --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
      --goal-offset "$OFF" --budget "$BUD" --num-eval 500 --seed "$SEED" --eval-split val
      --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
      --snap 0 --mix-bank 0.0 --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
    )
    python -m leom.evaluate "${COMMON[@]}" --method pi \
      --tag "aniso_pi_off${OFF}_b${BUD}_s${SEED}"
    # Stale option + offline FM proposer
    python -m leom.evaluate "${COMMON[@]}" \
      --method hier --option "$PUSHT_OPT" --cost dH --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_FM" --p-direct 0.8 --min-hop-dist 5.0 \
      --tag "aniso_stale_fm_dh_off${OFF}_b${BUD}_s${SEED}"
    # Relearned option/dH + offline (unadapted) FM proposer
    python -m leom.evaluate "${COMMON[@]}" \
      --method hier --option "$PUSHT_OPT_ANISO" --cost dH --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_FM" --p-direct 0.8 --min-hop-dist 5.0 \
      --tag "aniso_relearned_fm_offline_dh_off${OFF}_b${BUD}_s${SEED}"
    # Relearned option/dH + imagination-adapted FM proposer (zero bank!)
    python -m leom.evaluate "${COMMON[@]}" \
      --method hier --option "$PUSHT_OPT_ANISO" --cost dH --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_ANISO" --p-direct 0.8 --min-hop-dist 5.0 \
      --tag "aniso_relearned_fm_adapted_dh_off${OFF}_b${BUD}_s${SEED}"
    # Adapted FM proposer alone
    python -m leom.evaluate "${COMMON[@]}" \
      --method proposer --subgoal "$PUSHT_SUB_ANISO" \
      --tag "aniso_fm_adapted_prop_off${OFF}_b${BUD}_s${SEED}"
  done
  ;;

# ---------------------------------------------------------------------------
# Cube Single
# ---------------------------------------------------------------------------
cube_prep)
  [ -f "$CUBE_LAT" ] || python -m leom.encode --task cube --lewm "$CUBE_CKPT" --out "$CUBE_LAT" --max-episodes 5000
  python -m leom.train_heads --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" \
    --out "$CUBE_HEADS" --seed "$SEED"
  python -m leom.train_subgoal --task cube --latents "$CUBE_LAT" \
    --kind mlp --steps 30000 --batch 1024 --out "$CUBE_SUB_MLP" --seed "$SEED"
  python -m leom.train_subgoal --task cube --latents "$CUBE_LAT" \
    --kind flow --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --steps 30000 --batch 1024 --out "$CUBE_SUB_FM" --seed "$SEED"
  ;;

cube_option)
  python -m leom.train_option \
    --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS" \
    --subgoal "$CUBE_SUB_FM" --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --chained-hops 25000 --chain-len 2 --plan-cost dH \
    --out "$CUBE_OPT" --seed "$SEED"
  ;;

cube_eval_2h|cube_eval_1h)
  mult=2
  [ "$STAGE" = "cube_eval_1h" ] && mult=1
  for off in 50 100 150; do
    bud=$((mult * off))
    BASE=(
      --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS"
      --goal-offset "$off" --budget "$bud" --num-eval 100 --seed "$SEED" --eval-split val
    )
    python -m leom.evaluate "${BASE[@]}" --method pi \
      --tag "cube_pi_off${off}_b${bud}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$CUBE_SUB_MLP" --snap 0 \
      --tag "cube_mlp_proposer_off${off}_b${bud}_snap0_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$CUBE_SUB_FM" --snap 0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
      --tag "cube_fm_proposer_off${off}_b${bud}_snap0_s${SEED}"
    for cost in hilbert dH; do
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$CUBE_OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$CUBE_SUB_MLP" --snap 0 --mix-bank 0.0 --p-direct 0.8 \
        --tag "cube_mlp_${cost}_w4p0_off${off}_b${bud}_snap0_direct0p8_s${SEED}"
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$CUBE_OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$CUBE_SUB_MLP" --snap 8 --mix-bank 0.0 --p-direct 0.8 \
        --tag "cube_mlp_${cost}_w4p0_off${off}_b${bud}_snap8_direct0p8_s${SEED}"
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$CUBE_OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$CUBE_SUB_FM" --snap 0 --mix-bank 0.0 \
        --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8 \
        --tag "cube_fm_${cost}_w4p0_off${off}_b${bud}_snap0_direct0p8_s${SEED}"
    done
  done
  ;;

# ---------------------------------------------------------------------------
# TwoRoom
# ---------------------------------------------------------------------------
tworoom_prep)
  [ -f "$TWOROOM_LAT" ] || python -m leom.encode --task tworoom --lewm "$TWOROOM_CKPT" --out "$TWOROOM_LAT"
  python -m leom.train_heads --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" \
    --out "$TWOROOM_HEADS" --seed "$SEED"
  python -m leom.train_subgoal --task tworoom --latents "$TWOROOM_LAT" \
    --kind mlp --steps 30000 --batch 1024 --out "$TWOROOM_SUB_MLP" --seed "$SEED"
  python -m leom.train_subgoal --task tworoom --latents "$TWOROOM_LAT" \
    --kind flow --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --steps 30000 --batch 1024 --out "$TWOROOM_SUB_FM" --seed "$SEED"
  ;;

tworoom_option)
  python -m leom.train_option \
    --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS" \
    --subgoal "$TWOROOM_SUB_FM" --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --chained-hops 25000 --chain-len 2 --plan-cost dH \
    --out "$TWOROOM_OPT" --seed "$SEED"
  ;;

tworoom_eval)
  for off in 50 75; do
    BASE=(
      --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS"
      --goal-offset "$off" --budget "$off" --num-eval 500 --seed "$SEED" --eval-split val
    )
    python -m leom.evaluate "${BASE[@]}" --method pi \
      --tag "tworoom_pi_off${off}_b${off}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$TWOROOM_SUB_MLP" --snap 0 \
      --tag "tworoom_mlp_prop_off${off}_b${off}_snap0_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$TWOROOM_SUB_FM" --snap 0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
      --tag "tworoom_fm_prop_off${off}_b${off}_snap0_s${SEED}"
    for cost in hilbert dH; do
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$TWOROOM_OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$TWOROOM_SUB_MLP" --snap 0 --mix-bank 0.0 --p-direct 0.8 \
        --tag "tworoom_mlp_${cost}_w4p0_off${off}_b${off}_snap0_s${SEED}"
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$TWOROOM_OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$TWOROOM_SUB_MLP" --snap 8 --mix-bank 0.0 --p-direct 0.8 \
        --tag "tworoom_mlp_${cost}_w4p0_off${off}_b${off}_snap8_s${SEED}"
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$TWOROOM_OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$TWOROOM_SUB_FM" --snap 0 --mix-bank 0.0 \
        --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8 \
        --tag "tworoom_fm_${cost}_w4p0_off${off}_b${off}_snap0_s${SEED}"
    done
  done
  ;;

tworoom_aniso_train)
  python -m leom.train_option \
    --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS" \
    --init "$TWOROOM_OPT" --subgoal "$TWOROOM_SUB_FM" --adapt-subgoal \
    --subgoal-out "$TWOROOM_SUB_ANISO" \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --controller weak --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
    --chained-hops 25000 --chain-len 2 --plan-cost dH --mix-bank 0.0 \
    --out "$TWOROOM_OPT_ANISO" --seed "$SEED"
  ;;

tworoom_aniso_eval)
  COMMON=(
    --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS"
    --goal-offset 75 --budget 100 --num-eval 500 --seed "$SEED" --eval-split val
    --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
    --snap 0 --mix-bank 0.0 --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
  )
  python -m leom.evaluate "${COMMON[@]}" --method pi \
    --tag "tworoom_aniso_pi_off75_b100_s${SEED}"
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier --option "$TWOROOM_OPT" --cost dH --w-dist 4 \
    --search learned --subgoal "$TWOROOM_SUB_FM" --p-direct 0.8 \
    --tag "tworoom_aniso_stale_fm_dh_off75_b100_s${SEED}"
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier --option "$TWOROOM_OPT_ANISO" --cost dH --w-dist 4 \
    --search learned --subgoal "$TWOROOM_SUB_FM" --p-direct 0.8 \
    --tag "tworoom_aniso_relearned_fm_offline_dh_off75_b100_s${SEED}"
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier --option "$TWOROOM_OPT_ANISO" --cost dH --w-dist 4 \
    --search learned --subgoal "$TWOROOM_SUB_ANISO" --p-direct 0.8 \
    --tag "tworoom_aniso_relearned_fm_adapted_dh_off75_b100_s${SEED}"
  python -m leom.evaluate "${COMMON[@]}" \
    --method proposer --subgoal "$TWOROOM_SUB_ANISO" \
    --tag "tworoom_aniso_fm_adapted_prop_off75_b100_s${SEED}"
  ;;

*)
  echo "Unknown STAGE=$STAGE"
  exit 1
  ;;
esac

echo "=========================================="
echo "Flow Matching Subgoal Runner ($STAGE) Completed!"
echo "Date: $(date)"
echo "=========================================="
