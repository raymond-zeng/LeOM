#!/bin/bash
#SBATCH --job-name=paper-ctl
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

# High-leverage paper controls & nogate / CEM baselines (Steps 1-3).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs runs/pusht runs/cube runs/tworoom

export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
export PYTHONUNBUFFERED=1

if command -v module >/dev/null 2>&1; then
  module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
fi
[ -f .venv/bin/activate ] && source .venv/bin/activate

STAGE="${1:?Usage: $0 <stage>}"
SUBSTAGE="${2:-all}"
SEED="${SEED:-0}"
FLOW_STEPS="${FLOW_STEPS:-8}"
FLOW_TEMP="${FLOW_TEMP:-1.0}"
GUIDE_EVERY="${GUIDE_EVERY:-2}"

PUSHT_CKPT="${PUSHT_CKPT:-quentinll/lewm-pusht}"
PUSHT_LAT="${PUSHT_LAT:-latents/pusht.pt}"
PUSHT_HEADS="runs/pusht/heads_s${SEED}.pt"
PUSHT_SUB_FM="runs/pusht/subgoal_fm_s${SEED}.pt"
PUSHT_OPT_QRL="runs/pusht/option_pr1_s${SEED}.pt"
PUSHT_OPT_ANISO_QRL="runs/pusht/option_aniso_pr1_x0p2_s${SEED}.pt"
PUSHT_OPT_SMDP="runs/pusht/option_fm_smdp_s${SEED}.pt"
PUSHT_OPT_ANISO_SMDP="runs/pusht/option_aniso_fm_smdp_x0p2_s${SEED}.pt"
PUSHT_OPT_ENS4="runs/pusht/option_ens4_pr1_s${SEED}.pt"
PUSHT_ODOM="runs/pusht/odom_s${SEED}.pt"

CUBE_CKPT="${CUBE_CKPT:-quentinll/lewm-cube}"
CUBE_LAT="${CUBE_LAT:-latents/cube.pt}"
CUBE_HEADS="runs/cube/heads_s${SEED}.pt"
CUBE_SUB_FM="runs/cube/subgoal_fm_s${SEED}.pt"
CUBE_OPT_QRL="runs/cube/option_pr1_s${SEED}.pt"
CUBE_OPT_CEM="runs/cube/option_cem_smdp_s${SEED}.pt"

TWOROOM_CKPT="${TWOROOM_CKPT:-quentinll/lewm-tworooms}"
TWOROOM_LAT="${TWOROOM_LAT:-latents/tworoom.pt}"
TWOROOM_HEADS="runs/tworoom/heads_s${SEED}.pt"
TWOROOM_SUB_FM="runs/tworoom/subgoal_fm_s${SEED}.pt"
TWOROOM_OPT_BC="runs/tworoom/option_pr1_s${SEED}.pt"
TWOROOM_OPT_CEM="runs/tworoom/option_cem_smdp_s${SEED}.pt"

export LEOM_RESULTS="${LEOM_RESULTS:-results/paper_controls}"
mkdir -p "$LEOM_RESULTS/pusht" "$LEOM_RESULTS/cube" "$LEOM_RESULTS/tworoom"

case "$STAGE" in
pusht_subgoal_fm)
  python -m leom.train_subgoal --task pusht --latents "$PUSHT_LAT" \
    --kind flow --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --steps 30000 --batch 1024 --out "$PUSHT_SUB_FM" --seed "$SEED"
  ;;

step1_hilbert)
  OPT_HI="${PUSHT_OPT_ANISO_QRL}"
  [ -f "$OPT_HI" ] || OPT_HI="$PUSHT_OPT_ANISO_SMDP"
  python -m leom.evaluate \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --method hier --option "$OPT_HI" --cost hilbert --w-dist 4 \
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --p-direct 0.8 --min-hop-dist 5.0 \
    --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
    --goal-offset 100 --budget 300 --num-eval 500 --seed "$SEED" --eval-split val \
    --tag "step1_relearned_fm_hilbert_off100_b300_s${SEED}"
  ;;

step1_stale_smdp)
  python -m leom.evaluate \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --method hier --option "$PUSHT_OPT_SMDP" --cost dH_linear --w-dist 4 \
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --p-direct 0.8 --min-hop-dist 5.0 \
    --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
    --goal-offset 100 --budget 300 --num-eval 500 --seed "$SEED" --eval-split val \
    --tag "step1_stale_smdp_dHlin_off100_b300_s${SEED}"
  ;;

step1_aniso_smdp)
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --option "$PUSHT_OPT_ANISO_SMDP" --cost dH_linear --w-dist 4
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --min-hop-dist 5.0
    --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
    --goal-offset 100 --budget 300 --num-eval 500 --seed "$SEED" --eval-split val
  )
  python -m leom.evaluate "${BASE[@]}" --p-direct 0.0 \
    --tag "step1_aniso_smdp_dHlin_nogate_off100_b300_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" --p-direct 0.8 \
    --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
    --tag "step1_aniso_smdp_dHlin_g0p5_direct0p8_off100_b300_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" --p-direct 0.0 \
    --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
    --tag "step1_aniso_smdp_dHlin_g0p5_nogate_off100_b300_s${SEED}"
  ;;

step1_clean_wkfb|step1_clean_nofb)
  FB_ARGS=()
  MODE="wkfb"
  if [ "$STAGE" = "step1_clean_nofb" ]; then
    FB_ARGS=(--no-fallback)
    MODE="nofb"
  fi
  OPT_HI="${PUSHT_OPT_ANISO_QRL}"
  [ -f "$OPT_HI" ] || OPT_HI="$PUSHT_OPT_ANISO_SMDP"
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --w-dist 4
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --min-hop-dist 5.0
    --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
    --goal-offset 100 --budget 300 --num-eval 500 --seed "$SEED" --eval-split val
    "${FB_ARGS[@]}"
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "base" ]; then
    python -m leom.evaluate "${BASE[@]}" --option "$OPT_HI" --cost hilbert --p-direct 0.8 \
      --tag "step1_clean_${MODE}_relearned_fm_hilbert_off100_b300_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_SMDP" --cost dH_linear --p-direct 0.8 \
      --tag "step1_clean_${MODE}_stale_smdp_dHlin_off100_b300_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "smdp" ]; then
    python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_SMDP" --cost dH_linear --p-direct 0.8 \
      --tag "step1_clean_${MODE}_aniso_smdp_dHlin_direct0p8_off100_b300_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_SMDP" --cost dH_linear --p-direct 0.0 \
      --tag "step1_clean_${MODE}_aniso_smdp_dHlin_nogate_off100_b300_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "guided" ]; then
    python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_SMDP" --cost dH_linear --p-direct 0.8 \
      --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
      --tag "step1_clean_${MODE}_aniso_smdp_dHlin_g0p5_direct0p8_off100_b300_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_SMDP" --cost dH_linear --p-direct 0.0 \
      --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
      --tag "step1_clean_${MODE}_aniso_smdp_dHlin_g0p5_nogate_off100_b300_s${SEED}"
  fi
  ;;

step1_dh_scale)
  PYTHONPATH=. python scripts/diag_dh_scale.py --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" --seed "$SEED" \
    --option "qrl=$PUSHT_OPT_QRL" --option "smdp=$PUSHT_OPT_SMDP" \
    --option "aniso_smdp=$PUSHT_OPT_ANISO_SMDP" \
    --out "$LEOM_RESULTS/pusht/dh_scale_s${SEED}.json"
  for wd in 0.5 1.0; do
    wd_tag="wd${wd/./p}"
    python -m leom.evaluate \
      --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
      --method hier --option "$PUSHT_OPT_ANISO_SMDP" --cost dH_linear --w-dist "$wd" \
      --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8 --min-hop-dist 5.0 \
      --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
      --goal-offset 100 --budget 300 --num-eval 500 --seed "$SEED" --eval-split val \
      --no-fallback --tag "step1_clean_nofb_aniso_smdp_dHlin_${wd_tag}_direct0p8_off100_b300_s${SEED}"
  done
  ;;

step2_nogate_hilbert)
  python -m leom.evaluate \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4 \
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "step2_rel_fm_hilbert_nogate_off150_s${SEED}"
  ;;

step2_nogate_dh)
  python -m leom.evaluate \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --method hier --option "$PUSHT_OPT_QRL" --cost dH --w-dist 4 \
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "step2_rel_fm_dH_nogate_off150_s${SEED}"
  ;;

step2_nogate_smdp)
  python -m leom.evaluate \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --method hier --option "$PUSHT_OPT_SMDP" --cost dH_linear --w-dist 4 \
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "step2_rel_smdp_dHlin_nogate_off150_s${SEED}"
  ;;

step2_gate_p095)
  for pair in "50:100" "150:300"; do
    OFF="${pair%%:*}"; BUD="${pair##*:}"
    python -m leom.evaluate \
      --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
      --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
      --p-direct 0.95 --min-hop-dist 5.0 \
      --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed 1 --eval-split val \
      --tag "step2_rel_fm_hilbert_p095_off${OFF}_s1"
  done
  ;;

step3_cem_tworoom)
  for off in 50 75; do
    python -m leom.evaluate \
      --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS" \
      --method cem --cost l2 --cem-horizon 5 \
      --goal-offset "$off" --budget "$off" --num-eval 500 --seed "$SEED" --eval-split val \
      --tag "step3_cem_l2_h5_off${off}_b${off}_s${SEED}"
  done
  ;;

step3_cem_cube)
  python -m leom.evaluate \
    --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS" \
    --method cem --cost l2 --cem-horizon 5 \
    --goal-offset 150 --budget 150 --num-eval 100 --seed "$SEED" --eval-split val \
    --tag "step3_cem_l2_h5_off150_b150_s${SEED}"
  ;;

step3_cross_cube)
  for BUD in 150 250; do
    if [ "$SUBSTAGE" != "all" ] && [ "$SUBSTAGE" != "$BUD" ]; then
      continue
    fi
    BASE=(
      --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS"
      --cross-episode --budget "$BUD" --num-eval 100 --seed "$SEED" --eval-split val
    )
    python -m leom.evaluate "${BASE[@]}" --method pi --tag "cross_cube_pi_b${BUD}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$CUBE_SUB_FM" --snap 0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
      --tag "cross_cube_fm_prop_snap0_b${BUD}_s${SEED}"
    for cost in hilbert dH; do
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$CUBE_OPT_QRL" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$CUBE_SUB_FM" --snap 0 --mix-bank 0.0 \
        --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8 \
        --tag "cross_cube_fm_${cost}_snap0_direct0p8_b${BUD}_s${SEED}"
    done
  done
  ;;

step3_cross_pusht)
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --cross-episode --budget 300 --num-eval 500 --seed "$SEED" --eval-split val
  )
  python -m leom.evaluate "${BASE[@]}" --method pi --tag "cross_pusht_pi_b300_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$PUSHT_SUB_FM" --snap 0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --tag "cross_pusht_fm_prop_snap0_b300_s${SEED}"
  for cost in hilbert dH; do
    python -m leom.evaluate "${BASE[@]}" \
      --method hier --option "$PUSHT_OPT_QRL" --cost "$cost" --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0 \
      --tag "cross_pusht_fm_${cost}_snap0_nogate_b300_s${SEED}"
  done
  ;;

tworoom_subgoal_fm)
  python -m leom.train_subgoal --task tworoom --latents "$TWOROOM_LAT" \
    --kind flow --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --steps 30000 --batch 1024 --out "$TWOROOM_SUB_FM" --seed "$SEED"
  ;;

tworoom_cem_opt_train)
  python -m leom.train_option \
    --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS" \
    --init "$TWOROOM_OPT_BC" --subgoal "$TWOROOM_SUB_FM" \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --controller cem --cem-horizon 4 --cem-samples 32 --cem-iters 2 \
    --pool 20000 --rounds 5 --steps 2000 --chained-hops 5000 --chain-len 2 \
    --dH-loss smdp_td --dH-expectile 0.85 --dH-gamma 0.99 --plan-cost dH --mix-bank 0.0 \
    --out "$TWOROOM_OPT_CEM" --seed "$SEED"
  ;;

tworoom_cem_swap_eval)
  for off in 50 75; do
    if [ "$SUBSTAGE" != "all" ] && [ "$SUBSTAGE" != "$off" ]; then
      continue
    fi
    BASE=(
      --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS"
      --controller cem --cem-horizon 4 --cem-samples 32 --cem-iters 2
      --goal-offset "$off" --budget "$off" --num-eval 500 --seed "$SEED" --eval-split val
    )
    python -m leom.evaluate "${BASE[@]}" --method pi \
      --tag "cem_swap_2r_flat_off${off}_b${off}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$TWOROOM_SUB_FM" --snap 0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
      --tag "cem_swap_2r_fm_prop_off${off}_b${off}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" \
      --method hier --option "$TWOROOM_OPT_BC" --cost dH --w-dist 4 \
      --search learned --subgoal "$TWOROOM_SUB_FM" --snap 0 --mix-bank 0.0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8 \
      --tag "cem_swap_2r_stale_bc_dH_off${off}_b${off}_s${SEED}"
    for cost in hilbert dH_linear; do
      python -m leom.evaluate "${BASE[@]}" \
        --method hier --option "$TWOROOM_OPT_CEM" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$TWOROOM_SUB_FM" --snap 0 --mix-bank 0.0 \
        --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8 \
        --tag "cem_swap_2r_adapted_${cost}_off${off}_b${off}_s${SEED}"
    done
  done
  ;;

cube_cem_opt_train)
  python -m leom.train_option \
    --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS" \
    --init "$CUBE_OPT_QRL" --subgoal "$CUBE_SUB_FM" \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --controller cem --cem-horizon 4 --cem-samples 32 --cem-iters 2 \
    --pool 20000 --rounds 5 --steps 2000 --chained-hops 5000 --chain-len 2 \
    --dH-loss smdp_td --dH-expectile 0.85 --dH-gamma 0.99 --plan-cost dH --mix-bank 0.0 \
    --out "$CUBE_OPT_CEM" --seed "$SEED"
  ;;

cube_cem_swap_eval)
  BASE=(
    --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS"
    --controller cem --cem-horizon 4 --cem-samples 32 --cem-iters 2
    --goal-offset 150 --budget 150 --num-eval 100 --seed "$SEED" --eval-split val
  )
  python -m leom.evaluate "${BASE[@]}" --method pi \
    --tag "cem_swap_cube_flat_off150_b150_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" --method proposer --subgoal "$CUBE_SUB_FM" --snap 0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --tag "cem_swap_cube_fm_prop_off150_b150_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" \
    --method hier --option "$CUBE_OPT_QRL" --cost dH --w-dist 4 \
    --search learned --subgoal "$CUBE_SUB_FM" --snap 0 --mix-bank 0.0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8 \
    --tag "cem_swap_cube_stale_bc_dH_off150_b150_s${SEED}"
  for cost in hilbert dH_linear; do
    python -m leom.evaluate "${BASE[@]}" \
      --method hier --option "$CUBE_OPT_CEM" --cost "$cost" --w-dist 4 \
      --search learned --subgoal "$CUBE_SUB_FM" --snap 0 --mix-bank 0.0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8 \
      --tag "cem_swap_cube_adapted_${cost}_off150_b150_s${SEED}"
  done
  ;;

beam_pusht_150)
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4
    --search beam --beam-width 16 --beam-branch 16 --n-hops 4
    --subgoal "$PUSHT_SUB_FM" --snap 0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "nobank" ]; then
    python -m leom.evaluate "${BASE[@]}" --mix-bank 0.0 \
      --tag "beam_rel_fm_hilbert_w16_b16_k4_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "commit" ]; then
    python -m leom.evaluate "${BASE[@]}" --mix-bank 0.0 --commit \
      --tag "beam_rel_fm_hilbert_w16_b16_k4_commit_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "stitch" ]; then
    python -m leom.evaluate "${BASE[@]}" --mix-bank 0.5 --local-bank-k 128 \
      --tag "beam_rel_fm_hilbert_w16_b16_k4_mix0p5_nogate_off150_s${SEED}"
  fi
  ;;

beam_cross_pusht)
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --cross-episode --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4
    --search beam --beam-width 16 --beam-branch 16 --n-hops 5
    --subgoal "$PUSHT_SUB_FM" --snap 0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --budget 300 --num-eval 500 --seed "$SEED" --eval-split val
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "nobank" ]; then
    python -m leom.evaluate "${BASE[@]}" --mix-bank 0.0 \
      --tag "beam_cross_pusht_hilbert_w16_b16_k5_nogate_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "mix0p5" ]; then
    python -m leom.evaluate "${BASE[@]}" --mix-bank 0.5 --local-bank-k 128 \
      --tag "beam_cross_pusht_hilbert_w16_b16_k5_mix0p5_nogate_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "mix0p8" ]; then
    python -m leom.evaluate "${BASE[@]}" --mix-bank 0.8 --local-bank-k 128 \
      --tag "beam_cross_pusht_hilbert_w16_b16_k5_mix0p8_nogate_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "commit" ]; then
    python -m leom.evaluate "${BASE[@]}" --mix-bank 0.5 --local-bank-k 128 --commit \
      --tag "beam_cross_pusht_hilbert_w16_b16_k5_mix0p5_commit_nogate_s${SEED}"
  fi
  ;;

beam_pusht_scratch_150)
  BASE=(
    --task pusht --lewm "runs/pusht_scratch/lewm" --latents "latents/pusht_scratch.pt"
    --heads "runs/pusht_scratch/heads_s${SEED}.pt"
    --method hier --option "runs/pusht_scratch/option_pr1_s${SEED}.pt" --cost hilbert --w-dist 4
    --search beam --beam-width 16 --beam-branch 16 --n-hops 4
    --subgoal "runs/pusht_scratch/subgoal_fm_s${SEED}.pt" --snap 0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val
  )
  python -m leom.evaluate "${BASE[@]}" --mix-bank 0.0 \
    --tag "beam_scratch_fm_hilbert_w16_b16_k4_nogate_off150_s${SEED}"
  ;;

beam_v2_pusht_150)
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4
    --search beam --beam-width 16 --beam-branch 16 --beam-root 128 --n-hops 5 --beam-div 3.0
    --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val --trace
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "div" ]; then
    python -m leom.evaluate "${BASE[@]}" --replan-hyst 0.0 \
      --tag "beam2_rel_fm_hilbert_r128_w16_b16_k5_div3_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "hyst" ]; then
    python -m leom.evaluate "${BASE[@]}" --replan-hyst 1.5 \
      --tag "beam2_rel_fm_hilbert_r128_w16_b16_k5_div3_hyst1p5_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "ref" ]; then
    python -m leom.evaluate \
      --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
      --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4 \
      --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0 \
      --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val --trace \
      --tag "beam2_ref_learned_hilbert_nogate_off150_s${SEED}"
  fi
  ;;

beam_v2_scratch_150)
  BASE=(
    --task pusht --lewm "runs/pusht_scratch/lewm" --latents "latents/pusht_scratch.pt"
    --heads "runs/pusht_scratch/heads_s${SEED}.pt"
    --method hier --option "runs/pusht_scratch/option_pr1_s${SEED}.pt" --cost hilbert --w-dist 4
    --search beam --beam-width 16 --beam-branch 16 --beam-root 128 --n-hops 5 --beam-div 3.0
    --subgoal "runs/pusht_scratch/subgoal_fm_s${SEED}.pt" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "div" ]; then
    python -m leom.evaluate "${BASE[@]}" --replan-hyst 0.0 \
      --tag "beam2_scratch_fm_hilbert_r128_w16_b16_k5_div3_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "hyst" ]; then
    python -m leom.evaluate "${BASE[@]}" --replan-hyst 1.5 \
      --tag "beam2_scratch_fm_hilbert_r128_w16_b16_k5_div3_hyst1p5_nogate_off150_s${SEED}"
  fi
  ;;

beam_v3_pusht_150)
  COMMON=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4
    --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val --trace
  )
  BEAM_ARGS=(
    --search beam --beam-width 16 --beam-branch 16 --beam-root 768 --n-hops 5 --beam-div 0.0
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "r768" ]; then
    python -m leom.evaluate "${COMMON[@]}" "${BEAM_ARGS[@]}" --replan-hyst 0.0 \
      --tag "beam3_rel_fm_hilbert_r768_w16_b16_k5_div0_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "gsnap" ]; then
    python -m leom.evaluate "${COMMON[@]}" "${BEAM_ARGS[@]}" --replan-hyst 0.0 --goal-snap \
      --tag "beam3_rel_fm_hilbert_r768_w16_b16_k5_div0_gsnap_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "ghyst" ]; then
    python -m leom.evaluate "${COMMON[@]}" "${BEAM_ARGS[@]}" --replan-hyst 1.5 --goal-snap \
      --tag "beam3_rel_fm_hilbert_r768_w16_b16_k5_div0_ghyst1p5_gsnap_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "lgsnap" ]; then
    python -m leom.evaluate "${COMMON[@]}" --search learned --goal-snap \
      --tag "beam3_ref_learned_hilbert_gsnap_off150_s${SEED}"
  fi
  ;;

beam_v4_pusht_150)
  COMMON=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4
    --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val --trace
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "funnel" ]; then
    python -m leom.evaluate "${COMMON[@]}" \
      --search beam --beam-width 16 --beam-branch 16 --beam-root 128 --n-hops 5 \
      --beam-div 0.0 --beam-k-strat --beam-funnel --replan-hyst 0.0 \
      --tag "beam4_rel_fm_hilbert_r128_w16_b16_k5_kstrat_funnel_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "funnel_hyst" ]; then
    python -m leom.evaluate "${COMMON[@]}" \
      --search beam --beam-width 16 --beam-branch 16 --beam-root 128 --n-hops 5 \
      --beam-div 0.0 --beam-k-strat --beam-funnel --replan-hyst 1.0 \
      --tag "beam4_rel_fm_hilbert_r128_w16_b16_k5_kstrat_funnel_hyst1p0_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "tree_softmin" ]; then
    python -m leom.evaluate "${COMMON[@]}" \
      --search beam --beam-root 128 --n-hops 4 --beam-div 0.0 --beam-k-strat \
      --beam-tree-fanout 64,4,3,3 --beam-softmin 2.0 --replan-hyst 0.0 \
      --tag "beam4_rel_fm_hilbert_r128_t64_4_3_3_sm2_kstrat_nogate_off150_s${SEED}"
  fi
  ;;

beam_v5_pusht_150)
  COMMON=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4
    --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val --trace
  )
  VERIFY_ARGS=(
    --search beam --beam-root 512 --n-hops 5 --beam-div 0.0
    --verify-roots 32 --verify-rollouts 8 --replan-hyst 0.0
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "q1" ]; then
    python -m leom.evaluate "${COMMON[@]}" "${VERIFY_ARGS[@]}" --verify-topq 1 \
      --tag "beam5_rel_fm_hilbert_r512_v32x8_q1_div0_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "q2" ]; then
    python -m leom.evaluate "${COMMON[@]}" "${VERIFY_ARGS[@]}" --verify-topq 2 \
      --tag "beam5_rel_fm_hilbert_r512_v32x8_q2_div0_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "q4" ]; then
    python -m leom.evaluate "${COMMON[@]}" "${VERIFY_ARGS[@]}" --verify-topq 4 \
      --tag "beam5_rel_fm_hilbert_r512_v32x8_q4_div0_nogate_off150_s${SEED}"
  fi
  ;;

track1_odom_train)
  python -m leom.train_odom --task pusht --latents "$PUSHT_LAT" \
    --k-max 8 --steps 20000 --batch 1024 --out "$PUSHT_ODOM" --seed "$SEED"
  ;;

track1_ens_train)
  python -m leom.train_option --task pusht --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --lewm "$PUSHT_CKPT" --subgoal "$PUSHT_SUB_FM" --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --rounds 10 --pool 100000 --steps-per-round 4000 --mix-bank 0.25 \
    --ensemble 4 --bootstrap-frac 0.75 --calibrate \
    --out "$PUSHT_OPT_ENS4" --seed "$SEED"
  ;;

track1_pusht_150)
  COMMON=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --cost hilbert --w-dist 4
    --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val --trace
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "ens_learned" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_ENS4" \
      --search learned --w-unc 0.5 --p-lcb 1.0 \
      --tag "track1_ens4_learned_hilbert_wu0p5_lcb1_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "ens_tree_norisk" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_ENS4" \
      --search beam --beam-root 128 --n-hops 4 --beam-k-strat \
      --beam-tree-fanout 64,4,3,3 --beam-softmin 2.0 --w-unc 0.0 --p-lcb 0.0 \
      --tag "track1_ens4_tree_sm2_wu0_lcb0_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "ens_tree_sm2" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_ENS4" \
      --search beam --beam-root 128 --n-hops 4 --beam-k-strat \
      --beam-tree-fanout 64,4,3,3 --beam-softmin 2.0 --w-unc 0.5 --p-lcb 1.0 \
      --tag "track1_ens4_tree_sm2_wu0p5_lcb1_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "ens_beam5_q2" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_ENS4" \
      --search beam --beam-root 512 --n-hops 5 --verify-roots 32 --verify-rollouts 8 --verify-topq 2 \
      --w-unc 0.5 --p-lcb 1.0 \
      --tag "track1_ens4_beam5_q2_wu0p5_lcb1_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "odom_tree_sm2" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_QRL" \
      --search beam --beam-root 128 --n-hops 4 --beam-k-strat \
      --beam-tree-fanout 64,4,3,3 --beam-softmin 2.0 \
      --odom "$PUSHT_ODOM" --finish-check model \
      --tag "track1_odom_tree_sm2_nogate_off150_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "ens4_odom_tree_sm2" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_ENS4" \
      --search beam --beam-root 128 --n-hops 4 --beam-k-strat \
      --beam-tree-fanout 64,4,3,3 --beam-softmin 2.0 --w-unc 0.0 --p-lcb 0.0 \
      --odom "$PUSHT_ODOM" --finish-check model \
      --tag "track1_ens4_odom_tree_sm2_wu0_lcb0_nogate_off150_s${SEED}"
  fi
  ;;

track2_cross_pusht)
  COMMON=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --cross-episode --method hier --cost hilbert --w-dist 4
    --subgoal "$PUSHT_SUB_FM" --snap 0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset 25 --budget 300 --num-eval 500 --seed "$SEED" --eval-split val --trace
  )
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "learned_odom" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_QRL" --mix-bank 0.0 \
      --search learned --odom "$PUSHT_ODOM" --finish-check model \
      --tag "track2_cross_pusht_learned_odom_nogate_b300_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "tree_odom" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_QRL" --mix-bank 0.0 \
      --search beam --beam-root 128 --n-hops 4 --beam-k-strat \
      --beam-tree-fanout 64,4,3,3 --beam-softmin 2.0 \
      --odom "$PUSHT_ODOM" --finish-check model \
      --tag "track2_cross_pusht_tree_sm2_odom_nogate_b300_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "tree_reach_ens" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_ENS4" \
      --mix-bank 0.3 --bank-sample 8192 --local-bank-k 128 --bank-filter reach \
      --search beam --beam-root 128 --n-hops 4 --beam-k-strat \
      --beam-tree-fanout 64,4,3,3 --beam-softmin 2.0 \
      --w-unc 0.5 --p-lcb 1.0 --odom "$PUSHT_ODOM" --finish-check model \
      --tag "track2_cross_pusht_tree_sm2_ens4_reach_odom_b300_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "funnel_reach_ens" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_ENS4" \
      --mix-bank 0.3 --bank-sample 8192 --local-bank-k 128 --bank-filter reach \
      --search beam --beam-width 16 --beam-branch 16 --beam-root 128 --n-hops 5 \
      --beam-k-strat --beam-funnel \
      --w-unc 0.5 --p-lcb 1.0 --odom "$PUSHT_ODOM" --finish-check model \
      --tag "track2_cross_pusht_funnel_ens4_reach_odom_b300_s${SEED}"
  fi
  if [ "$SUBSTAGE" = "all" ] || [ "$SUBSTAGE" = "headcem_tree" ]; then
    python -m leom.evaluate "${COMMON[@]}" --option "$PUSHT_OPT_ENS4" \
      --mix-bank 0.3 --bank-sample 8192 --local-bank-k 128 --bank-filter reach \
      --search beam --beam-root 128 --n-hops 4 --beam-k-strat \
      --beam-tree-fanout 64,4,3,3 --beam-softmin 2.0 \
      --w-unc 0.5 --p-lcb 1.0 --controller head+cem --cem-samples 64 --cem-iters 5 \
      --odom "$PUSHT_ODOM" --finish-check model \
      --tag "track2_cross_pusht_headcem_tree_ens4_reach_odom_b300_s${SEED}"
  fi
  ;;

*)
  echo "Unknown STAGE=$STAGE"
  exit 1
  ;;
esac
