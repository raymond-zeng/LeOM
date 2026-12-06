#!/bin/bash
#SBATCH --job-name=smdp-guided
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

# ICE A/B runner for:
#   (A) Zero-retraining Option-Guided Flow Sampling (--guide-scale, --guide-every)
#   (B) SMDP Expectile-TD d_H (--dH-loss smdp_td) + dH_linear + combined guidance
#
# Reuses existing released-checkpoint latents, heads, and flow subgoal proposers.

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

STAGE="${1:?usage: $0 <stage>}"
SEED="${SEED:-0}"
FLOW_STEPS="${FLOW_STEPS:-8}"
FLOW_TEMP="${FLOW_TEMP:-1.0}"
GUIDE_EVERY="${GUIDE_EVERY:-2}"
DH_EXPECTILE="${DH_EXPECTILE:-0.8}"
DH_GAMMA="${DH_GAMMA:-0.99}"

echo "=========================================="
echo "SMDP-TD + Guided Flow Runner (STAGE=$STAGE, SEED=$SEED)"
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname) | Date: $(date)"
command -v nvidia-smi >/dev/null 2>&1 && echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

PUSHT_CKPT="${PUSHT_CKPT:-quentinll/lewm-pusht}"
PUSHT_LAT="latents/pusht.pt"
PUSHT_HEADS="runs/pusht/heads_s${SEED}.pt"
PUSHT_SUB_FM="runs/pusht/subgoal_fm_s${SEED}.pt"
PUSHT_OPT_QRL="runs/pusht/option_fm_s${SEED}.pt"
PUSHT_OPT_ANISO_QRL="runs/pusht/option_aniso_fm_x0p2_s${SEED}.pt"
PUSHT_OPT_SMDP="runs/pusht/option_fm_smdp_s${SEED}.pt"
PUSHT_OPT_ANISO_SMDP="runs/pusht/option_aniso_fm_smdp_x0p2_s${SEED}.pt"

TWOROOM_CKPT="${TWOROOM_CKPT:-quentinll/lewm-tworooms}"
TWOROOM_LAT="latents/tworoom.pt"
TWOROOM_HEADS="runs/tworoom/heads_s${SEED}.pt"
TWOROOM_SUB_FM="runs/tworoom/subgoal_fm_s${SEED}.pt"
TWOROOM_OPT_QRL="runs/tworoom/option_fm_s${SEED}.pt"
TWOROOM_OPT_ANISO_QRL="runs/tworoom/option_aniso_fm_x0p2_s${SEED}.pt"
TWOROOM_OPT_SMDP="runs/tworoom/option_fm_smdp_s${SEED}.pt"

CUBE_CKPT="${CUBE_CKPT:-quentinll/lewm-cube}"
CUBE_LAT="latents/cube.pt"
CUBE_HEADS="runs/cube/heads_s${SEED}.pt"
CUBE_SUB_FM="runs/cube/subgoal_fm_s${SEED}.pt"
CUBE_OPT_QRL="runs/cube/option_fm_s${SEED}.pt"
CUBE_OPT_SMDP="runs/cube/option_fm_smdp_s${SEED}.pt"

export LEOM_RESULTS=results/smdp_guided
[[ "$STAGE" == ctl_* ]] && export LEOM_RESULTS=results/smdp_controls
[[ "$STAGE" == ctl_om_* ]] && export LEOM_RESULTS="${OM_RESULTS:-results/om_ablation}"
[[ "$STAGE" == ctl_fail_* ]] && export LEOM_RESULTS="${FAIL_RESULTS:-results/fail_diag}"
mkdir -p "$LEOM_RESULTS/pusht" "$LEOM_RESULTS/cube" "$LEOM_RESULTS/tworoom"

fmt_g() { echo "${1//./p}"; }

case "$STAGE" in

# ===========================================================================
# Batch A: Zero-Retraining Option-Guided Flow Sampling (existing checkpoints)
# ===========================================================================
pusht_guided_100|pusht_guided_150)
  OFF="${STAGE#pusht_guided_}"
  BUD=$((2 * OFF))
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --option "$PUSHT_OPT_QRL" --w-dist 4
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
    --p-direct 0.8 --min-hop-dist 5.0
    --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val
  )
  for gs in 0.25 0.5 1.0; do
    python -m leom.evaluate "${BASE[@]}" --cost hilbert \
      --guide-scale "$gs" --guide-every "$GUIDE_EVERY" \
      --tag "gd_fm_hilbert_g$(fmt_g "$gs")_off${OFF}_s${SEED}"
  done
  python -m leom.evaluate "${BASE[@]}" --cost dH \
    --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
    --tag "gd_fm_dH_qrl_g0p5_off${OFF}_s${SEED}"
  ;;

pusht_aniso_guided)
  for pair in "50:150" "100:300"; do
    OFF="${pair%%:*}"; BUD="${pair##*:}"
    BASE=(
      --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
      --method hier --option "$PUSHT_OPT_ANISO_QRL" --cost dH --w-dist 4
      --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
      --p-direct 0.8 --min-hop-dist 5.0
      --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
      --goal-offset "$OFF" --budget "$BUD" --num-eval 500 --seed "$SEED" --eval-split val
    )
    for gs in 0.25 0.5 1.0; do
      python -m leom.evaluate "${BASE[@]}" \
        --guide-scale "$gs" --guide-every "$GUIDE_EVERY" \
        --tag "gd_aniso_fm_dH_qrl_g$(fmt_g "$gs")_off${OFF}_b${BUD}_s${SEED}"
    done
  done
  ;;

tworoom_guided_std)
  for off in 50 75; do
    BASE=(
      --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS"
      --method hier --option "$TWOROOM_OPT_QRL" --w-dist 4
      --search learned --subgoal "$TWOROOM_SUB_FM" --snap 0 --mix-bank 0.0
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8
      --goal-offset "$off" --budget "$off" --num-eval 500 --seed "$SEED" --eval-split val
    )
    for gs in 0.25 0.5; do
      python -m leom.evaluate "${BASE[@]}" --cost hilbert \
        --guide-scale "$gs" --guide-every "$GUIDE_EVERY" \
        --tag "gd_tworoom_fm_hilbert_g$(fmt_g "$gs")_off${off}_s${SEED}"
    done
    python -m leom.evaluate "${BASE[@]}" --cost dH \
      --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
      --tag "gd_tworoom_fm_dH_qrl_g0p5_off${off}_s${SEED}"
  done
  ;;

tworoom_guided_aniso)
  BASE=(
    --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS"
    --method hier --option "$TWOROOM_OPT_ANISO_QRL" --cost dH --w-dist 4
    --search learned --subgoal "$TWOROOM_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8
    --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
    --goal-offset 75 --budget 100 --num-eval 500 --seed "$SEED" --eval-split val
  )
  for gs in 0.25 0.5 1.0; do
    python -m leom.evaluate "${BASE[@]}" \
      --guide-scale "$gs" --guide-every "$GUIDE_EVERY" \
      --tag "gd_tworoom_aniso_fm_dH_qrl_g$(fmt_g "$gs")_off75_b100_s${SEED}"
  done
  ;;

cube_guided)
  for pair in "100:200" "150:150"; do
    OFF="${pair%%:*}"; BUD="${pair##*:}"
    BASE=(
      --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS"
      --method hier --option "$CUBE_OPT_QRL" --w-dist 4
      --search learned --subgoal "$CUBE_SUB_FM" --snap 0 --mix-bank 0.0
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8
      --goal-offset "$OFF" --budget "$BUD" --num-eval 100 --seed "$SEED" --eval-split val
    )
    for gs in 0.25 0.5 1.0; do
      python -m leom.evaluate "${BASE[@]}" --cost hilbert \
        --guide-scale "$gs" --guide-every "$GUIDE_EVERY" \
        --tag "gd_cube_fm_hilbert_g$(fmt_g "$gs")_off${OFF}_b${BUD}_s${SEED}"
    done
    python -m leom.evaluate "${BASE[@]}" --cost dH \
      --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
      --tag "gd_cube_fm_dH_qrl_g0p5_off${OFF}_b${BUD}_s${SEED}"
  done
  ;;

# ===========================================================================
# Batch B: SMDP Expectile-TD d_H (+ dH_linear + Combined Option Guidance)
# ===========================================================================
pusht_smdp_train)
  python -m leom.train_option \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --subgoal "$PUSHT_SUB_FM" --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --dH-loss smdp_td --dH-expectile "$DH_EXPECTILE" --dH-gamma "$DH_GAMMA" \
    --chained-hops 25000 --chain-len 2 --plan-cost dH \
    --out "$PUSHT_OPT_SMDP" --seed "$SEED"
  ;;

pusht_smdp_e100|pusht_smdp_e150)
  OFF="${STAGE#pusht_smdp_e}"
  BUD=$((2 * OFF))
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier --option "$PUSHT_OPT_SMDP" --w-dist 4
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
    --p-direct 0.8 --min-hop-dist 5.0
    --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val
  )
  python -m leom.evaluate "${BASE[@]}" --cost dH \
    --tag "smdp_fm_dH_off${OFF}_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" --cost dH_linear \
    --tag "smdp_fm_dHlin_off${OFF}_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" --cost dH --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
    --tag "smdp_fm_dH_g0p5_off${OFF}_s${SEED}"
  python -m leom.evaluate "${BASE[@]}" --cost dH_linear --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
    --tag "smdp_fm_dHlin_g0p5_off${OFF}_s${SEED}"
  ;;

pusht_smdp_aniso_train)
  python -m leom.train_option \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --init "$PUSHT_OPT_SMDP" --subgoal "$PUSHT_SUB_FM" \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --dH-loss smdp_td --dH-expectile "$DH_EXPECTILE" --dH-gamma "$DH_GAMMA" \
    --controller weak --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
    --chained-hops 25000 --chain-len 2 --plan-cost dH --mix-bank 0.0 \
    --out "$PUSHT_OPT_ANISO_SMDP" --seed "$SEED"
  ;;

pusht_smdp_aniso_eval)
  for pair in "50:150" "100:300"; do
    OFF="${pair%%:*}"; BUD="${pair##*:}"
    BASE=(
      --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
      --method hier --option "$PUSHT_OPT_ANISO_SMDP" --w-dist 4
      --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
      --p-direct 0.8 --min-hop-dist 5.0
      --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
      --goal-offset "$OFF" --budget "$BUD" --num-eval 500 --seed "$SEED" --eval-split val
    )
    python -m leom.evaluate "${BASE[@]}" --cost dH \
      --tag "smdp_aniso_fm_dH_off${OFF}_b${BUD}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --cost dH_linear \
      --tag "smdp_aniso_fm_dHlin_off${OFF}_b${BUD}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --cost dH --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
      --tag "smdp_aniso_fm_dH_g0p5_off${OFF}_b${BUD}_s${SEED}"
  done
  ;;

tworoom_smdp_train)
  python -m leom.train_option \
    --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS" \
    --subgoal "$TWOROOM_SUB_FM" --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --dH-loss smdp_td --dH-expectile "$DH_EXPECTILE" --dH-gamma "$DH_GAMMA" \
    --chained-hops 25000 --chain-len 2 --plan-cost dH \
    --out "$TWOROOM_OPT_SMDP" --seed "$SEED"
  ;;

tworoom_smdp_eval)
  for off in 50 75; do
    BASE=(
      --task tworoom --lewm "$TWOROOM_CKPT" --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS"
      --method hier --option "$TWOROOM_OPT_SMDP" --w-dist 4
      --search learned --subgoal "$TWOROOM_SUB_FM" --snap 0 --mix-bank 0.0
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8
      --goal-offset "$off" --budget "$off" --num-eval 500 --seed "$SEED" --eval-split val
    )
    python -m leom.evaluate "${BASE[@]}" --cost dH \
      --tag "smdp_tworoom_fm_dH_off${off}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --cost dH_linear \
      --tag "smdp_tworoom_fm_dHlin_off${off}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --cost dH --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
      --tag "smdp_tworoom_fm_dH_g0p5_off${off}_s${SEED}"
  done
  ;;

cube_smdp_train)
  python -m leom.train_option \
    --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS" \
    --subgoal "$CUBE_SUB_FM" --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --dH-loss smdp_td --dH-expectile "$DH_EXPECTILE" --dH-gamma "$DH_GAMMA" \
    --chained-hops 25000 --chain-len 2 --plan-cost dH \
    --out "$CUBE_OPT_SMDP" --seed "$SEED"
  ;;

cube_smdp_eval)
  for pair in "100:200" "150:150"; do
    OFF="${pair%%:*}"; BUD="${pair##*:}"
    BASE=(
      --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS"
      --method hier --option "$CUBE_OPT_SMDP" --w-dist 4
      --search learned --subgoal "$CUBE_SUB_FM" --snap 0 --mix-bank 0.0
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8
      --goal-offset "$OFF" --budget "$BUD" --num-eval 100 --seed "$SEED" --eval-split val
    )
    python -m leom.evaluate "${BASE[@]}" --cost dH \
      --tag "smdp_cube_fm_dH_off${OFF}_b${BUD}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --cost dH_linear \
      --tag "smdp_cube_fm_dHlin_off${OFF}_b${BUD}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --cost dH --guide-scale 0.5 --guide-every "$GUIDE_EVERY" \
      --tag "smdp_cube_fm_dH_g0p5_off${OFF}_b${BUD}_s${SEED}"
  done
  ;;

# ===========================================================================
# Batch C: fallback / cost-scale controls (eval-only, existing checkpoints)
#   nofb    --no-fallback: every hop is executed by pi, no tier-3 world-model CEM
#   weakfb  --weak-fallback: tier-3 CEM acts through the same handicap as pi
#   wdN     SMDP d_H at --w-dist N (default fallback), the cost-scale test
# The eval CSV has no fallback column, so the tag carries the arm. Rows go to
# results/smdp_controls (set above), not into the tracked smdp_guided CSVs.
# ===========================================================================
ctl_pusht_aniso_o50|ctl_pusht_aniso_o100a|ctl_pusht_aniso_o100b)
  case "$STAGE" in
    *_o50)   OFF=50;  BUD=150; PARTS="nofb weakfb wdist" ;;
    *_o100a) OFF=100; BUD=300; PARTS="nofb" ;;
    *_o100b) OFF=100; BUD=300; PARTS="weakfb wdist" ;;
  esac
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
    --method hier
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
    --p-direct 0.8 --min-hop-dist 5.0
    --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1
    --goal-offset "$OFF" --budget "$BUD" --num-eval 500 --seed "$SEED" --eval-split val
  )
  SFX="off${OFF}_b${BUD}_s${SEED}"
  for part in $PARTS; do
    case "$part" in
      nofb|weakfb)
        [ "$part" = nofb ] && FB=(--no-fallback) || FB=(--weak-fallback)
        python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_QRL" --cost dH --w-dist 4 "${FB[@]}" \
          --tag "ctl_aniso_fm_dH_qrl_${part}_${SFX}"
        python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_SMDP" --cost dH --w-dist 4 "${FB[@]}" \
          --tag "ctl_aniso_fm_dH_smdp_${part}_${SFX}"
        python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_SMDP" --cost dH_linear --w-dist 4 "${FB[@]}" \
          --tag "ctl_aniso_fm_dHlin_smdp_${part}_${SFX}"
        if [ "$part" = nofb ]; then
          # the missing data-time baseline under the swap, with and without tier-3
          python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_QRL" --cost hilbert --w-dist 4 \
            --tag "ctl_aniso_fm_hilbert_fb_${SFX}"
          python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_QRL" --cost hilbert --w-dist 4 --no-fallback \
            --tag "ctl_aniso_fm_hilbert_nofb_${SFX}"
        fi
        ;;
      wdist)
        for wd in 1 2; do
          python -m leom.evaluate "${BASE[@]}" --option "$PUSHT_OPT_ANISO_SMDP" --cost dH --w-dist "$wd" \
            --tag "ctl_aniso_fm_dH_smdp_wd${wd}_${SFX}"
        done
        ;;
    esac
  done
  ;;

ctl_cube)
  for pair in "100:200" "150:150"; do
    OFF="${pair%%:*}"; BUD="${pair##*:}"
    BASE=(
      --task cube --lewm "$CUBE_CKPT" --latents "$CUBE_LAT" --heads "$CUBE_HEADS"
      --method hier
      --search learned --subgoal "$CUBE_SUB_FM" --snap 0 --mix-bank 0.0
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" --p-direct 0.8
      --goal-offset "$OFF" --budget "$BUD" --num-eval 100 --seed "$SEED" --eval-split val
    )
    SFX="off${OFF}_b${BUD}_s${SEED}"
    python -m leom.evaluate "${BASE[@]}" --option "$CUBE_OPT_QRL" --cost dH --w-dist 4 --no-fallback \
      --tag "ctl_cube_fm_dH_qrl_nofb_${SFX}"
    python -m leom.evaluate "${BASE[@]}" --option "$CUBE_OPT_SMDP" --cost dH --w-dist 4 --no-fallback \
      --tag "ctl_cube_fm_dH_smdp_nofb_${SFX}"
    python -m leom.evaluate "${BASE[@]}" --option "$CUBE_OPT_SMDP" --cost dH_linear --w-dist 4 --no-fallback \
      --tag "ctl_cube_fm_dHlin_smdp_nofb_${SFX}"
    python -m leom.evaluate "${BASE[@]}" --option "$CUBE_OPT_QRL" --cost hilbert --w-dist 4 --no-fallback \
      --tag "ctl_cube_fm_hilbert_nofb_${SFX}"
    for wd in 1 2; do
      python -m leom.evaluate "${BASE[@]}" --option "$CUBE_OPT_SMDP" --cost dH --w-dist "$wd" \
        --tag "ctl_cube_fm_dH_smdp_wd${wd}_${SFX}"
    done
  done
  ;;

ctl_pusht_std_wdist)
  for OFF in 100 150; do
    BUD=$((2 * OFF))
    BASE=(
      --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS"
      --method hier --option "$PUSHT_OPT_SMDP"
      --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
      --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP"
      --p-direct 0.8 --min-hop-dist 5.0
      --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val
    )
    for wd in 1 2; do
      python -m leom.evaluate "${BASE[@]}" --cost dH --w-dist "$wd" \
        --tag "ctl_fm_dH_smdp_wd${wd}_off${OFF}_s${SEED}"
    done
  done
  ;;

# ---------------------------------------------------------------------------
# Batch D: what the option model contributes to plan scoring (eval-only)
#   ctl_om_o<OFF>_<ARM>_<fb|nofb>, one eval per job. Standard PushT, released
#   checkpoints, FM proposer, snap 0, Hilbert, w_dist 4, direct gate off on every
#   arm (the planner disables it for commanded* anyway).
#     landing          full score: tau, -log p, cost from the predicted landing
#     landing_wfail0   landing without the success term (--w-fail 0)
#     commanded_wfail  success term kept, cost from the command as if reached
#     commanded        neither: cost from the command, no success term
#   nofb is the clean comparison: pi executes every hop, so only the scoring
#   differs. With the fallback, HierAgent still routes low-p commands to tier-3
#   search whatever --score is (half the hops in the old snap-8 commanded row).
#   Scoring only: every arm keeps w_tau * tau and chains later-hop proposals
#   through the option model's predicted landing.
# ---------------------------------------------------------------------------
ctl_om_o*)
  spec="${STAGE#ctl_om_o}"
  OFF="${spec%%_*}"; rest="${spec#*_}"
  FBARM="${rest##*_}"; ARM="${rest%_*}"
  case "$ARM" in
    landing)         SC=(--score landing) ;;
    landing_wfail0)  SC=(--score landing --w-fail 0) ;;
    commanded_wfail) SC=(--score commanded_wfail) ;;
    commanded)       SC=(--score commanded) ;;
    *) echo "Unknown arm '$ARM' in STAGE=$STAGE"; exit 1 ;;
  esac
  case "$FBARM" in
    fb)   FB=() ;;
    nofb) FB=(--no-fallback) ;;
    *) echo "Unknown fallback arm '$FBARM' in STAGE=$STAGE"; exit 1 ;;
  esac
  [[ "$OFF" =~ ^[0-9]+$ ]] || { echo "Bad offset '$OFF' in STAGE=$STAGE"; exit 1; }
  python -m leom.evaluate \
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" \
    --method hier --option "$PUSHT_OPT_QRL" --cost hilbert --w-dist 4 \
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
    --p-direct 0.0 --min-hop-dist 5.0 \
    "${SC[@]}" ${FB[@]+"${FB[@]}"} \
    --goal-offset "$OFF" --budget "${BUDGET:-$((2 * OFF))}" --num-eval "${NUM_EVAL:-1000}" \
    --seed "$SEED" --eval-split val \
    --tag "ctl_om_fm_hilbert_${ARM}_${FBARM}_off${OFF}_s${SEED}"
  ;;

# ---------------------------------------------------------------------------
# Batch E: why solvable episodes fail (eval-only, --trace). Standard PushT,
# released checkpoints, one eval per job; every row writes *.trace.npz.
#   ctl_fail_o<OFF>_hier_p<P>    the Batch D landing_nofb arm (gate off, no
#                                fallback) with planner seed P: same episodes,
#                                different proposal draws
#   ctl_fail_o<OFF>_oracle_k<K>  pi tracking the demonstration's true future
#                                latents every K blocks (what pi can follow)
# Read with scripts/diag_failures.py.
# ---------------------------------------------------------------------------
ctl_fail_o*)
  spec="${STAGE#ctl_fail_o}"
  OFF="${spec%%_*}"; rest="${spec#*_}"
  [[ "$OFF" =~ ^[0-9]+$ ]] || { echo "Bad offset '$OFF' in STAGE=$STAGE"; exit 1; }
  COMMON=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" --option "$PUSHT_OPT_QRL"
    --goal-offset "$OFF" --budget "${BUDGET:-$((2 * OFF))}" --num-eval "${NUM_EVAL:-1000}"
    --seed "$SEED" --eval-split val --trace
  )
  case "$rest" in
    hier_p[0-9]*)
      P="${rest#hier_p}"
      python -m leom.evaluate "${COMMON[@]}" \
        --method hier --cost hilbert --w-dist 4 --score landing \
        --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
        --flow-steps "$FLOW_STEPS" --flow-temp "$FLOW_TEMP" \
        --p-direct 0.0 --min-hop-dist 5.0 --no-fallback --plan-seed "$P" \
        --tag "ctl_fail_fm_hilbert_landing_nofb_off${OFF}_p${P}_s${SEED}"
      ;;
    oracle_k[0-9]*)
      K="${rest#oracle_k}"
      python -m leom.evaluate "${COMMON[@]}" --method oracle --spacing "$K" \
        --tag "ctl_fail_oracle_k${K}_off${OFF}_s${SEED}"
      ;;
    *) echo "Unknown arm '$rest' in STAGE=$STAGE"; exit 1 ;;
  esac
  ;;

ctl_dh_scale)
  # scale of each cost head on the same validation pairs (no rollouts)
  PYTHONPATH=. python scripts/diag_dh_scale.py --latents "$PUSHT_LAT" --heads "$PUSHT_HEADS" --seed "$SEED" \
    --option "qrl=$PUSHT_OPT_QRL" --option "smdp=$PUSHT_OPT_SMDP" \
    --option "aniso_qrl=$PUSHT_OPT_ANISO_QRL" --option "aniso_smdp=$PUSHT_OPT_ANISO_SMDP" \
    --out "$LEOM_RESULTS/pusht/dh_scale_s${SEED}.json"
  PYTHONPATH=. python scripts/diag_dh_scale.py --latents "$CUBE_LAT" --heads "$CUBE_HEADS" --seed "$SEED" \
    --option "qrl=$CUBE_OPT_QRL" --option "smdp=$CUBE_OPT_SMDP" \
    --out "$LEOM_RESULTS/cube/dh_scale_s${SEED}.json"
  PYTHONPATH=. python scripts/diag_dh_scale.py --latents "$TWOROOM_LAT" --heads "$TWOROOM_HEADS" --seed "$SEED" \
    --option "qrl=$TWOROOM_OPT_QRL" --option "smdp=$TWOROOM_OPT_SMDP" \
    --out "$LEOM_RESULTS/tworoom/dh_scale_s${SEED}.json"
  ;;

*)
  echo "Unknown STAGE=$STAGE"
  exit 1
  ;;
esac

echo "=========================================="
echo "SMDP-TD + Guided Flow Runner ($STAGE) Completed! $(date)"
echo "=========================================="
