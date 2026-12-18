#!/usr/bin/env bash
# L40S-pinned final experiment suite (Blocks 0-3) for the LeOM paper.
# All jobs request --gres=gpu:L40S:1 and use the immutable 3-way split (split_seed=0).
#
# Usage:
#   bash scripts/pace_final.sh block0   # Print / submit Block 0 L40S mechanism reruns
#   bash scripts/pace_final.sh block1   # Submit Block 1: TwoRoom 8/32 CEM (3 seeds, b=75/150/225)
#   bash scripts/pace_final.sh block2   # Submit Block 2: PushT 100% Flow M8 (3 seeds, off150 + cross)
#   bash scripts/pace_final.sh block3   # Submit Block 3: PushT 5% Flow M8 (3 seeds, off150)

set -euo pipefail

MODE="${1:-help}"
mkdir -p logs runs/final_l40s results/final_l40s

PUSHT_DATA="${PUSHT_DATA:-datasets/pusht}"
PUSHT_LATENTS="${PUSHT_LATENTS:-runs/pusht/latents.pt}"
TWOROOM_DATA="${TWOROOM_DATA:-datasets/tworoom}"
TWOROOM_LATENTS="${TWOROOM_LATENTS:-runs/tworoom/latents.pt}"

submit_l40s() {
  local name="$1"
  local time_lim="$2"
  local cmd="$3"
  sbatch --job-name="$name" \
    --gres=gpu:L40S:1 \
    --cpus-per-task=6 \
    --mem=32G \
    --time="$time_lim" \
    --output="logs/${name}_%j.out" \
    --wrap="cd $(pwd) && export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy && $cmd"
}

case "$MODE" in
  block0)
    echo "=== Block 0: L40S Cleanup of 1-Seed PushT Mechanism Controls (seed=0, plan_seed=0) ==="
    for S in 8 64 768; do
      submit_l40s "b0_k1_s${S}" "01:00:00" \
        "uv run python -m leom.evaluate --task pusht --dataset $PUSHT_DATA --latents $PUSHT_LATENTS --heads runs/pusht/heads_flow_pi_s0.pt --option runs/pusht/option_flow_pi_T8_s0.pt --subgoal runs/pusht/subgoal_fm_s0.pt --method hier --search learned --controller head --pi-samples 8 --pi-select-radius 12 --goal-snap --n-hops 1 --samples $S --goal-offset 150 --budget 300 --num-eval 1000 --eval-split val --seed 0 --plan-seed 0 --out results/final_l40s/block0/k1_s${S}.json"
    done
    submit_l40s "b0_ens_96x1" "01:00:00" \
      "uv run python -m leom.evaluate --task pusht --dataset $PUSHT_DATA --latents $PUSHT_LATENTS --heads runs/pusht/heads_flow_pi_s0.pt --option runs/pusht/option_ens4_m8_s0.pt --subgoal runs/pusht/subgoal_fm_s0.pt --method hier --search beam --beam-width 1 --beam-branch 96 --controller head --pi-samples 8 --pi-select-radius 12 --goal-snap --n-hops 5 --goal-offset 150 --budget 300 --num-eval 1000 --eval-split val --seed 0 --plan-seed 0 --out results/final_l40s/block0/ens_96x1.json"
    ;;

  block1)
    echo "=== Block 1: TwoRoom 8/32 CEM (3 seeds, b=75/150/225) ==="
    for SEED in 0 1 2; do
      for B in 75 150 225; do
        submit_l40s "b1_flat_b${B}_s${SEED}" "00:30:00" \
          "uv run python -m leom.evaluate --task tworoom --dataset $TWOROOM_DATA --latents $TWOROOM_LATENTS --method cem --cem-samples 32 --cem-iters 2 --cem-horizon 8 --goal-offset 75 --budget $B --num-eval 500 --eval-split val --seed $SEED --out results/final_l40s/block1/flat_b${B}_s${SEED}.json"
        submit_l40s "b1_om_k5_b${B}_s${SEED}" "00:45:00" \
          "uv run python -m leom.evaluate --task tworoom --dataset $TWOROOM_DATA --latents $TWOROOM_LATENTS --heads runs/tworoom/heads_s${SEED}.pt --option runs/tworoom/option_cem8_s${SEED}.pt --subgoal runs/tworoom/subgoal_fm_s${SEED}.pt --method hier --search beam --beam-width 1 --beam-branch 768 --controller cem --cem-samples 32 --cem-iters 2 --cem-horizon 8 --n-hops 5 --goal-offset 75 --budget $B --num-eval 500 --eval-split val --seed $SEED --out results/final_l40s/block1/om_k5_b${B}_s${SEED}.json"
        submit_l40s "b1_stale_b${B}_s${SEED}" "00:45:00" \
          "uv run python -m leom.evaluate --task tworoom --dataset $TWOROOM_DATA --latents $TWOROOM_LATENTS --heads runs/tworoom/heads_s${SEED}.pt --option runs/tworoom/option_bc_s${SEED}.pt --subgoal runs/tworoom/subgoal_fm_s${SEED}.pt --method hier --search beam --beam-width 1 --beam-branch 768 --controller cem --cem-samples 32 --cem-iters 2 --cem-horizon 8 --n-hops 5 --goal-offset 75 --budget $B --num-eval 500 --eval-split val --seed $SEED --out results/final_l40s/block1/stale_b${B}_s${SEED}.json"
      done
    done
    ;;

  block2)
    echo "=== Block 2: PushT 100% Flow M8 (3 seeds, nominal off150 + cross_pusht) ==="
    for SEED in 0 1 2; do
      submit_l40s "b2_flat_off150_s${SEED}" "01:00:00" \
        "uv run python -m leom.evaluate --task pusht --dataset $PUSHT_DATA --latents $PUSHT_LATENTS --heads runs/pusht/heads_flow_pi_s${SEED}.pt --method pi --controller head --pi-samples 8 --pi-select-radius 12 --goal-snap --goal-offset 150 --budget 300 --num-eval 1000 --eval-split val --seed $SEED --out results/final_l40s/block2/flat_off150_s${SEED}.json"
      submit_l40s "b2_om_k5_off150_s${SEED}" "01:30:00" \
        "uv run python -m leom.evaluate --task pusht --dataset $PUSHT_DATA --latents $PUSHT_LATENTS --heads runs/pusht/heads_flow_pi_s${SEED}.pt --option runs/pusht/option_m8_s${SEED}.pt --subgoal runs/pusht/subgoal_fm_s${SEED}.pt --method hier --search beam --beam-width 1 --beam-branch 768 --controller head --pi-samples 8 --pi-select-radius 12 --goal-snap --n-hops 5 --goal-offset 150 --budget 300 --num-eval 1000 --eval-split val --seed $SEED --out results/final_l40s/block2/om_k5_off150_s${SEED}.json"
      submit_l40s "b2_om_k5_cross_s${SEED}" "01:30:00" \
        "uv run python -m leom.evaluate --task pusht --dataset $PUSHT_DATA --latents $PUSHT_LATENTS --heads runs/pusht/heads_flow_pi_s${SEED}.pt --option runs/pusht/option_m8_s${SEED}.pt --subgoal runs/pusht/subgoal_fm_s${SEED}.pt --method hier --search beam --beam-width 1 --beam-branch 768 --controller head --pi-samples 8 --pi-select-radius 12 --goal-snap --n-hops 5 --cross-episode --budget 300 --num-eval 1000 --eval-split val --seed $SEED --out results/final_l40s/block2/om_k5_cross_s${SEED}.json"
    done
    ;;

  block3)
    echo "=== Block 3: PushT 5% Low-Data Regime Boundary (3 seeds, frac=0.05) ==="
    for SEED in 0 1 2; do
      submit_l40s "b3_flat_5pct_s${SEED}" "01:00:00" \
        "uv run python -m leom.evaluate --task pusht --dataset $PUSHT_DATA --latents $PUSHT_LATENTS --frac 0.05 --heads runs/pusht_5pct/heads_flow_pi_s${SEED}.pt --method pi --controller head --pi-samples 8 --pi-select-radius 12 --goal-snap --goal-offset 150 --budget 300 --num-eval 1000 --eval-split val --seed $SEED --out results/final_l40s/block3/flat_5pct_s${SEED}.json"
      submit_l40s "b3_om_k5_5pct_s${SEED}" "01:30:00" \
        "uv run python -m leom.evaluate --task pusht --dataset $PUSHT_DATA --latents $PUSHT_LATENTS --frac 0.05 --heads runs/pusht_5pct/heads_flow_pi_s${SEED}.pt --option runs/pusht_5pct/option_m8_s${SEED}.pt --subgoal runs/pusht_5pct/subgoal_fm_s${SEED}.pt --method hier --search beam --beam-width 1 --beam-branch 768 --controller head --pi-samples 8 --pi-select-radius 12 --goal-snap --n-hops 5 --goal-offset 150 --budget 300 --num-eval 1000 --eval-split val --seed $SEED --out results/final_l40s/block3/om_k5_5pct_s${SEED}.json"
    done
    ;;

  *)
    sed -n '1,12p' "$0"
    ;;
esac
