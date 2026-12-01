#!/bin/bash
#SBATCH --job-name=trackA-aniso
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

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate
STAGE="${1:-all}"

echo "=========================================="
echo "Track A2 ($STAGE): Push-T Clean Anisotropic Controller Swap (PR #1 d_H + mix-bank)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

LEWM="runs/pusht_scratch/lewm"
LAT="latents/pusht_scratch.pt"
HEADS="runs/pusht_scratch/heads_s0.pt"
SUB="runs/pusht_scratch/subgoal_s0.pt"
OPT_STALE="runs/pusht_scratch/option_pr1_s0.pt"
OPT_ANISO="runs/pusht_scratch/option_aniso_pr1_x0p2_s0.pt"

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/pusht

# 1. Re-learn PR #1 Option Model & d_H in imagination under v_x^- = 0.2 with mix-bank coverage (part1)
if [ "$STAGE" = "all" ] || [ "$STAGE" = "part1" ]; then
if [ ! -f "$OPT_ANISO" ]; then
  echo "Training PR #1 Anisotropic Option Model & d_H (v_x^- = 0.2)..."
  python -m leom.train_option \
    --task pusht \
    --lewm "$LEWM" \
    --latents "$LAT" \
    --heads "$HEADS" \
    --init "$OPT_STALE" \
    --subgoal "$SUB" \
    --controller weak \
    --weak-aniso-dim 0 \
    --weak-aniso-scale 0.2 \
    --weak-aniso-sign -1 \
    --chained-hops 25000 \
    --chain-len 2 \
    --plan-cost dH \
    --mix-bank 0.5 \
    --out "$OPT_ANISO" \
    --seed 0
else
  echo "Anisotropic PR #1 checkpoint already exists at $OPT_ANISO"
fi
fi

run_aniso_eval_pair() {
  local off="$1"
  local bud="$2"
  local half="$3"
  COMMON=(
    --task pusht
    --lewm "$LEWM"
    --latents "$LAT"
    --heads "$HEADS"
    --goal-offset "$off"
    --budget "$bud"
    --num-eval 500
    --seed 0
    --eval-split val
    --weak-aniso-dim 0
    --weak-aniso-scale 0.2
    --weak-aniso-sign -1
  )

  echo "------------------------------------------"
  echo "Push-T Anisotropic Swap Eval (off=$off, B=$bud, half=$half, N=500)..."
  if [ "$half" = "all" ] || [ "$half" = "a" ]; then
    python -m leom.evaluate "${COMMON[@]}" --method pi --tag "aniso_pr1_flat_pi_off${off}_b${bud}_s0"
    python -m leom.evaluate "${COMMON[@]}" --method proposer --subgoal "$SUB" --snap 8 --tag "aniso_pr1_prop_snap8_off${off}_b${bud}_s0"
    python -m leom.evaluate "${COMMON[@]}" --method hier --option "$OPT_STALE" --cost hilbert --w-dist 4 --search learned --subgoal "$SUB" --snap 8 --p-direct 0.8 --min-hop-dist 5.0 --tag "aniso_pr1_stale_hilbert_off${off}_b${bud}_s0"
  fi
  if [ "$half" = "all" ] || [ "$half" = "b" ] || [ "$half" = "b0" ]; then
    python -m leom.evaluate "${COMMON[@]}" --method hier --option "$OPT_ANISO" --cost hilbert --w-dist 4 --search learned --subgoal "$SUB" --snap 0 --mix-bank 0.5 --p-direct 0.8 --min-hop-dist 5.0 --tag "aniso_pr1_relearned_hilbert_mix0p5_off${off}_b${bud}_s0"
  fi
  if [ "$half" = "all" ] || [ "$half" = "b" ] || [ "$half" = "b1" ]; then
    python -m leom.evaluate "${COMMON[@]}" --method hier --option "$OPT_ANISO" --cost dH --w-dist 4 --search learned --subgoal "$SUB" --snap 0 --mix-bank 0.5 --p-direct 0.8 --min-hop-dist 5.0 --tag "aniso_pr1_relearned_dh_snap0_mix0p5_off${off}_b${bud}_s0"
  fi
  if [ "$half" = "all" ] || [ "$half" = "b" ] || [ "$half" = "b2" ]; then
    python -m leom.evaluate "${COMMON[@]}" --method hier --option "$OPT_ANISO" --cost dH --w-dist 4 --search learned --subgoal "$SUB" --snap 8 --mix-bank 0.5 --p-direct 0.8 --min-hop-dist 5.0 --tag "aniso_pr1_relearned_dh_snap8_mix0p5_off${off}_b${bud}_s0"
  fi
}

if [ "$STAGE" = "all" ] || [ "$STAGE" = "part1" ]; then
  run_aniso_eval_pair 50 150 all
fi
if [ "$STAGE" = "all" ] || [ "$STAGE" = "part2" ] || [ "$STAGE" = "part2a" ]; then
  run_aniso_eval_pair 100 300 a
fi
if [ "$STAGE" = "all" ] || [ "$STAGE" = "part2" ] || [ "$STAGE" = "part2b" ]; then
  run_aniso_eval_pair 100 300 b
fi
if [ "$STAGE" = "part2b1" ]; then
  run_aniso_eval_pair 100 300 b1
fi
if [ "$STAGE" = "part2b2" ]; then
  run_aniso_eval_pair 100 300 b2
fi

echo "=========================================="
echo "Track A2 (Push-T Anisotropic Swap) Completed!"
echo "Date: $(date)"
echo "=========================================="
