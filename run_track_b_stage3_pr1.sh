#!/bin/bash
#SBATCH --job-name=trackB-stage3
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

echo "=========================================="
echo "Track B2: Stage 3 Released LeWM PR #1 Option + Fixed Oracle eps + snap8+gate (3 seeds)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

CKPT="quentinll/lewm-pusht"
LAT="latents/pusht.pt"
HEADS="runs/pusht/heads_s0.pt"
SUB="runs/pusht/subgoal_s0.pt"
OPT="runs/pusht/option_pr1_s0.pt"

if [ ! -f "$OPT" ]; then
  echo "Training PR #1 Option Model & d_H on released quentinll/lewm-pusht..."
  python -m leom.train_option \
    --task pusht \
    --lewm "$CKPT" \
    --latents "$LAT" \
    --heads "$HEADS" \
    --subgoal "$SUB" \
    --plan-cost dH \
    --chained-hops 25000 \
    --chain-len 2 \
    --out "$OPT" \
    --seed 0
else
  echo "PR #1 option checkpoint already exists at $OPT"
fi

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/pusht

for seed in 0 1 2; do
  COMMON=(
    --task pusht
    --lewm "$CKPT"
    --latents "$LAT"
    --heads "$HEADS"
    --goal-offset 150
    --budget 300
    --num-eval 100
    --seed "$seed"
    --eval-split val
  )

  echo "------------------------------------------"
  echo "Stage 3 PR #1 Seed $seed (off=150, B=300)..."
  python -m leom.evaluate "${COMMON[@]}" --method oracle --spacing 2 --eps 10.272766 --tag "stage3_oracle_eps10p27_off150_s${seed}"
  python -m leom.evaluate "${COMMON[@]}" --method proposer --subgoal "$SUB" --snap 8 --tag "stage3_proposer_snap8_off150_s${seed}"
  python -m leom.evaluate "${COMMON[@]}" --method proposer --subgoal "$SUB" --snap 0 --tag "stage3_proposer_snap0_off150_s${seed}"
  python -m leom.evaluate "${COMMON[@]}" --method hier --option "$OPT" --cost hilbert --w-dist 4 --search learned --subgoal "$SUB" --snap 8 --p-direct 0.8 --min-hop-dist 10.2728 --tag "stage3_pr1_hilbert_w4p0_snap8_direct0p8_off150_s${seed}"
  python -m leom.evaluate "${COMMON[@]}" --method hier --option "$OPT" --cost dH --w-dist 4 --search learned --subgoal "$SUB" --snap 8 --p-direct 0.8 --min-hop-dist 10.2728 --tag "stage3_pr1_dh_w4p0_snap8_direct0p8_off150_s${seed}"
done

echo "=========================================="
echo "Track B2 (Stage 3 PR #1) Completed!"
echo "Date: $(date)"
echo "=========================================="
