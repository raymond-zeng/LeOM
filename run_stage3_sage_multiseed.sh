#!/bin/bash
#SBATCH --job-name=stage3-multiseed
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

echo "=========================================="
echo "Stage 3: SAGE Comparison Seeds 1 & 2 (off150 vs SAGE 64.7%)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

CKPT="quentinll/lewm-pusht"
LAT="latents/pusht.pt"
HEADS="runs/pusht/heads_s0.pt"
SUB="runs/pusht/subgoal_s0.pt"
OPT="runs/pusht/option_dh_fixed_s0.pt"

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/pusht

for seed in 1 2; do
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

  echo "Evaluating Flat pi at off150 (seed $seed)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method pi \
    --tag "stage3_flat_pi_off150_s${seed}"

  echo "Evaluating Oracle ceiling (eps=8.8) at off150 (seed $seed)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method oracle \
    --spacing 2 \
    --eps 8.79832 \
    --tag "stage3_oracle_off150_s${seed}"

  echo "Evaluating LeOM (Hilbert, w=4.0) at off150 (seed $seed)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost hilbert \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --min-hop-dist 8.79832 \
    --tag "stage3_hilbert_w4p0_minhop_off150_s${seed}"

  echo "Evaluating LeOM (Fixed d_H, w=4.0) at off150 (seed $seed)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost dH \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --min-hop-dist 8.79832 \
    --tag "stage3_dh_w4p0_minhop_off150_s${seed}"

  echo "Evaluating LeOM (Fixed d_H, w=1.0) at off150 (seed $seed)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost dH \
    --w-dist 1 \
    --search learned \
    --subgoal "$SUB" \
    --min-hop-dist 8.79832 \
    --tag "stage3_dh_w1p0_minhop_off150_s${seed}"
done

echo "=========================================="
echo "Stage 3 Seeds 1 & 2 Completed!"
echo "Date: $(date)"
echo "=========================================="
