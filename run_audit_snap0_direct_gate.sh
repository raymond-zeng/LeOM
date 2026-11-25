#!/bin/bash
#SBATCH --job-name=audit-snap0-gate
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
echo "1,000-Episode Audit: Snap=0 (No Bank) + Direct-Goal Gate"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

LEWM="runs/pusht_scratch/lewm"
LAT="latents/pusht_scratch.pt"
HEADS="runs/pusht_scratch/heads_s0.pt"
SUB="runs/pusht_scratch/subgoal_s0.pt"
OPT="runs/pusht_scratch/option_pr1_s0.pt"

export LEOM_RESULTS=results/audit_1000

for off in 50 100 150; do
  B=$((2 * off))
  COMMON=(
    --task pusht
    --lewm "$LEWM"
    --latents "$LAT"
    --heads "$HEADS"
    --goal-offset "$off"
    --budget "$B"
    --num-eval 1000
    --seed 0
    --eval-split val
  )

  echo "------------------------------------------"
  echo "Offset $off: Evaluating Proposer-Only (snap=0, no bank)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method proposer \
    --subgoal "$SUB" \
    --snap 0 \
    --tag "audit_off${off}_proposer_snap0_s0"

  echo "Offset $off: Evaluating LeOM Hilbert w=4 (snap=0, p_direct=0.8, no bank)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost hilbert \
    --w-dist 4 \
    --score landing \
    --w-fail 5 \
    --search learned \
    --subgoal "$SUB" \
    --snap 0 \
    --p-direct 0.8 \
    --min-hop-dist 5 \
    --tag "audit_off${off}_hilbert_w4p0_snap0_direct0p8_s0"
done

echo "------------------------------------------"
echo "Offset 50 ablation: LeOM Hilbert w=4 (snap=0, p_direct=0.0, no bank)..."
python -m leom.evaluate \
  --task pusht \
  --lewm "$LEWM" \
  --latents "$LAT" \
  --heads "$HEADS" \
  --goal-offset 50 \
  --budget 100 \
  --num-eval 1000 \
  --seed 0 \
  --eval-split val \
  --method hier \
  --option "$OPT" \
  --cost hilbert \
  --w-dist 4 \
  --score landing \
  --w-fail 5 \
  --search learned \
  --subgoal "$SUB" \
  --snap 0 \
  --p-direct 0.0 \
  --min-hop-dist 5 \
  --tag "audit_off50_hilbert_w4p0_snap0_nogate_s0"

echo "=========================================="
echo "Snap=0 + Direct-Goal Gate Audit Completed!"
echo "Date: $(date)"
echo "=========================================="
