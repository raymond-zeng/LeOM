#!/bin/bash
#SBATCH --job-name=stage1-baselines
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/pusht

echo "=========================================="
echo "Stage 1 Baselines: Flat pi, Oracle (eps=8.8), Snap 0 Ablation"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

SUBGOAL_CKPT="runs/pusht_scratch/subgoal_s0.pt"

# 1. Flat Policy pi (seeds 0, 1, 2)
for SEED in 0 1 2; do
  echo "Evaluating Flat Policy pi on Seed $SEED..."
  python -m leom.evaluate \
    --task pusht \
    --method pi \
    --lewm runs/pusht_scratch/lewm \
    --latents latents/pusht_scratch.pt \
    --heads runs/pusht_scratch/heads_s0.pt \
    --goal-offset 100 \
    --budget 200 \
    --num-eval 100 \
    --seed "$SEED" \
    --tag "flat_pi_s${SEED}"
done

# 2. Oracle ceiling (spacing=2, eps=8.8, seeds 0, 1, 2)
for SEED in 0 1 2; do
  echo "Evaluating Oracle ceiling (eps=8.8) on Seed $SEED..."
  python -m leom.evaluate \
    --task pusht \
    --method oracle \
    --lewm runs/pusht_scratch/lewm \
    --latents latents/pusht_scratch.pt \
    --heads runs/pusht_scratch/heads_s0.pt \
    --spacing 2 \
    --eps 8.79832 \
    --goal-offset 100 \
    --budget 200 \
    --num-eval 100 \
    --seed "$SEED" \
    --tag "oracle_eps8p8_s${SEED}"
done

# 3. Snap 0 ablation: raw learned proposals without dataset snapping (seeds 0, 1, 2)
for SEED in 0 1 2; do
  echo "Evaluating Snap 0 (raw learned proposals) on Seed $SEED..."
  python -m leom.evaluate \
    --task pusht \
    --method hier \
    --lewm runs/pusht_scratch/lewm \
    --latents latents/pusht_scratch.pt \
    --heads runs/pusht_scratch/heads_s0.pt \
    --option runs/pusht_scratch/option_pr1_s0.pt \
    --cost hilbert \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUBGOAL_CKPT" \
    --snap 0 \
    --min-hop-dist 8.79832 \
    --goal-offset 100 \
    --budget 200 \
    --num-eval 100 \
    --seed "$SEED" \
    --tag "hilbert_w4p0_minhop_snap0_s${SEED}"
done

echo "=========================================="
echo "Stage 1 baselines completed!"
echo "Date: $(date)"
echo "=========================================="
