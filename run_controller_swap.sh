#!/bin/bash
#SBATCH --job-name=controller-swap
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

echo "=========================================="
echo "Stage 2: Controller Swap Experiment (--controller weak --weak-cap 0.5)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

INIT_OPTION="runs/pusht_scratch/option_dh_fixed_s0.pt"
WEAK_OPTION="runs/pusht_scratch/option_weak_cap0p5_s0.pt"

# 1. Re-learn option model and d_H in imagination under weakened controller
echo "Training O_weak and d_H_weak in imagination..."
python -m leom.train_option \
  --task pusht \
  --lewm runs/pusht_scratch/lewm \
  --latents latents/pusht_scratch.pt \
  --heads runs/pusht_scratch/heads_s0.pt \
  --init "$INIT_OPTION" \
  --out "$WEAK_OPTION" \
  --controller weak \
  --weak-cap 0.5 \
  --chained-hops 25000 \
  --chain-len 2 \
  --seed 0

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/pusht

SUBGOAL_CKPT="runs/pusht_scratch/subgoal_s0.pt"

# 2. Evaluate flat weakened controller pi_weak
echo "Evaluating Flat weakened controller pi_weak..."
python -m leom.evaluate \
  --task pusht \
  --method pi \
  --lewm runs/pusht_scratch/lewm \
  --latents latents/pusht_scratch.pt \
  --heads runs/pusht_scratch/heads_s0.pt \
  --weak-cap 0.5 \
  --goal-offset 100 \
  --budget 200 \
  --num-eval 100 \
  --seed 0 \
  --tag "flat_pi_weak_cap0p5_s0"

# 3. Evaluate Hierarchical search with data-time metric (Hilbert) vs weakened controller
echo "Evaluating Hierarchical with data-time metric (Hilbert) under weakened controller..."
python -m leom.evaluate \
  --task pusht \
  --method hier \
  --lewm runs/pusht_scratch/lewm \
  --latents latents/pusht_scratch.pt \
  --heads runs/pusht_scratch/heads_s0.pt \
  --option "$WEAK_OPTION" \
  --cost hilbert \
  --weak-cap 0.5 \
  --w-dist 4 \
  --search learned \
  --subgoal "$SUBGOAL_CKPT" \
  --min-hop-dist 8.79832 \
  --goal-offset 100 \
  --budget 200 \
  --num-eval 100 \
  --seed 0 \
  --tag "hilbert_weak_cap0p5_s0"

# 4. Evaluate Hierarchical search with controller-time metric (d_H_weak) adapted to weakened controller
echo "Evaluating Hierarchical with controller-time metric (d_H_weak) under weakened controller..."
python -m leom.evaluate \
  --task pusht \
  --method hier \
  --lewm runs/pusht_scratch/lewm \
  --latents latents/pusht_scratch.pt \
  --heads runs/pusht_scratch/heads_s0.pt \
  --option "$WEAK_OPTION" \
  --cost dH \
  --weak-cap 0.5 \
  --w-dist 4 \
  --search learned \
  --subgoal "$SUBGOAL_CKPT" \
  --min-hop-dist 8.79832 \
  --goal-offset 100 \
  --budget 200 \
  --num-eval 100 \
  --seed 0 \
  --tag "dh_weak_cap0p5_s0"

echo "=========================================="
echo "Controller swap experiment completed!"
echo "Date: $(date)"
echo "=========================================="
