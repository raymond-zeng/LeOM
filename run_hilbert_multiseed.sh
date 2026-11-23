#!/bin/bash
#SBATCH --job-name=hilbert-seeds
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
echo "Hilbert & Hilbert-Linear Multi-Seed (Seeds 1 & 2) Evaluation"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

SUBGOAL_CKPT="runs/pusht_scratch/subgoal_s0.pt"

COMMON=(
  --task pusht
  --method hier
  --lewm runs/pusht_scratch/lewm
  --latents latents/pusht_scratch.pt
  --heads runs/pusht_scratch/heads_s0.pt
  --option runs/pusht_scratch/option_pr1_s0.pt
  --w-dist 4
  --search learned
  --subgoal "$SUBGOAL_CKPT"
  --min-hop-dist 8.79832
  --goal-offset 100
  --budget 200
  --num-eval 100
)

for SEED in 1 2; do
  echo "Evaluating raw Hilbert w_dist=4.0 with min-hop filtering on Seed $SEED..."
  python -m leom.evaluate "${COMMON[@]}" \
    --cost hilbert \
    --seed "$SEED" \
    --tag "hilbert_w4p0_minhop_s${SEED}"

  echo "Evaluating hilbert_linear w_dist=4.0 with min-hop filtering on Seed $SEED..."
  python -m leom.evaluate "${COMMON[@]}" \
    --cost hilbert_linear \
    --seed "$SEED" \
    --tag "hilbertlinear_w4p0_minhop_s${SEED}"
done

echo "=========================================="
echo "Hilbert multi-seed evaluations completed!"
echo "Date: $(date)"
echo "=========================================="
