#!/bin/bash
#SBATCH --job-name=dh-fixed-seeds
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/pusht

SUBGOAL_CKPT="runs/pusht_scratch/subgoal_s0.pt"
OPT_CKPT="runs/pusht_scratch/option_dh_fixed_s0.pt"

echo "=========================================="
echo "Evaluating Fixed d_H on Seeds 1 and 2 (w=1.0 and w=4.0)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

COMMON=(
  --task pusht
  --method hier
  --lewm runs/pusht_scratch/lewm
  --latents latents/pusht_scratch.pt
  --heads runs/pusht_scratch/heads_s0.pt
  --option "$OPT_CKPT"
  --cost dH
  --search learned
  --subgoal "$SUBGOAL_CKPT"
  --min-hop-dist 8.79832
  --goal-offset 100
  --budget 200
  --num-eval 100
)

for SEED in 1 2; do
  for W in 1.0 4.0; do
    echo "Evaluating fixed d_H with w_dist=$W on Seed $SEED..."
    python -m leom.evaluate "${COMMON[@]}" \
      --w-dist "$W" \
      --seed "$SEED" \
      --tag "dh_fixed_w${W/./p}_minhop_s${SEED}"
  done
done

echo "=========================================="
echo "Multi-seed Fixed d_H evaluation completed!"
echo "Date: $(date)"
echo "=========================================="
