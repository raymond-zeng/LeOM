#!/bin/bash
#SBATCH --job-name=claim-a-ablation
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
echo "Claim A Ablation: score='commanded' vs 'progress' vs 'landing'"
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
  --cost hilbert
  --w-dist 4
  --search learned
  --subgoal "$SUBGOAL_CKPT"
  --min-hop-dist 8.79832
  --goal-offset 100
  --budget 200
  --num-eval 100
)

# 1. score = 'commanded' (ablation: blind search assuming perfect execution)
for SEED in 0 1 2; do
  echo "Evaluating score='commanded' on Seed $SEED..."
  python -m leom.evaluate "${COMMON[@]}" \
    --score commanded \
    --seed "$SEED" \
    --tag "hilbert_w4p0_minhop_score_commanded_s${SEED}"
done

# 2. score = 'progress' (ablation: expected-progress utility)
for SEED in 0 1 2; do
  echo "Evaluating score='progress' on Seed $SEED..."
  python -m leom.evaluate "${COMMON[@]}" \
    --score progress \
    --seed "$SEED" \
    --tag "hilbert_w4p0_minhop_score_progress_s${SEED}"
done

echo "=========================================="
echo "Claim A ablation completed!"
echo "Date: $(date)"
echo "=========================================="
