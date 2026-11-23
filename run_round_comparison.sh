#!/bin/bash
#SBATCH --job-name=dh-rounds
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

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

export LEOM_RESULTS=results/round_comparison
mkdir -p results/round_comparison/pusht

echo "=========================================="
echo "dH Round Audit & Task Performance"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

echo "Running dH metric & constraint audit across rounds..."
python diagnose_dh_rounds.py

SUBGOAL_CKPT="runs/pusht_scratch/subgoal_s0.pt"

COMMON=(
  --task pusht
  --method hier
  --lewm runs/pusht_scratch/lewm
  --latents latents/pusht_scratch.pt
  --heads runs/pusht_scratch/heads_s0.pt
  --cost dH
  --w-dist 4
  --search learned
  --subgoal "$SUBGOAL_CKPT"
  --min-hop-dist 8.79832
  --goal-offset 100
  --budget 200
  --num-eval 100
  --seed 0
)

for R in 7 8 9 10; do
  echo "------------------------------------------"
  echo "Evaluating d_H Round $R with learned search, w_dist=4.0, min_hop_dist=8.798"
  echo "------------------------------------------"
  python -m leom.evaluate "${COMMON[@]}" \
    --option "runs/pusht_scratch/option_pr1_s0.round${R}.pt" \
    --tag "round_${R}_w4p0"
done

echo "=========================================="
echo "All round evaluations completed successfully!"
echo "Date: $(date)"
echo "=========================================="
