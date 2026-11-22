#!/bin/bash
#SBATCH --job-name=leom-dh-sweep
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

# Keep sweep results separate
export LEOM_RESULTS=results/dh_weight_sweep

echo "Starting dH planning weight sweep"
echo "Job: $SLURM_JOB_ID"
echo "Commit: $(git rev-parse HEAD)"

COMMON=(
  --task pusht
  --method hier
  --lewm runs/pusht_scratch/lewm
  --latents latents/pusht_scratch.pt
  --heads runs/pusht_scratch/heads_s0.pt
  --option runs/pusht_scratch/option_pr1_s0.pt
  --goal-offset 100
  --budget 200
  --num-eval 100
  --seed 0
  --cost dH
)

for W in 0.5 1.0 2.0 4.0; do
    echo "================================"
    echo "Evaluating dH with w_dist=$W"
    echo "================================"

    python -m leom.evaluate \
      "${COMMON[@]}" \
      --w-dist "$W" \
      --tag "dh_w${W//./p}"

done

echo "Weight sweep completed"

