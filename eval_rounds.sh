#!/bin/bash
#SBATCH --job-name=leom-rounds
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

export LEOM_RESULTS=results/pr1_rounds

for ROUND in 5 6; do
    echo "Evaluating corrected d_H round $ROUND"

    python -m leom.evaluate \
      --task pusht \
      --method hier \
      --lewm runs/pusht_scratch/lewm \
      --latents latents/pusht_scratch.pt \
      --heads runs/pusht_scratch/heads_s0.pt \
      --option runs/pusht_scratch/option_pr1_s0.round${ROUND}.pt \
      --cost dH \
      --w-dist 1 \
      --goal-offset 100 \
      --budget 200 \
      --num-eval 100 \
      --seed 0 \
      --tag pr1_round${ROUND}

done

echo "Intermediate checkpoint evaluations completed"

