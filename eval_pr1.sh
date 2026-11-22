#!/bin/bash
#SBATCH --job-name=leom-dh-eval
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

export LEOM_RESULTS=results/pr1

COMMON=(
  --task pusht
  --lewm runs/pusht_scratch/lewm
  --latents latents/pusht_scratch.pt
  --heads runs/pusht_scratch/heads_s0.pt
  --option runs/pusht_scratch/option_pr1_s0.pt
  --method hier
  --goal-offset 100
  --budget 200
  --num-eval 100
  --seed 0
)

echo "Evaluating new d_H"
python -m leom.evaluate \
  "${COMMON[@]}" \
  --cost dH \
  --w-dist 1 \
  --tag pr1_dh

echo "Evaluating Hilbert"
python -m leom.evaluate \
  "${COMMON[@]}" \
  --cost hilbert \
  --w-dist 4 \
  --tag pr1_hilbert

echo "Both evaluations finished"

