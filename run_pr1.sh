#!/bin/bash
#SBATCH --job-name=leom-dh-fix
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

cd /storage/ice1/3/1/asingh3003/LeOM

module load python/3.12
module load cuda/13.0

source .venv/bin/activate

echo "Starting PR #1 option retraining"
echo "Job: $SLURM_JOB_ID"
echo "Git commit: $(git rev-parse HEAD)"

nvidia-smi

python -m leom.train_option \
  --task pusht \
  --lewm runs/pusht_scratch/lewm \
  --latents latents/pusht_scratch.pt \
  --heads runs/pusht_scratch/heads_s0.pt \
  --out runs/pusht_scratch/option_pr1_s0.pt \
  --seed 0

echo "PR #1 option training completed"

