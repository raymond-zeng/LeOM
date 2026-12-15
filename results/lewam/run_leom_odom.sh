#!/bin/bash
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.log

# Odometry head for the homing finisher, on the released LeWM latents (train split). Run from ~/scratch/LeOM.
set -euo pipefail
cd "$HOME/scratch/LeOM"
export PYTHONUNBUFFERED=1
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
source .venv/bin/activate
export LEOM_RESULTS=results/lewam_cmp
python -m leom.train_odom --task pusht --latents latents/pusht.pt --out runs/pusht/odom_s0.pt --seed 0
