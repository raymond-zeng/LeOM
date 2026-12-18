#!/bin/bash
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --constraint=L40S
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=phase3/seed-%A-%a.log
set -euo pipefail
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
# Raw K=1 seed zero, raw K=5 seeds 0/1/2 and calibrated K=5 seeds 1/2.
arms=(19 27 27 27 24 24)
seeds=(0 0 1 2 1 2)
i=${SLURM_ARRAY_TASK_ID:?}
.venv/bin/python -m scripts.stage1 --phase3 --arm "${arms[i]}" --plan-seed "${seeds[i]}" --output "seed${seeds[i]}"
