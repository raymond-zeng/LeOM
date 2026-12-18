#!/bin/bash
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --constraint=L40S
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=preflight/check-%A-%a.log
set -euo pipefail
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
# Submit from stage1_18, with the historical and seedcheck snapshots intact.
i=${SLURM_ARRAY_TASK_ID:?}
dest="$PWD/preflight"
if (( i == 4 )); then
    .venv/bin/python -m scripts.stage1 --arm 17 --output "$dest/historical"
elif (( i < 4 )); then
    cd utility1/seedcheck
    .venv/bin/python -m scripts.stage1 --arm "$((16+i/3))" --plan-seed "$((i%3))" --output "$dest/seed$((i%3))"
else
    cd preflight
    .venv/bin/python -m scripts.error_replay "$i"
fi
