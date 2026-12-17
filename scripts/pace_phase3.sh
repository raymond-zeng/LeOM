#!/bin/bash
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --constraint=cuda13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=phase3/eval-%A-%a.log
set -euo pipefail
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
args=(--phase3 --split-manifest splits/pusht-v1.json)
if [[ ${1:-} == fit ]]; then
    args+=(--fit-cross)
else
    args+=(--arm "${SLURM_ARRAY_TASK_ID:?pass an explicit array of Phase 3 indices}")
fi
.venv/bin/python -m scripts.stage1 "${args[@]}"
