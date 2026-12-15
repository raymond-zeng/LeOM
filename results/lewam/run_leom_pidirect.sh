#!/bin/bash
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

# Retrain only pi from the released heads with --near-goal $MODE, probe old and new pi
# offline, then run flat pi at offset 25 on the validation split.
#   [NAME=direct] [MODE=direct|checked] [STEPS=30000] [LR=1e-4]
set -euo pipefail
cd "$HOME/scratch/LeOM"
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
source .venv/bin/activate
export LEOM_RESULTS=results/lewam_cmp
mkdir -p "$LEOM_RESULTS/pusht"
NAME="${NAME:-direct}"
HEADS="runs/pusht/heads_${NAME}_s0.pt"
python -m leom.train_heads --task pusht --lewm quentinll/lewm-pusht --latents latents/pusht.pt \
    --out "$HEADS" --heads controller --base runs/pusht/heads_s0.pt --near-goal "${MODE:-direct}" \
    --steps "${STEPS:-30000}" --lr "${LR:-1e-4}" --seed 0
PYTHONPATH=. python logs/probe_pi_gain.py released=runs/pusht/heads_s0.pt "$NAME=$HEADS"
python -m leom.evaluate --task pusht --lewm quentinll/lewm-pusht --latents latents/pusht.pt \
    --heads "$HEADS" --option runs/pusht/option_fm_s0.pt \
    --goal-offset 25 --budget 50 --num-eval 1000 --seed 0 \
    --eval-split val --trace --tag "pi${NAME}_off25" --method pi
