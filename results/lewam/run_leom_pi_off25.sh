#!/bin/bash
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log

# LeOM's flat pi (released checkpoints) at offset 25, budget 50, on the validation split: the hop-scale
# row LeWAM's action head is paired against. Run from ~/scratch/LeOM.
set -euo pipefail
cd "$HOME/scratch/LeOM"
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
source .venv/bin/activate
export LEOM_RESULTS=results/lewam_cmp
mkdir -p "$LEOM_RESULTS/pusht"
python -m leom.evaluate --task pusht --lewm quentinll/lewm-pusht --latents latents/pusht.pt \
    --heads runs/pusht/heads_s0.pt --goal-offset 25 --budget 50 --num-eval "${NUM_EVAL:-1000}" --seed 0 \
    --eval-split val --trace --method pi --tag pi_off25_s0
ls "$LEOM_RESULTS/pusht/episodes/"
