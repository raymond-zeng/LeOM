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

# One LeOM evaluate row on PushT with the released checkpoints, on the validation split.
#   TAG=<name> OFF=<offset> ARGS="<extra evaluate flags>" [NUM_EVAL=1000] [BUDGET=2*OFF] [HEADS=runs/pusht/heads_s0.pt]
# Results go to results/lewam_cmp. Run from ~/scratch/LeOM.
set -euo pipefail
cd "$HOME/scratch/LeOM"
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
source .venv/bin/activate
export LEOM_RESULTS=results/lewam_cmp
mkdir -p "$LEOM_RESULTS/pusht"
OFF="${OFF:?}"
# shellcheck disable=SC2086
python -m leom.evaluate --task pusht --lewm quentinll/lewm-pusht --latents latents/pusht.pt \
    --heads "${HEADS:-runs/pusht/heads_s0.pt}" --option runs/pusht/option_fm_s0.pt \
    --goal-offset "$OFF" --budget "${BUDGET:-$((2 * OFF))}" --num-eval "${NUM_EVAL:-1000}" --seed 0 \
    --eval-split val --trace --tag "${TAG:?}" ${ARGS:?}
