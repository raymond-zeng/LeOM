#!/bin/bash
#SBATCH --job-name=cube-pr1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

echo "=========================================="
echo "Cube Stage 4: Retrain PR #1 Option/d_H + Snap=0 & Direct-Goal Gate Eval"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

CKPT="quentinll/lewm-cube"
LAT="latents/cube.pt"
HEADS="runs/cube/heads_s0.pt"
SUB="runs/cube/subgoal_s0.pt"
OPT="runs/cube/option_pr1_s0.pt"

if [ ! -f "$OPT" ]; then
  echo "Training PR #1 Option Model & d_H on Cube..."
  python -m leom.train_option \
    --task cube \
    --lewm "$CKPT" \
    --latents "$LAT" \
    --heads "$HEADS" \
    --subgoal "$SUB" \
    --out "$OPT" \
    --seed 0
else
  echo "PR #1 option model already trained at $OPT"
fi

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/cube

for off in 50 100 150; do
  B=$((2 * off))
  COMMON=(
    --task cube
    --lewm "$CKPT"
    --latents "$LAT"
    --heads "$HEADS"
    --goal-offset "$off"
    --budget "$B"
    --num-eval 100
    --seed 0
    --eval-split val
  )

  echo "------------------------------------------"
  echo "Offset $off: Proposer-Only (snap=0)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method proposer \
    --subgoal "$SUB" \
    --snap 0 \
    --tag "cube_proposer_snap0_off${off}_s0"

  echo "Offset $off: LeOM Hilbert w=4 (snap=0, p_direct=0.8)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost hilbert \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --snap 0 \
    --p-direct 0.8 \
    --tag "cube_pr1_hilbert_w4p0_snap0_direct0p8_off${off}_s0"

  echo "Offset $off: LeOM PR #1 d_H w=4 (snap=0, p_direct=0.8)..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost dH \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --snap 0 \
    --p-direct 0.8 \
    --tag "cube_pr1_dh_w4p0_snap0_direct0p8_off${off}_s0"
done

echo "=========================================="
echo "Cube PR #1 Training & Evaluation Completed!"
echo "Date: $(date)"
echo "=========================================="
