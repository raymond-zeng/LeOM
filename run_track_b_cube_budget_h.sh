#!/bin/bash
#SBATCH --job-name=trackB-cubeH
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
STAGE="${1:-all}"

echo "=========================================="
echo "Track B2 ($STAGE): Cube Single at SAGE Protocol budget=H (50/100/150)"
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

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/cube

case "$STAGE" in
  all) OFFSETS="50 100 150" ;;
  part1) OFFSETS="50 100" ;;
  part2) OFFSETS="150" ;;
  *) echo "Unknown STAGE=$STAGE"; exit 1 ;;
esac

for off in $OFFSETS; do
  COMMON=(
    --task cube --lewm "$CKPT" --latents "$LAT" --heads "$HEADS"
    --goal-offset "$off" --budget "$off" --num-eval 100 --seed 0 --eval-split val
  )
  echo "------------------------------------------"
  echo "Cube SAGE budget=H (off=$off, B=$off, N=100)..."
  python -m leom.evaluate "${COMMON[@]}" --method pi --tag "cube_sageH_pi_off${off}_s0"
  python -m leom.evaluate "${COMMON[@]}" --method oracle --spacing 2 --tag "cube_sageH_oracle_off${off}_s0"
  python -m leom.evaluate "${COMMON[@]}" --method proposer --subgoal "$SUB" --snap 8 --tag "cube_sageH_prop_snap8_off${off}_s0"
  python -m leom.evaluate "${COMMON[@]}" --method proposer --subgoal "$SUB" --snap 0 --tag "cube_sageH_prop_snap0_off${off}_s0"

  for snap in 0 8; do
    for cost in hilbert dH; do
      python -m leom.evaluate "${COMMON[@]}" \
        --method hier --option "$OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$SUB" --snap "$snap" --p-direct 0.8 \
        --tag "cube_sageH_${cost}_w4p0_snap${snap}_direct0p8_off${off}_s0"
    done
  done
done

echo "=========================================="
echo "Track B2 (Cube budget=H) Completed!"
echo "Date: $(date)"
echo "=========================================="
