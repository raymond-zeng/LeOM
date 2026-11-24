#!/usr/bin/env bash
#SBATCH --job-name=cube-eval
#SBATCH --output=cube-eval-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --time=04:00:00
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0

set -euo pipefail

echo "=========================================="
echo "Stage 4: OGBench Cube Benchmark Evaluation"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "=========================================="

module load python/3.12
source /storage/ice1/3/1/asingh3003/LeOM/.venv/bin/activate
cd /storage/ice1/3/1/asingh3003/LeOM

export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/cube

CKPT="quentinll/lewm-cube"
LAT="latents/cube.pt"
HEADS="runs/cube/heads_s0.pt"
SUB="runs/cube/subgoal_s0.pt"
OPT="runs/cube/option_dh_fixed_s0.pt"

# Verify checkpoints exist
for f in "$LAT" "$HEADS" "$SUB" "$OPT"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: Missing required checkpoint $f"
    exit 1
  fi
done

echo "Checkpoints verified. Starting evaluation across offsets 50, 100, 150..."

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
  )

  echo "------------------------------------------"
  echo "Evaluating Flat Policy pi at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method pi \
    --tag "stage4_cube_flat_pi_off${off}_s0"

  echo "Evaluating Oracle Ceiling at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method oracle \
    --spacing 2 \
    --tag "stage4_cube_oracle_off${off}_s0"

  echo "Evaluating Proposer-Only (snap 8) at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method proposer \
    --subgoal "$SUB" \
    --snap 8 \
    --tag "stage4_cube_proposer_off${off}_s0"

  echo "Evaluating LeOM (Hilbert, w=4.0, snap 8) at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost hilbert \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --snap 8 \
    --tag "stage4_cube_hilbert_w4p0_snap8_off${off}_s0"

  echo "Evaluating LeOM Raw Continuous (Hilbert, w=4.0, snap 0) at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost hilbert \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --snap 0 \
    --tag "stage4_cube_hilbert_w4p0_snap0_off${off}_s0"

  echo "Evaluating LeOM Fixed d_H (w=4.0, snap 8) at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost dH \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --snap 8 \
    --tag "stage4_cube_dh_w4p0_off${off}_s0"

  echo "Evaluating LeOM Fixed d_H (w=1.0, snap 8) at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost dH \
    --w-dist 1 \
    --search learned \
    --subgoal "$SUB" \
    --snap 8 \
    --tag "stage4_cube_dh_w1p0_off${off}_s0"
done

echo "=========================================="
echo "Stage 4 Cube Evaluation Completed!"
echo "Date: $(date)"
echo "=========================================="
