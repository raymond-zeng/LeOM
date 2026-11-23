#!/bin/bash
#SBATCH --job-name=stage4-tworoom
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

echo "=========================================="
echo "Stage 4: TwoRoom Multi-Task Expansion"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

mkdir -p latents runs/tworoom results/undiscounted_eval/tworoom

CKPT="quentinll/lewm-tworooms"
LAT="latents/tworoom.pt"
HEADS="runs/tworoom/heads_s0.pt"
SUB="runs/tworoom/subgoal_s0.pt"
OPT="runs/tworoom/option_dh_fixed_s0.pt"

# 1. Encode latents
if [ ! -f "$LAT" ]; then
  echo "Encoding TwoRoom dataset through released LeWM..."
  python -m leom.encode --task tworoom --lewm "$CKPT" --out "$LAT"
else
  echo "Latents already cached at $LAT"
fi

# 2. Train Phase 1 heads (pi, d_psi, Hilbert, IDM, ensemble)
if [ ! -f "$HEADS" ]; then
  echo "Training Phase 1 heads on TwoRoom..."
  python -m leom.train_heads --task tworoom --lewm "$CKPT" --latents "$LAT" --out "$HEADS" --seed 0
else
  echo "Heads already trained at $HEADS"
fi

# 3. Train learned subgoal proposer
if [ ! -f "$SUB" ]; then
  echo "Training learned subgoal proposer on TwoRoom..."
  python -m leom.train_subgoal --task tworoom --latents "$LAT" --out "$SUB" --seed 0
else
  echo "Subgoal head already trained at $SUB"
fi

# 4. Train Option Model & Fixed d_H in imagination
if [ ! -f "$OPT" ]; then
  echo "Training Option Model & Fixed d_H in imagination on TwoRoom..."
  python -m leom.train_option \
    --task tworoom \
    --lewm "$CKPT" \
    --latents "$LAT" \
    --heads "$HEADS" \
    --out "$OPT" \
    --subgoal "$SUB" \
    --chained-hops 25000 \
    --chain-len 2 \
    --seed 0
else
  echo "Option model already trained at $OPT"
fi

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/tworoom

# 5. Evaluate TwoRoom across offsets (off50, off75)
for off in 50 75; do
  B=$((2 * off))
  COMMON=(
    --task tworoom
    --lewm "$CKPT"
    --latents "$LAT"
    --heads "$HEADS"
    --goal-offset "$off"
    --budget "$B"
    --num-eval 100
    --seed 0
  )

  echo "Evaluating Flat pi at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method pi \
    --tag "stage4_tworoom_flat_pi_off${off}_s0"

  echo "Evaluating Oracle ceiling at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method oracle \
    --spacing 2 \
    --tag "stage4_tworoom_oracle_off${off}_s0"

  echo "Evaluating LeOM (Hilbert, w=4.0) at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost hilbert \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --tag "stage4_tworoom_hilbert_w4p0_off${off}_s0"

  echo "Evaluating LeOM (Fixed d_H, w=4.0) at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost dH \
    --w-dist 4 \
    --search learned \
    --subgoal "$SUB" \
    --tag "stage4_tworoom_dh_w4p0_off${off}_s0"

  echo "Evaluating LeOM (Fixed d_H, w=1.0) at off$off..."
  python -m leom.evaluate "${COMMON[@]}" \
    --method hier \
    --option "$OPT" \
    --cost dH \
    --w-dist 1 \
    --search learned \
    --subgoal "$SUB" \
    --tag "stage4_tworoom_dh_w1p0_off${off}_s0"
done

echo "=========================================="
echo "Stage 4 (TwoRoom) completed!"
echo "Date: $(date)"
echo "=========================================="
