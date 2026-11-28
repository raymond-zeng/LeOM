#!/bin/bash
#SBATCH --job-name=trackA-tworoom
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

export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate
STAGE="${1:-all}"

echo "=========================================="
echo "Track A1 ($STAGE): TwoRoom Fixed eps + PR #1 d_H + Budget=H + Anisotropic Swap"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

CKPT="quentinll/lewm-tworooms"
LAT="latents/tworoom.pt"
HEADS="runs/tworoom/heads_s0.pt"
SUB="runs/tworoom/subgoal_s0.pt"
OPT="runs/tworoom/option_pr1_s0.pt"
OPT_ANISO="runs/tworoom/option_aniso_pr1_x0p2_s0.pt"

# 1 & 2. Train PR #1 Option Model + Evaluate budget=H (part1)
if [ "$STAGE" = "all" ] || [ "$STAGE" = "part1" ]; then
if [ ! -f "$OPT" ]; then
  echo "Training PR #1 Option Model & d_H on TwoRoom (fixed eps)..."
  python -m leom.train_option \
    --task tworoom \
    --lewm "$CKPT" \
    --latents "$LAT" \
    --heads "$HEADS" \
    --subgoal "$SUB" \
    --plan-cost dH \
    --chained-hops 25000 \
    --chain-len 2 \
    --out "$OPT" \
    --seed 0
else
  echo "TwoRoom PR #1 checkpoint already exists at $OPT"
fi

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/tworoom

# 2. Evaluate TwoRoom at budget = H (off50/50, off75/75) on N=500 held-out val episodes
for off in 50 75; do
  COMMON=(
    --task tworoom
    --lewm "$CKPT"
    --latents "$LAT"
    --heads "$HEADS"
    --goal-offset "$off"
    --budget "$off"
    --num-eval 500
    --seed 0
    --eval-split val
  )

  echo "------------------------------------------"
  echo "TwoRoom budget=H (off=$off, B=$off, N=500)..."
  python -m leom.evaluate "${COMMON[@]}" --method pi --tag "tworoom_fix_pi_off${off}_b${off}_s0"
  python -m leom.evaluate "${COMMON[@]}" --method oracle --spacing 2 --tag "tworoom_fix_oracle_off${off}_b${off}_s0"
  python -m leom.evaluate "${COMMON[@]}" --method proposer --subgoal "$SUB" --snap 8 --tag "tworoom_fix_prop_snap8_off${off}_b${off}_s0"
  python -m leom.evaluate "${COMMON[@]}" --method proposer --subgoal "$SUB" --snap 0 --tag "tworoom_fix_prop_snap0_off${off}_b${off}_s0"

  for snap in 0 8; do
    for cost in hilbert dH; do
      python -m leom.evaluate "${COMMON[@]}" \
        --method hier --option "$OPT" --cost "$cost" --w-dist 4 \
        --search learned --subgoal "$SUB" --snap "$snap" --p-direct 0.8 \
        --tag "tworoom_fix_${cost}_w4p0_snap${snap}_direct0p8_off${off}_b${off}_s0"
    done
  done
done
fi

# 3. TwoRoom Anisotropic Swap (v_x^- = 0.2) in imagination with mix-bank=0.5 (part2)
if [ "$STAGE" = "all" ] || [ "$STAGE" = "part2" ]; then
export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/tworoom
if [ ! -f "$OPT_ANISO" ]; then
  echo "Training TwoRoom Anisotropic PR #1 Option Model (v_x^- = 0.2)..."
  python -m leom.train_option \
    --task tworoom \
    --lewm "$CKPT" \
    --latents "$LAT" \
    --heads "$HEADS" \
    --init "$OPT" \
    --subgoal "$SUB" \
    --controller weak \
    --weak-aniso-dim 0 \
    --weak-aniso-scale 0.2 \
    --weak-aniso-sign -1 \
    --chained-hops 25000 \
    --chain-len 2 \
    --plan-cost dH \
    --mix-bank 0.5 \
    --out "$OPT_ANISO" \
    --seed 0
else
  echo "TwoRoom Anisotropic checkpoint already exists at $OPT_ANISO"
fi

COMMON_ANISO=(
  --task tworoom
  --lewm "$CKPT"
  --latents "$LAT"
  --heads "$HEADS"
  --goal-offset 75
  --budget 100
  --num-eval 500
  --seed 0
  --eval-split val
  --weak-aniso-dim 0
  --weak-aniso-scale 0.2
  --weak-aniso-sign -1
)

echo "------------------------------------------"
echo "TwoRoom Anisotropic Swap Eval (off=75, B=100, N=500)..."
python -m leom.evaluate "${COMMON_ANISO[@]}" --method pi --tag "tworoom_aniso_pi_off75_b100_s0"
python -m leom.evaluate "${COMMON_ANISO[@]}" --method proposer --subgoal "$SUB" --snap 8 --tag "tworoom_aniso_prop_snap8_off75_b100_s0"
python -m leom.evaluate "${COMMON_ANISO[@]}" --method hier --option "$OPT" --cost hilbert --w-dist 4 --search learned --subgoal "$SUB" --snap 8 --p-direct 0.8 --tag "tworoom_aniso_stale_hilbert_off75_b100_s0"
python -m leom.evaluate "${COMMON_ANISO[@]}" --method hier --option "$OPT" --cost dH --w-dist 4 --search learned --subgoal "$SUB" --snap 8 --p-direct 0.8 --tag "tworoom_aniso_stale_dh_off75_b100_s0"
python -m leom.evaluate "${COMMON_ANISO[@]}" --method hier --option "$OPT_ANISO" --cost hilbert --w-dist 4 --search learned --subgoal "$SUB" --snap 0 --mix-bank 0.5 --p-direct 0.8 --tag "tworoom_aniso_relearned_hilbert_mix0p5_off75_b100_s0"
python -m leom.evaluate "${COMMON_ANISO[@]}" --method hier --option "$OPT_ANISO" --cost dH --w-dist 4 --search learned --subgoal "$SUB" --snap 0 --mix-bank 0.5 --p-direct 0.8 --tag "tworoom_aniso_relearned_dh_snap0_mix0p5_off75_b100_s0"
python -m leom.evaluate "${COMMON_ANISO[@]}" --method hier --option "$OPT_ANISO" --cost dH --w-dist 4 --search learned --subgoal "$SUB" --snap 8 --mix-bank 0.5 --p-direct 0.8 --tag "tworoom_aniso_relearned_dh_snap8_mix0p5_off75_b100_s0"
fi

echo "=========================================="
echo "Track A1 (TwoRoom Fix + Swap) Completed!"
echo "Date: $(date)"
echo "=========================================="
