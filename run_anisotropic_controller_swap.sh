#!/bin/bash
#SBATCH --job-name=aniso-swap
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

echo "=========================================="
echo "Step 4: Anisotropic Controller Swap Experiment"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

LEWM="runs/pusht_scratch/lewm"
LAT="latents/pusht_scratch.pt"
HEADS="runs/pusht_scratch/heads_s0.pt"
SUB="runs/pusht_scratch/subgoal_s0.pt"
OPT_STALE_HILBERT="runs/pusht_scratch/option_pr1_s0.pt"
OPT_STALE_DH="runs/pusht_scratch/option_dh_fixed_s0.pt"
OPT_ANISO="runs/pusht_scratch/option_aniso_x0p2_s0.pt"

# 1. Train re-learned Option Model & d_H in imagination with anisotropic controller (v_x^- = 0.2)
if [ ! -f "$OPT_ANISO" ]; then
  echo "Training Re-learned Option Model & d_H under anisotropic controller (v_x^- = 0.2)..."
  python -m leom.train_option \
    --task pusht \
    --lewm "$LEWM" \
    --latents "$LAT" \
    --heads "$HEADS" \
    --out "$OPT_ANISO" \
    --subgoal "$SUB" \
    --controller weak \
    --weak-aniso-dim 0 \
    --weak-aniso-scale 0.2 \
    --weak-aniso-sign -1 \
    --chained-hops 25000 \
    --chain-len 2 \
    --seed 0
else
  echo "Anisotropic option model already trained at $OPT_ANISO"
fi

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/pusht

COMMON=(
  --task pusht
  --lewm "$LEWM"
  --latents "$LAT"
  --heads "$HEADS"
  --goal-offset 100
  --budget 200
  --num-eval 100
  --seed 0
  --eval-split val
  --weak-aniso-dim 0
  --weak-aniso-scale 0.2
  --weak-aniso-sign -1
)

echo "1/7: Evaluating Flat weak pi..."
python -m leom.evaluate "${COMMON[@]}" \
  --method pi \
  --tag "aniso_flat_pi_s0"

echo "2/7: Evaluating Proposer-only weak pi..."
python -m leom.evaluate "${COMMON[@]}" \
  --method proposer \
  --subgoal "$SUB" \
  --snap 8 \
  --tag "aniso_proposer_only_s0"

echo "3/7: Evaluating Stale Option Model + Hilbert..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT_STALE_HILBERT" \
  --cost hilbert \
  --w-dist 4 \
  --search learned \
  --subgoal "$SUB" \
  --min-hop-dist 8.79832 \
  --tag "aniso_stale_hilbert_w4p0_s0"

echo "4/7: Evaluating Stale Option Model + Fixed d_H..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT_STALE_DH" \
  --cost dH \
  --w-dist 4 \
  --search learned \
  --subgoal "$SUB" \
  --min-hop-dist 8.79832 \
  --tag "aniso_stale_dh_w4p0_s0"

echo "5/7: Evaluating Re-learned Option Model + Hilbert..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT_ANISO" \
  --cost hilbert \
  --w-dist 4 \
  --search learned \
  --subgoal "$SUB" \
  --min-hop-dist 8.79832 \
  --tag "aniso_relearned_hilbert_w4p0_s0"

echo "6/7: Evaluating Re-learned Option Model + Fixed d_H (w=4.0)..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT_ANISO" \
  --cost dH \
  --w-dist 4 \
  --search learned \
  --subgoal "$SUB" \
  --min-hop-dist 8.79832 \
  --tag "aniso_relearned_dh_w4p0_s0"

echo "7/7: Evaluating Re-learned Option Model + Fixed d_H (w=1.0)..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT_ANISO" \
  --cost dH \
  --w-dist 1 \
  --search learned \
  --subgoal "$SUB" \
  --min-hop-dist 8.79832 \
  --tag "aniso_relearned_dh_w1p0_s0"

echo "=========================================="
echo "Anisotropic Controller Swap Completed!"
echo "Date: $(date)"
echo "=========================================="
