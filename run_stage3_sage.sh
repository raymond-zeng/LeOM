#!/bin/bash
#SBATCH --job-name=stage3-sage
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
echo "Stage 3: SAGE Comparison on Released LeWM (off150 vs SAGE 64.7%)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

mkdir -p latents runs/pusht results/undiscounted_eval/pusht

CKPT="quentinll/lewm-pusht"
LAT="latents/pusht.pt"
HEADS="runs/pusht/heads_s0.pt"
SUB="runs/pusht/subgoal_s0.pt"
OPT="runs/pusht/option_dh_fixed_s0.pt"

# 1. Encode latents if not already cached
if [ ! -f "$LAT" ]; then
  echo "Encoding Push-T expert dataset through released LeWM..."
  python -m leom.encode --task pusht --lewm "$CKPT" --out "$LAT"
else
  echo "Latents already cached at $LAT"
fi

# 2. Train Phase 1 heads (pi, d_psi, Hilbert, IDM, ensemble)
if [ ! -f "$HEADS" ]; then
  echo "Training Phase 1 heads on released LeWM..."
  python -m leom.train_heads --task pusht --lewm "$CKPT" --latents "$LAT" --out "$HEADS" --seed 0
else
  echo "Heads already trained at $HEADS"
fi

# 3. Train learned subgoal proposer
if [ ! -f "$SUB" ]; then
  echo "Training learned subgoal proposer on released LeWM..."
  python -m leom.train_subgoal --task pusht --latents "$LAT" --out "$SUB" --seed 0
else
  echo "Subgoal head already trained at $SUB"
fi

# 4. Train Option Model & Fixed d_H in imagination
if [ ! -f "$OPT" ]; then
  echo "Training Option Model & Fixed d_H in imagination on released LeWM..."
  python -m leom.train_option \
    --task pusht \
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
mkdir -p results/undiscounted_eval/pusht

# 5. Evaluate apples-to-apples comparison against SAGE at off150 (budget 300)
COMMON=(
  --task pusht
  --lewm "$CKPT"
  --latents "$LAT"
  --heads "$HEADS"
  --goal-offset 150
  --budget 300
  --num-eval 100
  --seed 0
)

echo "Evaluating Flat pi at off150..."
python -m leom.evaluate "${COMMON[@]}" \
  --method pi \
  --tag "stage3_flat_pi_off150_s0"

echo "Evaluating Oracle ceiling (eps=8.8) at off150..."
python -m leom.evaluate "${COMMON[@]}" \
  --method oracle \
  --spacing 2 \
  --eps 8.79832 \
  --tag "stage3_oracle_off150_s0"

echo "Evaluating LeOM (Hilbert, w=4.0, min-hop-dist=8.8) at off150..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT" \
  --cost hilbert \
  --w-dist 4 \
  --search learned \
  --subgoal "$SUB" \
  --min-hop-dist 8.79832 \
  --tag "stage3_hilbert_w4p0_minhop_off150_s0"

echo "Evaluating LeOM (Fixed d_H, w=4.0, min-hop-dist=8.8) at off150..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT" \
  --cost dH \
  --w-dist 4 \
  --search learned \
  --subgoal "$SUB" \
  --min-hop-dist 8.79832 \
  --tag "stage3_dh_w4p0_minhop_off150_s0"

echo "Evaluating LeOM (Fixed d_H, w=1.0, min-hop-dist=8.8) at off150..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT" \
  --cost dH \
  --w-dist 1 \
  --search learned \
  --subgoal "$SUB" \
  --min-hop-dist 8.79832 \
  --tag "stage3_dh_w1p0_minhop_off150_s0"

echo "=========================================="
echo "Stage 3 (SAGE comparison) completed!"
echo "Date: $(date)"
echo "=========================================="
