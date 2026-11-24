#!/bin/bash
#SBATCH --job-name=audit-rem
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

echo "=========================================="
echo "High-Powered 1,000-Episode Audit (Remaining Arms)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

LEWM="runs/pusht_scratch/lewm"
LAT="latents/pusht_scratch.pt"
HEADS="runs/pusht_scratch/heads_s0.pt"
SUB="runs/pusht_scratch/subgoal_s0.pt"
OPT_HILBERT="runs/pusht_scratch/option_pr1_s0.pt"
OPT_DH="runs/pusht_scratch/option_dh_fixed_s0.pt"

export LEOM_RESULTS=results/audit_1000

COMMON_100=(
  --task pusht
  --lewm "$LEWM"
  --latents "$LAT"
  --heads "$HEADS"
  --goal-offset 100
  --budget 200
  --num-eval 1000
  --seed 0
  --eval-split val
)

echo "4/7 (off100): Evaluating LeOM (Fixed d_H, w=1.0) on 1,000 episodes..."
python -m leom.evaluate "${COMMON_100[@]}" \
  --method hier \
  --option "$OPT_DH" \
  --cost dH \
  --w-dist 1 \
  --score landing \
  --w-fail 5 \
  --search learned \
  --subgoal "$SUB" \
  --snap 8 \
  --min-hop-dist 5 \
  --tag "audit_off100_landing_dh_w1p0_n1000"

echo "5/7 (off100): Evaluating Blind Commanded on 1,000 episodes..."
python -m leom.evaluate "${COMMON_100[@]}" \
  --method hier \
  --option "$OPT_HILBERT" \
  --cost hilbert \
  --w-dist 4 \
  --score commanded \
  --w-fail 5 \
  --search learned \
  --subgoal "$SUB" \
  --snap 8 \
  --min-hop-dist 5 \
  --tag "audit_off100_commanded_n1000"

echo "6/7 (off100): Evaluating Zero Failure Penalty (w_fail=0) on 1,000 episodes..."
python -m leom.evaluate "${COMMON_100[@]}" \
  --method hier \
  --option "$OPT_HILBERT" \
  --cost hilbert \
  --w-dist 4 \
  --score landing \
  --w-fail 0 \
  --search learned \
  --subgoal "$SUB" \
  --snap 8 \
  --min-hop-dist 5 \
  --tag "audit_off100_wfail0_n1000"

echo "7/7 (off100): Evaluating Raw Proposals (snap=0) on 1,000 episodes..."
python -m leom.evaluate "${COMMON_100[@]}" \
  --method hier \
  --option "$OPT_HILBERT" \
  --cost hilbert \
  --w-dist 4 \
  --score landing \
  --w-fail 5 \
  --search learned \
  --subgoal "$SUB" \
  --snap 0 \
  --min-hop-dist 5 \
  --tag "audit_off100_snap0_n1000"

echo "Evaluating off50 Fixed d_H (w=1.0) on 1,000 episodes..."
python -m leom.evaluate \
  --task pusht \
  --lewm "$LEWM" \
  --latents "$LAT" \
  --heads "$HEADS" \
  --goal-offset 50 \
  --budget 100 \
  --num-eval 1000 \
  --seed 0 \
  --eval-split val \
  --method hier \
  --option "$OPT_DH" \
  --cost dH \
  --w-dist 1 \
  --score landing \
  --w-fail 5 \
  --search learned \
  --subgoal "$SUB" \
  --snap 8 \
  --min-hop-dist 5 \
  --tag "audit_off50_landing_dh_w1p0_s0"

for off in 150; do
  B=$((2 * off))
  COMMON_150=(
    --task pusht
    --lewm "$LEWM"
    --latents "$LAT"
    --heads "$HEADS"
    --goal-offset "$off"
    --budget "$B"
    --num-eval 1000
    --seed 0
    --eval-split val
  )

  echo "Evaluating Flat pi at off$off..."
  python -m leom.evaluate "${COMMON_150[@]}" \
    --method pi \
    --tag "audit_off${off}_flat_pi_s0"

  echo "Evaluating Proposer-Only at off$off..."
  python -m leom.evaluate "${COMMON_150[@]}" \
    --method proposer \
    --subgoal "$SUB" \
    --snap 8 \
    --tag "audit_off${off}_proposer_only_s0"

  echo "Evaluating LeOM (Hilbert, w=4.0) at off$off..."
  python -m leom.evaluate "${COMMON_150[@]}" \
    --method hier \
    --option "$OPT_HILBERT" \
    --cost hilbert \
    --w-dist 4 \
    --score landing \
    --w-fail 5 \
    --search learned \
    --subgoal "$SUB" \
    --snap 8 \
    --min-hop-dist 5 \
    --tag "audit_off${off}_landing_hilbert_w4p0_s0"

  echo "Evaluating LeOM (Fixed d_H, w=1.0) at off$off..."
  python -m leom.evaluate "${COMMON_150[@]}" \
    --method hier \
    --option "$OPT_DH" \
    --cost dH \
    --w-dist 1 \
    --score landing \
    --w-fail 5 \
    --search learned \
    --subgoal "$SUB" \
    --snap 8 \
    --min-hop-dist 5 \
    --tag "audit_off${off}_landing_dh_w1p0_s0"
done

echo "=========================================="
echo "Remaining Audit Completed!"
echo "Date: $(date)"
echo "=========================================="
