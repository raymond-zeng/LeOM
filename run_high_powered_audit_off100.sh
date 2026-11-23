#!/bin/bash
#SBATCH --job-name=audit-off100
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
echo "High-Powered 1,000-Episode Audit (Offset 100)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

LAT="latents/pusht_scratch.pt"
HEADS="runs/pusht_scratch/heads_s0.pt"
SUB="runs/pusht_scratch/subgoal_s0.pt"
OPT_HILBERT="runs/pusht_scratch/option_pr1_s0.pt"
OPT_DH="runs/pusht_scratch/option_dh_fixed_s0.pt"

export LEOM_RESULTS=results/audit_1000

COMMON=(
  --task pusht
  --lewm runs/pusht_scratch/lewm
  --latents "$LAT"
  --heads "$HEADS"
  --goal-offset 100
  --budget 200
  --num-eval 1000
  --seed 0
  --eval-split val
)

# 1. Direct Flat Policy pi
echo "1/7: Evaluating Flat pi on 1,000 held-out episodes..."
python -m leom.evaluate "${COMMON[@]}" \
  --method pi \
  --tag "audit_off100_flat_pi_s0"

# 2. Proposer-Only Generator Baseline (HIQL / SAGE generator arm, no option model/search)
echo "2/7: Evaluating Proposer-Only Baseline on 1,000 held-out episodes..."
python -m leom.evaluate "${COMMON[@]}" \
  --method proposer \
  --subgoal "$SUB" \
  --snap 8 \
  --tag "audit_off100_proposer_only_s0"

# 3. Certified Landing: Hilbert (w=4.0, full option model & reachability certification)
echo "3/7: Evaluating LeOM (Hilbert, w=4.0, score=landing, w_fail=5.0) on 1,000 held-out episodes..."
python -m leom.evaluate "${COMMON[@]}" \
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
  --tag "audit_off100_landing_hilbert_w4p0_s0"

# 4. Certified Landing: Fixed d_H (w=1.0, hinge lower-bound)
echo "4/7: Evaluating LeOM (Fixed d_H, w=1.0, score=landing, w_fail=5.0) on 1,000 held-out episodes..."
python -m leom.evaluate "${COMMON[@]}" \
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
  --tag "audit_off100_landing_dh_w1p0_s0"

# 5. Blind Commanded Scoring (score=commanded: plans where c is commanded, ignores landing/reachability)
echo "5/7: Evaluating Blind Commanded Scoring on 1,000 held-out episodes..."
python -m leom.evaluate "${COMMON[@]}" \
  --method hier \
  --option "$OPT_HILBERT" \
  --cost hilbert \
  --w-dist 4 \
  --score commanded \
  --search learned \
  --subgoal "$SUB" \
  --snap 8 \
  --min-hop-dist 5 \
  --tag "audit_off100_commanded_hilbert_w4p0_s0"

# 6. Zero Failure Penalty (w_fail=0: tests whether reachability certification contributes)
echo "6/7: Evaluating Zero Failure Penalty (w_fail=0) on 1,000 held-out episodes..."
python -m leom.evaluate "${COMMON[@]}" \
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
  --tag "audit_off100_wfail0_hilbert_w4p0_s0"

# 7. Un-snapped Proposals (snap=0: continuous off-manifold proposals)
echo "7/7: Evaluating Raw Proposals (snap=0) on 1,000 held-out episodes..."
python -m leom.evaluate "${COMMON[@]}" \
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
  --tag "audit_off100_snap0_hilbert_w4p0_s0"

echo "=========================================="
echo "High-Powered Audit Completed!"
echo "Date: $(date)"
echo "=========================================="
