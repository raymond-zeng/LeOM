#!/bin/bash
#SBATCH --job-name=trackB-audit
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
echo "Track B1 ($STAGE): Push-T N=1000 Audit Gaps (commanded_wfail, off150 snap8+gate, off150 snap0 nogate)"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

LEWM="runs/pusht_scratch/lewm"
LAT="latents/pusht_scratch.pt"
HEADS="runs/pusht_scratch/heads_s0.pt"
SUB="runs/pusht_scratch/subgoal_s0.pt"
OPT="runs/pusht_scratch/option_pr1_s0.pt"

export LEOM_RESULTS=results/audit_1000
mkdir -p results/audit_1000/pusht

COMMON_150=(
  --task pusht --lewm "$LEWM" --latents "$LAT" --heads "$HEADS"
  --goal-offset 150 --budget 300 --num-eval 1000 --seed 0 --eval-split val
  --method hier --option "$OPT" --w-dist 4 --search learned --subgoal "$SUB"
  --min-hop-dist 5.0
)

if [ "$STAGE" = "all" ] || [ "$STAGE" = "part1" ]; then
  echo "1/4: Push-T off100 commanded_wfail (N=1000, snap=8)..."
  python -m leom.evaluate \
    --task pusht --lewm "$LEWM" --latents "$LAT" --heads "$HEADS" \
    --goal-offset 100 --budget 200 --num-eval 1000 --seed 0 --eval-split val \
    --method hier --option "$OPT" --cost hilbert --score commanded_wfail \
    --w-dist 4 --w-fail 5 --search learned --subgoal "$SUB" \
    --snap 8 --p-direct 0.0 --min-hop-dist 5.0 \
    --tag "audit_off100_commanded_wfail_n1000"

  echo "2/4: Push-T off150 Hilbert snap=8 + p_direct=0.8 (N=1000)..."
  python -m leom.evaluate "${COMMON_150[@]}" --cost hilbert --snap 8 --p-direct 0.8 \
    --tag "audit_off150_hilbert_w4p0_snap8_direct0p8_s0"
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "part2" ]; then
  echo "3/4: Push-T off150 PR #1 d_H snap=8 + p_direct=0.8 (N=1000)..."
  python -m leom.evaluate "${COMMON_150[@]}" --cost dH --snap 8 --p-direct 0.8 \
    --tag "audit_off150_pr1_dh_w4p0_snap8_direct0p8_s0"

  echo "4/4: Push-T off150 Hilbert snap=0 nogate (N=1000)..."
  python -m leom.evaluate "${COMMON_150[@]}" --cost hilbert --snap 0 --p-direct 0.0 \
    --tag "audit_off150_hilbert_w4p0_snap0_nogate_s0"
fi

echo "=========================================="
echo "Track B1 (Push-T Audit Gaps) Completed!"
echo "Date: $(date)"
echo "=========================================="
