#!/bin/bash
#SBATCH --job-name=leom-phase1-diag
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

export LEOM_RESULTS=results/phase1_diagnostics

echo "=========================================="
echo "Phase 1: Arrival Radius & Search Mode Diagnostics"
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "=========================================="

COMMON=(
  --task pusht
  --method hier
  --lewm runs/pusht_scratch/lewm
  --latents latents/pusht_scratch.pt
  --heads runs/pusht_scratch/heads_s0.pt
  --goal-offset 100
  --budget 200
  --num-eval 100
  --seed 0
)

echo "--- Part 1: Arrival Radius Sensitivity (eps sweep) ---"
for MODEL in option_s0 option_pr1_s0; do
  for EPS in 2.19958 4.39916 8.79832; do
    echo "=========================================="
    echo "Evaluating ${MODEL} with eps=${EPS} (w_dist=1)"
    echo "=========================================="
    python -m leom.evaluate \
      "${COMMON[@]}" \
      --option "runs/pusht_scratch/${MODEL}.pt" \
      --cost dH \
      --w-dist 1 \
      --eps "$EPS" \
      --tag "${MODEL}_eps${EPS}"
  done
done

echo "--- Part 2: Search Modes at w_dist=4 ---"
for SEARCH in unconstrained restricted demo; do
  echo "=========================================="
  echo "Evaluating search mode: ${SEARCH} on option_pr1_s0 (w_dist=4, eps=8.79832)"
  echo "=========================================="
  python -m leom.evaluate \
    "${COMMON[@]}" \
    --option runs/pusht_scratch/option_pr1_s0.pt \
    --cost dH \
    --w-dist 4 \
    --eps 8.79832 \
    --search "$SEARCH" \
    --tag "pr1_w4_${SEARCH}"
done

echo "--- Part 3: Oracle Baseline (offset 100) ---"
echo "=========================================="
echo "Evaluating oracle baseline (goal-offset 100, eps=8.79832)"
echo "=========================================="
python -m leom.evaluate \
  --task pusht \
  --method oracle \
  --lewm runs/pusht_scratch/lewm \
  --latents latents/pusht_scratch.pt \
  --heads runs/pusht_scratch/heads_s0.pt \
  --eps 8.79832 \
  --spacing 2 \
  --goal-offset 100 \
  --budget 200 \
  --num-eval 100 \
  --seed 0 \
  --tag oracle_off100_eps8.8

echo "=========================================="
echo "Phase 1 Diagnostics Completed Successfully!"
echo "Date: $(date)"
echo "=========================================="
