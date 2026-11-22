#!/bin/bash
#SBATCH --job-name=leom-learned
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

export LEOM_RESULTS=results/learned_search
mkdir -p results/learned_search/pusht

echo "=========================================="
echo "Phase 2: Train SubgoalHead & Evaluate Learned Search"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "=========================================="

SUBGOAL_CKPT="runs/pusht_scratch/subgoal_s0.pt"

if [ ! -f "$SUBGOAL_CKPT" ]; then
  echo "--- Step 1: Training SubgoalHead (30k steps) ---"
  python -m leom.train_subgoal \
    --task pusht \
    --latents latents/pusht_scratch.pt \
    --out "$SUBGOAL_CKPT" \
    --steps 30000 \
    --batch 1024 \
    --k-max 8 \
    --goal-max 40 \
    --seed 0
else
  echo "SubgoalHead checkpoint $SUBGOAL_CKPT already exists, skipping training."
fi

COMMON=(
  --task pusht
  --method hier
  --lewm runs/pusht_scratch/lewm
  --latents latents/pusht_scratch.pt
  --heads runs/pusht_scratch/heads_s0.pt
  --option runs/pusht_scratch/option_pr1_s0.pt
  --search learned
  --subgoal "$SUBGOAL_CKPT"
  --goal-offset 100
  --budget 200
  --num-eval 100
  --seed 0
  --eps 8.79832
)

echo "--- Step 2: Evaluating Hilbert with Learned Search ---"
for W in 1.0 4.0; do
  echo "=========================================="
  echo "Hilbert (learned search, w_dist=$W)"
  echo "=========================================="
  python -m leom.evaluate \
    "${COMMON[@]}" \
    --cost hilbert \
    --w-dist "$W" \
    --save-hops "results/learned_search/pusht/hops_hilbert_w${W//./p}.pt" \
    --tag "hilbert_learned_w${W//./p}"
done

echo "--- Step 3: Evaluating d_H with Learned Search ---"
for W in 1.0 4.0; do
  echo "=========================================="
  echo "d_H (learned search, w_dist=$W)"
  echo "=========================================="
  python -m leom.evaluate \
    "${COMMON[@]}" \
    --cost dH \
    --w-dist "$W" \
    --save-hops "results/learned_search/pusht/hops_dh_w${W//./p}.pt" \
    --tag "dh_learned_w${W//./p}"
done

echo "=========================================="
echo "Phase 2 Learned Search Evaluation Completed!"
echo "Date: $(date)"
echo "=========================================="
