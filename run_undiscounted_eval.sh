#!/bin/bash
#SBATCH --job-name=leom-undisc
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12
module load cuda/13.0
source .venv/bin/activate

export LEOM_RESULTS=results/undiscounted_eval
mkdir -p results/undiscounted_eval/pusht

echo "=========================================="
echo "Undiscounted Metric & Min-Hop-Dist Evaluation"
echo "Job ID: $SLURM_JOB_ID"
echo "Date: $(date)"
echo "=========================================="

SUBGOAL_CKPT="runs/pusht_scratch/subgoal_s0.pt"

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
  --eps 8.79832
)

# 1. Test Undiscounted Hilbert (hilbert_linear) vs Raw Hilbert at w=1.0 and w=4.0
echo "--- Step 1: hilbert_linear at w=1.0 and w=4.0 (min_hop_dist=0.0) ---"
for W in 1.0 4.0; do
  echo ">>> Evaluating hilbert_linear (w_dist=$W, min_hop_dist=0.0)"
  python -m leom.evaluate \
    "${COMMON[@]}" \
    --seed 0 \
    --cost hilbert_linear \
    --w-dist "$W" \
    --min-hop-dist 0.0 \
    --save-hops "results/undiscounted_eval/pusht/hops_hilbertlinear_w${W//./p}_s0.pt" \
    --tag "hilbertlinear_w${W//./p}_s0"
done

# 2. Test Min-Hop-Dist filtering (min_hop_dist = 8.79832) on hilbert and hilbert_linear
echo "--- Step 2: Min-Hop-Dist filtering (min_hop_dist=8.79832) ---"
echo ">>> Evaluating raw hilbert (w_dist=4.0, min_hop_dist=8.79832)"
python -m leom.evaluate \
  "${COMMON[@]}" \
  --seed 0 \
  --cost hilbert \
  --w-dist 4.0 \
  --min-hop-dist 8.79832 \
  --save-hops "results/undiscounted_eval/pusht/hops_hilbert_w4p0_minhop_s0.pt" \
  --tag "hilbert_w4p0_minhop_s0"

echo ">>> Evaluating hilbert_linear (w_dist=1.0, min_hop_dist=8.79832)"
python -m leom.evaluate \
  "${COMMON[@]}" \
  --seed 0 \
  --cost hilbert_linear \
  --w-dist 1.0 \
  --min-hop-dist 8.79832 \
  --save-hops "results/undiscounted_eval/pusht/hops_hilbertlinear_w1p0_minhop_s0.pt" \
  --tag "hilbertlinear_w1p0_minhop_s0"

echo ">>> Evaluating hilbert_linear (w_dist=4.0, min_hop_dist=8.79832)"
python -m leom.evaluate \
  "${COMMON[@]}" \
  --seed 0 \
  --cost hilbert_linear \
  --w-dist 4.0 \
  --min-hop-dist 8.79832 \
  --save-hops "results/undiscounted_eval/pusht/hops_hilbertlinear_w4p0_minhop_s0.pt" \
  --tag "hilbertlinear_w4p0_minhop_s0"

# 3. Test Min-Hop-Dist filtering on d_H
echo "--- Step 3: d_H with Min-Hop-Dist filtering ---"
for W in 1.0 4.0; do
  echo ">>> Evaluating d_H (w_dist=$W, min_hop_dist=8.79832)"
  python -m leom.evaluate \
    "${COMMON[@]}" \
    --seed 0 \
    --cost dH \
    --w-dist "$W" \
    --min-hop-dist 8.79832 \
    --save-hops "results/undiscounted_eval/pusht/hops_dh_w${W//./p}_minhop_s0.pt" \
    --tag "dh_w${W//./p}_minhop_s0"
done

# 4. Multi-seed runs on the key conditions (seeds 1 and 2)
echo "--- Step 4: Multi-seed runs (seeds 1 and 2) ---"
for SEED in 1 2; do
  echo ">>> Seed $SEED: raw hilbert (w_dist=4.0)"
  python -m leom.evaluate \
    "${COMMON[@]}" \
    --seed "$SEED" \
    --cost hilbert \
    --w-dist 4.0 \
    --min-hop-dist 0.0 \
    --tag "hilbert_w4p0_s${SEED}"

  echo ">>> Seed $SEED: hilbert_linear (w_dist=1.0)"
  python -m leom.evaluate \
    "${COMMON[@]}" \
    --seed "$SEED" \
    --cost hilbert_linear \
    --w-dist 1.0 \
    --min-hop-dist 0.0 \
    --tag "hilbertlinear_w1p0_s${SEED}"

  echo ">>> Seed $SEED: hilbert_linear + minhop (w_dist=1.0)"
  python -m leom.evaluate \
    "${COMMON[@]}" \
    --seed "$SEED" \
    --cost hilbert_linear \
    --w-dist 1.0 \
    --min-hop-dist 8.79832 \
    --tag "hilbertlinear_w1p0_minhop_s${SEED}"
done

echo "=========================================="
echo "Undiscounted Evaluation Completed!"
echo "Date: $(date)"
echo "=========================================="
