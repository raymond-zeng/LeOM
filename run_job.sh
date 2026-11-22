#!/bin/bash
#SBATCH --job-name=leom-pusht-scratch
#SBATCH --partition=ice-bw-gpu
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=%x-%j.log

set -e

cd "$SLURM_SUBMIT_DIR"

module load python/3.12
module load cuda/13.0

# Use the environment created by uv sync
source .venv/bin/activate

# Run the pipeline
TASK=pusht ./run_cluster.sh 

