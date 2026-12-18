#!/bin/bash
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --constraint=L40S
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A-%a.log
set -euo pipefail
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
py=.venv/bin/python
"$py" -c 'import torch; gpu=torch.cuda.get_device_name(); print(gpu); assert "L40S" in gpu'
i=${SLURM_ARRAY_TASK_ID:-0}
tasks=(pusht pusht tworoom tworoom)
task=${tasks[i%4]}
dir=runs/$task
common=(--task "$task" --latents latents/$task.pt --split-manifest splits/$task.json --seed 0 --device cuda)
export LEOM_RESULTS=$dir/logs/$1$i
case "$1" in
base)
  if (( i%2 == 0 )); then
    opts=()
    if [[ $task == pusht ]]; then opts=(--ctrl-kind flow --near-k-prob 0.25); fi
    "$py" -m leom.train_heads "${common[@]}" "${opts[@]}" --steps 50000 --eval-every 5000 --out "$dir/heads.pt"
  else
    "$py" -m leom.train_subgoal "${common[@]}" --kind flow --steps 30000 --out "$dir/subgoal.pt"
  fi ;;
option)
  names=(matched ensemble matched stale)
  opts=()
  if [[ $task == pusht ]]; then
    opts=(--pi-samples 8 --pi-select-radius 12 --eps 10.21 --rounds 10 --steps-per-round 4000 --plan-cost hilbert)
    if (( i == 1 )); then opts+=(--ensemble 4); fi
  else
    elites=(8 32)
    opts=(--controller cem --cem-horizon 4 --cem-samples 32 --cem-iters 2 --cem-elites "${elites[i%2]}"
          --pool 20000 --rounds 5 --steps-per-round 2000 --chained-hops 5000 --chain-len 2
          --dH-loss smdp_td --dH-expectile 0.85 --dH-gamma 0.99 --plan-cost dH --mix-bank 0 --eps 10.719456863403321)
  fi
  "$py" -m leom.train_option "${common[@]}" --T-max 8 --heads "$dir/heads.pt" --subgoal "$dir/subgoal.pt"       "${opts[@]}" --out "$dir/${names[i]}.pt" ;;
evaluate) "$py" -m scripts.study_eval "$i" ;;
oracle) "$py" -m scripts.study_oracle "$2" ;;
*) exit 2 ;;
esac
