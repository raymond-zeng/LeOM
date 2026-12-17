#!/bin/bash
set -euo pipefail
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
py=.venv/bin/python
arms=(flat1 flat8 stale adapted control render)
export ARM=${1:-${arms[$SLURM_ARRAY_TASK_ID]}}
export LEOM_RESULTS=phase1/eval/$ARM
common=(--task pusht --latents latents/pusht.pt --lewm quentinll/lewm-pusht --seed 0 --pair-seed 0 --split-manifest splits/pusht-v1.json --device cuda --goal-offset 150 --budget 300 --num-eval 1000 --eval-split val --eps 10.21 --heads replication/heads_flow_pi_s0.pt --tag "$ARM")
case "$ARM" in
flat1) "$py" -m leom.evaluate "${common[@]}" --method pi --pi-samples 1;;
flat8) "$py" -m leom.evaluate "${common[@]}" --method pi --pi-samples 8 --pi-select-radius 12;;
control|render|render_fixed) "$py" -m scripts.phase1_eval "${common[@]}" --method pi --pi-samples 1 --trace;;
*)
  case "$ARM" in
  stale) opt=replication/option_fm_s0.pt;;
  adapted) opt=replication/option_flow_pi_T8_s0.pt;;
  *) exit 2;;
  esac
  "$py" -m leom.evaluate "${common[@]}" --method hier --option "$opt" --cost hilbert --w-dist 4 --search learned --subgoal runs/pusht/subgoal_fm_s0.pt --snap 0 --mix-bank 0 --no-fallback --p-direct 0 --min-hop-dist 5 --goal-snap --pi-samples 8 --pi-select-radius 12
esac
