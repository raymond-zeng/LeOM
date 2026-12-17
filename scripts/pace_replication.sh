#!/bin/bash
# Run only inside a separate staging workspace. Never write to the historical runs.
set -euo pipefail
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
py=.venv/bin/python
base=runs/pusht/heads_s0.pt
sg=runs/pusht/subgoal_fm_s0.pt
mkdir -p replication
common=(--task pusht --latents latents/pusht.pt --lewm quentinll/lewm-pusht --seed 0 --split-manifest splits/pusht-v1.json --device cuda)
export LEOM_RESULTS="replication/$1"
case "$1" in
flow)
  "$py" -m leom.train_heads "${common[@]}" --base "$base" --heads controller --ctrl-kind flow --ctrl-hidden 1024 --ctrl-depth 3 --ctrl-flow-steps 8 --near-k-prob 0.25 --goal-k 16 --steps 50000 --out replication/heads_flow_pi_s0.pt
  "$py" -m leom.train_option "${common[@]}" --heads replication/heads_flow_pi_s0.pt --subgoal "$sg" --T-max 8 --rounds 10 --steps-per-round 4000 --plan-cost hilbert --out replication/option_flow_pi_T8_s0.pt
  ;;
stale)
  "$py" -m leom.train_option "${common[@]}" --heads "$base" --subgoal "$sg" --flow-steps 8 --flow-temp 1.0 --chained-hops 25000 --chain-len 2 --plan-cost dH --out replication/option_fm_s0.pt
  ;;
smoke)
  for stage in anchors verify run; do
    "$py" -m leom.collect_branches --config configs/branches/pusht-replica.json --stage "$stage" --limit 4
  done
  "$py" -m scripts.audit_branches --root results/branches/pusht-replica --limit 4 > branch-audit.json
  ;;
*) exit 2;;
esac
