#!/bin/bash
set -euo pipefail
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
py=.venv/bin/python
collect=("$py" -m leom.collect_branches --config configs/branches/phase1.json)
case "$1" in
anchors) "${collect[@]}" --stage anchors ;;
shard)
  for stage in verify run; do
    "${collect[@]}" --stage "$stage" --num-shards 4 --shard-index "$SLURM_ARRAY_TASK_ID"
  done ;;
audit)
  "$py" -m scripts.phase1_check
  "$py" -m scripts.audit_branches --root phase1/cohort > phase1/branch-audit.json ;;
train)
  names=(matched flow ens)
  name=${names[$SLURM_ARRAY_TASK_ID]}
  opts=()
  case "$name" in
    flow) opts=(--om-kind flow --om-flow-steps 6);;
    ens) opts=(--ensemble 4);;
  esac
  export LEOM_RESULTS=phase1/training/$name
  mkdir -p phase1/models
  "$py" -m leom.train_option --task pusht --latents latents/pusht.pt --lewm quentinll/lewm-pusht --seed 0 --split-manifest splits/pusht-v1.json --device cuda --heads replication/heads_flow_pi_s0.pt --subgoal runs/pusht/subgoal_fm_s0.pt --pi-samples 8 --pi-select-radius 12 --eps 10.21 --T-max 8 --rounds 10 --steps-per-round 4000 --plan-cost hilbert --out "phase1/models/$name.pt" "${opts[@]}" ;;
predict)
  "$py" -m leom.collect_branches --stage predict --config configs/branches/phase1-predict.json
  "$py" -m scripts.phase1_check --exports
  "$py" -m scripts.phase1_scores ;;
*) exit 2;;
esac
