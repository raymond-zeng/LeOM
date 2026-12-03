#!/usr/bin/env bash
# Submit chained Slurm dependency DAGs for Flow Matching subgoal experiments on ICE.
# Usage: ./submit_flow_ice.sh [pusht] [cube] [tworoom]   (default: all three)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

TASKS=("$@")
[ ${#TASKS[@]} -eq 0 ] && TASKS=(pusht cube tworoom)

sub() {
  local name="$1"; shift
  local extra=()
  while [[ $# -gt 0 && "$1" == -* ]]; do
    extra+=("$1"); shift
  done
  local stage="$1"
  local jid
  jid=$(sbatch --parsable --job-name="$name" "${extra[@]}" run_flow_released.sh "$stage")
  echo "  submitted $name ($stage) -> job $jid" >&2
  echo "$jid"
}

for t in "${TASKS[@]}"; do
  echo "=== Queuing $t ==="
  case "$t" in
    pusht)
      j_prep=$(sub fm-pusht-prep --time=02:00:00 pusht_prep)
      j_opt=$(sub fm-pusht-opt --dependency=afterok:$j_prep --time=02:00:00 pusht_option)
      sub fm-pusht-e100m --dependency=afterok:$j_opt --time=02:00:00 pusht_eval_100_mlp >/dev/null
      sub fm-pusht-e100f --dependency=afterok:$j_opt --time=02:00:00 pusht_eval_100_fm >/dev/null
      sub fm-pusht-e150m --dependency=afterok:$j_opt --time=02:00:00 pusht_eval_150_mlp >/dev/null
      sub fm-pusht-e150f --dependency=afterok:$j_opt --time=02:00:00 pusht_eval_150_fm >/dev/null
      j_aniso=$(sub fm-pusht-aniso --dependency=afterok:$j_opt --time=02:00:00 pusht_aniso_train)
      sub fm-pusht-aeval --dependency=afterok:$j_aniso --time=02:00:00 pusht_aniso_eval >/dev/null
      ;;
    cube)
      j_prep=$(sub fm-cube-prep --mem=128G --cpus-per-task=4 --time=03:00:00 cube_prep)
      j_opt=$(sub fm-cube-opt --dependency=afterok:$j_prep --time=02:00:00 cube_option)
      sub fm-cube-e2h --dependency=afterok:$j_opt --time=02:00:00 cube_eval_2h >/dev/null
      sub fm-cube-e1h --dependency=afterok:$j_opt --time=02:00:00 cube_eval_1h >/dev/null
      ;;
    tworoom)
      j_prep=$(sub fm-2r-prep --time=02:00:00 tworoom_prep)
      j_opt=$(sub fm-2r-opt --dependency=afterok:$j_prep --time=02:00:00 tworoom_option)
      sub fm-2r-eval --dependency=afterok:$j_opt --time=02:00:00 tworoom_eval >/dev/null
      j_aniso=$(sub fm-2r-aniso --dependency=afterok:$j_opt --time=02:00:00 tworoom_aniso_train)
      sub fm-2r-aeval --dependency=afterok:$j_aniso --time=02:00:00 tworoom_aniso_eval >/dev/null
      ;;
    *) echo "Unknown task: $t" >&2; exit 1 ;;
  esac
done
