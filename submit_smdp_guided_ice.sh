#!/usr/bin/env bash
# Submit ICE A/B jobs for Option-Guided Flow Sampling & SMDP Expectile-TD d_H.
# Usage: ./submit_smdp_guided_ice.sh [guided] [smdp] [controls] [om_ablation]   (default: guided smdp)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

MODES=("$@")
[ ${#MODES[@]} -eq 0 ] && MODES=(guided smdp)

sub() {
  local name="$1"; shift
  local extra=()
  while [[ $# -gt 0 && "$1" == -* ]]; do
    extra+=("$1"); shift
  done
  local stage="$1"
  local jid
  jid=$(sbatch --parsable --job-name="$name" "${extra[@]}" run_smdp_guided.sh "$stage")
  echo "  submitted $name ($stage) -> job $jid" >&2
  echo "$jid"
}

for m in "${MODES[@]}"; do
  case "$m" in
    guided)
      echo "=== Batch A: Zero-Retraining Option-Guided Flow Sampling ==="
      sub gd-pusht-150   --time=02:00:00 pusht_guided_150 >/dev/null
      sub gd-pusht-100   --time=02:00:00 pusht_guided_100 >/dev/null
      sub gd-pusht-aniso --time=02:00:00 pusht_aniso_guided >/dev/null
      sub gd-2r-std      --time=02:00:00 tworoom_guided_std >/dev/null
      sub gd-2r-aniso    --time=02:00:00 tworoom_guided_aniso >/dev/null
      sub gd-cube        --time=02:00:00 cube_guided >/dev/null
      ;;
    smdp)
      echo "=== Batch B: SMDP Expectile-TD d_H (+ Combined Guidance) ==="
      j_pt=$(sub td-pusht-opt --time=02:00:00 pusht_smdp_train)
      sub td-pusht-e100 --dependency=afterok:$j_pt --time=02:00:00 pusht_smdp_e100 >/dev/null
      sub td-pusht-e150 --dependency=afterok:$j_pt --time=02:00:00 pusht_smdp_e150 >/dev/null
      j_pa=$(sub td-pusht-aniso --dependency=afterok:$j_pt --time=02:00:00 pusht_smdp_aniso_train)
      sub td-pusht-aeval --dependency=afterok:$j_pa --time=02:00:00 pusht_smdp_aniso_eval >/dev/null

      j_2r=$(sub td-2r-opt --time=02:00:00 tworoom_smdp_train)
      sub td-2r-eval --dependency=afterok:$j_2r --time=02:00:00 tworoom_smdp_eval >/dev/null

      j_cb=$(sub td-cube-opt --time=02:00:00 cube_smdp_train)
      sub td-cube-eval --dependency=afterok:$j_cb --time=02:00:00 cube_smdp_eval >/dev/null
      ;;
    controls)
      # eval-only, existing checkpoints; never part of the default so it cannot retrain over them
      echo "=== Batch C: fallback / cost-scale controls (eval-only) ==="
      sub ctl-aniso-o50   --time=02:00:00 ctl_pusht_aniso_o50 >/dev/null
      sub ctl-aniso-o100a --time=02:00:00 ctl_pusht_aniso_o100a >/dev/null
      sub ctl-aniso-o100b --time=02:00:00 ctl_pusht_aniso_o100b >/dev/null
      sub ctl-cube        --time=02:00:00 ctl_cube >/dev/null
      sub ctl-pusht-wd    --time=02:00:00 ctl_pusht_std_wdist >/dev/null
      sub ctl-dh-scale    --time=00:20:00 ctl_dh_scale >/dev/null
      ;;
    om_ablation)
      # eval-only, one eval per job (rows batched into one job are what timed out in Batch C)
      echo "=== Batch D: option-model scoring ablation (eval-only) ==="
      for off in 150 100; do
        for arm in landing_nofb landing_wfail0_nofb commanded_wfail_nofb commanded_nofb landing_fb commanded_fb; do
          sub "om-o${off}-${arm//_/-}" --time=02:00:00 "ctl_om_o${off}_${arm}" >/dev/null
        done
      done
      ;;
    *) echo "Unknown mode: $m" >&2; exit 1 ;;
  esac
done
