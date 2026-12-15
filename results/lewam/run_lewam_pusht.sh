#!/bin/bash
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH --exclude=atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0,atl1-2-03-021-36-0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

# LeWAM (released lewam-pusht checkpoint) on PushT.
#   STAGE=smoke                     reproduction gate at offset 25 + a small long-offset timing run
#   STAGE=pairs MODE=policy|plan OFF=<offset> [SUBSET=n] [CHUNK=n] [PAIRS_FILE=json] [EXEC=n]
#                                   LeOM's validation pairs at that offset, budget 2x offset.
#                                   PAIRS_FILE overrides the pairs; EXEC is the planner's actions per
#                                   replan (default 25, the long-horizon setting; 5 at offset 25)
set -euo pipefail
cd "$HOME/scratch/lewam"
export MUJOCO_GL=egl SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1
export STABLEWM_HOME="$HOME/scratch/lewam_home"
module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

RESULTS="$HOME/scratch/lewam_results"
LEOM_EPS="$HOME/scratch/LeOM/results/om_ablation/pusht/episodes"
POLICY=(--config-name pusht policy=lewam-pusht)
# the long-horizon planner setting of docs/REPRODUCE.md: gradient planner, 25 actions per replan
GRAD=(eval.mode=lewam_plan eval.plan_mode=grad eval.grad_all_k=true eval.grad_tr=0.01 eval.grad_steps=5)

pairs_file() { echo "$LEOM_EPS/hier_ctl_om_fm_hilbert_landing_nofb_off${1}_s0_s0.json"; }

case "${STAGE:?}" in
smoke)
    # 1. their script, untouched, reactive policy at their protocol (published 85.3 +- 5.0 over seeds 42, 0, 1)
    python scripts/eval_lewam.py "${POLICY[@]}" seed=42 eval.mode=lewam_policy
    # 2. the wrapper on the same draw: must give the same count as 1
    OUT="$RESULTS/smoke/policy_off25_theirdraw.json" CHUNK=50 MIN_SR=70 \
        python scripts/eval_pairs.py "${POLICY[@]}" seed=42 eval.mode=lewam_policy
    # 3. gradient planner at their protocol (published 98.7 +- 1.2)
    OUT="$RESULTS/smoke/plan_off25_theirdraw.json" CHUNK=50 MIN_SR=90 \
        python scripts/eval_pairs.py "${POLICY[@]}" seed=42 "${GRAD[@]}" eval.exec_actions=5
    # 4. timing and memory of the long-offset runs on a few of our pairs
    for MODE in policy plan; do
        ARGS=(eval.mode=lewam_policy); [ "$MODE" = plan ] && ARGS=("${GRAD[@]}" eval.exec_actions=25)
        OUT="$RESULTS/smoke/${MODE}_off150_n16.json" PAIRS="$(pairs_file 150)" SUBSET=16 CHUNK=16 \
            python scripts/eval_pairs.py "${POLICY[@]}" seed=42 "${ARGS[@]}" \
            eval.goal_offset_steps=150 eval.eval_budget=300
    done
    ;;
pairs)
    OFF="${OFF:?}"; MODE="${MODE:?}"
    ARGS=(eval.mode=lewam_policy); [ "$MODE" = plan ] && ARGS=("${GRAD[@]}" eval.exec_actions="${EXEC:-25}")
    OUT="$RESULTS/pusht/${MODE}_off${OFF}.json" PAIRS="${PAIRS_FILE:-$(pairs_file "$OFF")}" \
        SUBSET="${SUBSET:-0}" CHUNK="${CHUNK:-100}" \
        python scripts/eval_pairs.py "${POLICY[@]}" seed=42 "${ARGS[@]}" \
        eval.goal_offset_steps="$OFF" eval.eval_budget="$((2 * OFF))"
    ;;
*) echo "unknown STAGE=$STAGE" >&2; exit 2 ;;
esac
