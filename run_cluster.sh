#!/usr/bin/env bash
# The plan's critical path on one GPU, then the Phase 1 / Phase 3 comparisons.
# Usage: TASK=pusht ./run_cluster.sh [stage ...]
#   stages: lewm encode heads subgoal option eval ablate swap lowlevel
#   default: encode heads subgoal option eval, with lewm first when LEWM=scratch
# Low level (LEWM):
#   released   the published checkpoint (default)
#   scratch    train one from random init first (stage lewm: LeWM's recipe, EPOCHS=10 as in its paper), e.g.
#              LEWM=scratch ./run_cluster.sh   (= lewm encode heads subgoal option eval)
#   <run dir>  any trained LeWM, e.g. LEWM=runs/pusht/lowlevel_idm
# Once trained the low level is frozen: the option model describes pi inside a fixed model.
# Training stages (lewm, heads, subgoal, option, lowlevel) keep snapshots plus their latest optimizer state,
# resume when rerun and skip once finished, so a timed-out job can be resubmitted unchanged
# (eval reruns in full). Delete a run's *.state.pt / train_state.pt to retrain it.
# Everything stays in this folder: data/ (datasets, checkpoints), latents/, runs/, results/.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1  # progress reaches the SLURM log as it happens, and survives a kill
TASK=${TASK:-pusht}
SEED=${SEED:-0}
LEWM=${LEWM:-released}
EPOCHS=${EPOCHS:-10}
# uv if present, else whatever python is active (pip install -r requirements.txt)
PY=${PY:-$(command -v uv >/dev/null && echo "uv run python" || echo python)}
RUN="$PY -m"
RELEASED=$($PY -c "from leom.tasks import TASKS; print(TASKS['$TASK']['lewm'] or '')")
case $LEWM in
  released) CKPT=$RELEASED; NAME=$TASK ;;
  scratch)  CKPT=runs/${TASK}_scratch/lewm; NAME=${TASK}_scratch ;;
  *)        CKPT=$LEWM; NAME=${TASK}_$(basename "$LEWM") ;;
esac
[ -n "$CKPT" ] || { echo "$TASK has no released LeWM; use LEWM=scratch"; exit 1; }
# any other low level keeps its own latents, checkpoints and result CSVs (results/scratch/$TASK/...)
[ "$NAME" = "$TASK" ] || export LEOM_RESULTS=${LEOM_RESULTS:-results/${NAME#"${TASK}"_}}
L="--lewm $CKPT"
LAT=latents/$NAME.pt
RUNS=runs/$NAME
HEADS=$RUNS/heads_s$SEED.pt
OPT=$RUNS/option_s$SEED.pt
SUB=$RUNS/subgoal_s$SEED.pt
# the hierarchy plans over commands from the learned proposer (PushT, 3 seeds: +8 / +21 points
# over pi at offsets 100 / 150, within 2 of the oracle); unconstrained search is kept as a row
LEARNED="--search learned --subgoal $SUB"
need_subgoal() { [ -f $SUB ] || { echo "stage $1 needs $SUB: run the subgoal stage first"; exit 1; }; }
DEFAULT="encode heads subgoal option eval"
[ "$LEWM" = scratch ] && DEFAULT="lewm $DEFAULT"  # trains it, or skips once trained
STAGES=${*:-$DEFAULT}
echo "[run] $TASK, LeWM $CKPT, stages: $STAGES"
echo "[run] writing under $PWD: ${LEOM_DATA:-data}/ runs/$NAME/ latents/$NAME.pt ${LEOM_RESULTS:-results}/$TASK/"

for stage in $STAGES; do case $stage in

lewm)  # from-scratch low level, LEWM=scratch only (long; resumes from train_state.pt if rerun)
  [ "$LEWM" = scratch ] || { echo "stage lewm needs LEWM=scratch"; exit 1; }
  $RUN leom.fetch --task $TASK
  $RUN leom.train_lowlevel --task $TASK --arm lewm --epochs $EPOCHS --out $CKPT
  ;;

encode)  # Phase 0 infra: latent cache + base diagnostics (rollout error via probes, saturation)
  [ -f $LAT ] || { $RUN leom.fetch --task $TASK; $RUN leom.encode --task $TASK $L --out $LAT; }
  $RUN leom.diagnose --task $TASK --latents $LAT $L
  ;;

heads)  # Phase 1 on the frozen low level: pi, d_psi, Hilbert, IDM, ensemble
  $RUN leom.train_heads --task $TASK $L --latents $LAT --out $HEADS --seed $SEED
  ;;

subgoal)  # learned subgoal proposer for the planner (evaluate --search learned)
  $RUN leom.train_subgoal --task $TASK --latents $LAT --out $SUB --seed $SEED
  ;;

option)  # Phase 2 critical path: option model + d_H in imagination
  # coverage rounds search with the learned proposer when it has been trained (stage subgoal)
  $RUN leom.train_option --task $TASK $L --latents $LAT --heads $HEADS --out $OPT --seed $SEED \
    $([ -f $SUB ] && echo "--subgoal $SUB")
  ;;

eval)  # Phase 0 ceiling, Phase 1 flat arms, Phase 3 ours, at long offsets
  need_subgoal eval
  for off in 50 100 150; do
    B=$((2 * off))
    COMMON="--task $TASK $L --latents $LAT --heads $HEADS --goal-offset $off --budget $B --num-eval 100 --seed $SEED"
    $RUN leom.evaluate $COMMON --method pi --tag off$off
    $RUN leom.evaluate $COMMON --method cem --cost l2 --tag off${off}_l2
    $RUN leom.evaluate $COMMON --method cem --cost qrl --tag off${off}_qrl
    for k in 1 2 3 5; do $RUN leom.evaluate $COMMON --method oracle --spacing $k --tag off${off}_k$k; done
    $RUN leom.evaluate $COMMON --method hier --option $OPT $LEARNED --tag off$off \
      --save-hops $RUNS/hops_off${off}_s$SEED.pt
    $RUN leom.evaluate $COMMON --method hier --option $OPT --tag off${off}_unconstrained
  done
  # option-model calibration against simulator resets, by hop length
  for k in 1 2 4 8; do
    $RUN leom.evaluate --task $TASK $L --latents $LAT --heads $HEADS --option $OPT --method hops \
      --goal-offset $((5 * k)) --budget $((5 * (k + 2))) --num-eval 200 --seed $SEED --tag hop$k
  done
  ;;

ablate)  # Phase 2 gate + Phase 3 ablations at offset 100 (one factor at a time)
  need_subgoal ablate
  COMMON="--task $TASK $L --latents $LAT --heads $HEADS --option $OPT --goal-offset 100 --budget 200 --num-eval 100 --seed $SEED --method hier $LEARNED"
  # Phase 2 gate: the command search (later --search wins) unconstrained vs restricted to dataset continuations
  $RUN leom.evaluate $COMMON --search unconstrained --tag gate_unconstrained
  $RUN leom.evaluate $COMMON --search restricted --tag gate_restricted
  $RUN leom.evaluate $COMMON --score commanded --tag abl_commanded
  for c in l2 dH qrl ngc; do $RUN leom.evaluate $COMMON --cost $c --tag abl_cost_$c; done  # default: hilbert
  $RUN leom.evaluate $COMMON --p-hi 1.01 --p-lo 1.01 --tag abl_always_search
  $RUN leom.evaluate $COMMON --p-hi 0.0 --tag abl_always_pi
  $RUN leom.evaluate $COMMON --online-finetune 20 --tag abl_realhop_ft
  $RUN leom.evaluate $COMMON --action-noise 0.5 --tag pert_noise
  [ "$TASK" = pusht ] && $RUN leom.evaluate $COMMON --displace 40:30 --tag pert_displace
  for f in 0.01 0.03 0.1; do  # data fraction sweep: retrain heads, proposer and option on the subset
    $RUN leom.train_heads --task $TASK $L --latents $LAT --out $RUNS/heads_f${f}_s$SEED.pt --frac $f --seed $SEED
    $RUN leom.train_subgoal --task $TASK --latents $LAT --out $RUNS/subgoal_f${f}_s$SEED.pt --frac $f --seed $SEED
    $RUN leom.train_option --task $TASK $L --latents $LAT --heads $RUNS/heads_f${f}_s$SEED.pt \
      --subgoal $RUNS/subgoal_f${f}_s$SEED.pt --out $RUNS/option_f${f}_s$SEED.pt --frac $f --seed $SEED
    $RUN leom.evaluate --task $TASK $L --latents $LAT --heads $RUNS/heads_f${f}_s$SEED.pt \
      --option $RUNS/option_f${f}_s$SEED.pt --method hier --search learned --subgoal $RUNS/subgoal_f${f}_s$SEED.pt \
      --goal-offset 100 --budget 200 --num-eval 100 --seed $SEED --frac $f --tag frac$f
  done
  ;;

swap)  # Phase 3 signature: swap the controller, re-learn only O and d_H in imagination, no new data
  need_subgoal swap
  WEAK="--weak-cap 0.5"
  COMMON="--task $TASK $L --latents $LAT --heads $HEADS --method hier $LEARNED --goal-offset 100 --budget 200 --num-eval 100 --seed $SEED"
  $RUN leom.evaluate $COMMON --option $OPT --tag swap_original
  $RUN leom.evaluate $COMMON --option $OPT $WEAK --tag swap_weak_before   # stale option model
  # step-0 row of this run = calibration after the swap, before re-learning
  $RUN leom.train_option --task $TASK $L --latents $LAT --heads $HEADS --init $OPT --controller weak \
    $WEAK --subgoal $SUB --out $RUNS/option_weak_s$SEED.pt --rounds 4 --seed $SEED
  $RUN leom.evaluate $COMMON --option $RUNS/option_weak_s$SEED.pt $WEAK --tag swap_weak_after
  ;;

lowlevel)  # Phase 1 grounding ablation + Phase 1b rollout robustness (long: trains LeWMs)
  for arm in lewm idm dist nosigreg centered; do
    $RUN leom.train_lowlevel --task $TASK --arm $arm --epochs $EPOCHS --out runs/$TASK/lowlevel_$arm
  done
  [ -n "$RELEASED" ] && $RUN leom.train_lowlevel --task $TASK --arm lewm --rollout-steps 5 \
    --context-noise 0.1 --init "$RELEASED" --epochs 10 --out runs/$TASK/lowlevel_lore
  ;;

*) echo "unknown stage $stage"; exit 1 ;;
esac; done
