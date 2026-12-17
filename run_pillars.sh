#!/bin/bash
#SBATCH --job-name=leom-pillars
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

# ICE one-at-a-time stage runner for the Three Pillars + Finisher-Free FlowActionHead.
# Use submit_pillars_ice.sh to launch one experiment at a time with Slurm dependencies.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs runs/pusht runs/tworoom runs/cube runs/cube_double

export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
export PYTHONUNBUFFERED=1

if command -v module >/dev/null 2>&1; then
  module load cuda/12.9.1 2>/dev/null || module load cuda/13.0.1 2>/dev/null || true
fi
[ -f .venv/bin/activate ] && source .venv/bin/activate

STAGE="${1:?usage: $0 <stage>}"
SEED="${SEED:-0}"

export LEOM_RESULTS="${LEOM_RESULTS:-results/pillars}"
mkdir -p "$LEOM_RESULTS/pusht" "$LEOM_RESULTS/tworoom" "$LEOM_RESULTS/cube" "$LEOM_RESULTS/cube-double"

echo "=========================================="
echo "LeOM Pillars Runner (STAGE=$STAGE, SEED=$SEED)"
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname) | Date: $(date)"
command -v nvidia-smi >/dev/null 2>&1 && echo "GPU: $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "=========================================="

PUSHT_CKPT="${PUSHT_CKPT:-quentinll/lewm-pusht}"
PUSHT_LAT="latents/pusht.pt"
PUSHT_HEADS="runs/pusht/heads_s${SEED}.pt"
PUSHT_SUB_FM="runs/pusht/subgoal_fm_s${SEED}.pt"
PUSHT_OPT_QRL="runs/pusht/option_fm_s${SEED}.pt"

FLOW_HEADS="runs/pusht/heads_flow_pi_s${SEED}.pt"
OPT_FLOW_PI_T8="runs/pusht/option_flow_pi_T8_s${SEED}.pt"
SUB_K16="runs/pusht/subgoal_fm_k16_s${SEED}.pt"
OPT_FLOW_OM_T16="runs/pusht/option_flow_om_T16_s${SEED}.pt"
OPT_RES_DH="runs/pusht/option_res_dH_s${SEED}.pt"
OPT_RES_DH_ANISO="runs/pusht/option_res_dH_aniso_x0p2_s${SEED}.pt"
SUB_CROSS="runs/pusht/subgoal_fm_cross_s${SEED}.pt"

case "$STAGE" in

# ===========================================================================
# Exp 1: Finisher-Free Multimodal FlowActionHead (isolated pi upgrade)
# ===========================================================================
exp1_train_flow_pi)
  python -m leom.train_heads --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --base "$PUSHT_HEADS" --heads controller \
    --ctrl-kind flow --ctrl-hidden 1024 --ctrl-depth 3 --ctrl-flow-steps 8 \
    --near-k-prob 0.25 --goal-k 16 --steps 50000 --seed "$SEED" \
    --out "$FLOW_HEADS"
  ;;

exp1_eval_pi_100|exp1_eval_pi_150)
  OFF="${STAGE#exp1_eval_pi_}"
  BUD=$((2 * OFF))
  for M in 1 8; do
    python -m leom.evaluate --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
      --heads "$FLOW_HEADS" --method pi --pi-samples "$M" \
      --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val \
      --tag "exp1_flow_pi_m${M}_off${OFF}_s${SEED}"
  done
  ;;

exp1_eval_hier_stale_150)
  # Zero-retraining drop-in test: FlowActionHead under existing option_fm_s0 (no finisher)
  python -m leom.evaluate --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$FLOW_HEADS" --method hier --option "$PUSHT_OPT_QRL" --cost hilbert \
    --w-dist 4 --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-snap --pi-samples 8 --pi-select-radius 12.0 \
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "exp1_hier_stale_om_flow_pi_m8_r12_off150_s${SEED}"
  ;;

# ===========================================================================
# Exp 2: Pillar 2A — Re-adapt O to FlowActionHead purely in frozen LeWM (T=8)
# ===========================================================================
exp2_adapt_om_flow_pi)
  python -m leom.train_option --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$FLOW_HEADS" --subgoal "$PUSHT_SUB_FM" \
    --T-max 8 --rounds 10 --steps-per-round 4000 --plan-cost hilbert \
    --seed "$SEED" --out "$OPT_FLOW_PI_T8"
  ;;

exp2_eval_100|exp2_eval_150)
  OFF="${STAGE#exp2_eval_}"
  BUD=$((2 * OFF))
  BASE=(
    --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" --heads "$FLOW_HEADS"
    --method hier --option "$OPT_FLOW_PI_T8" --cost hilbert --w-dist 4
    --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0
    --no-fallback --p-direct 0.0 --min-hop-dist 5.0
    --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val
  )
  # Pure FlowActionHead (M=1, no finisher)
  python -m leom.evaluate "${BASE[@]}" --pi-samples 1 \
    --tag "exp2_adapt_om_flow_pi_m1_off${OFF}_s${SEED}"
  # With goal-snap + world-model-native best-of-8 near goal (still no HomingFinisher!)
  python -m leom.evaluate "${BASE[@]}" --goal-snap --pi-samples 8 --pi-select-radius 12.0 \
    --tag "exp2_adapt_om_flow_pi_m8_r12_gsnap_off${OFF}_s${SEED}"
  ;;

exp2b_gsnap_m1_150)
  # Isolates --goal-snap with pure M=1 FlowActionHead (0 extra predictor FLOPs) + trace
  python -m leom.evaluate --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$FLOW_HEADS" --method hier --option "$OPT_FLOW_PI_T8" --cost hilbert \
    --w-dist 4 --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-snap --pi-samples 1 --trace \
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "exp2b_adapt_om_flow_pi_m1_gsnap_off150_s${SEED}"
  ;;

exp2b_gsnap_m1_odom_150)
  # Checks whether HomingFinisher still adds anything on top of FlowActionHead + goal_snap
  python -m leom.evaluate --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$FLOW_HEADS" --method hier --option "$OPT_FLOW_PI_T8" --cost hilbert \
    --w-dist 4 --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-snap --pi-samples 1 --odom "runs/pusht/odom_s${SEED}.pt" --finish-check model \
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "exp2b_adapt_om_flow_pi_m1_gsnap_odom_off150_s${SEED}"
  ;;

# ===========================================================================
# Exp 3: Pillar 1 — Long Options (T_max=16) + FlowOptionModel + Chained O
# ===========================================================================
exp3_subgoal_k16)
  python -m leom.train_subgoal --task pusht --latents "$PUSHT_LAT" --kind flow \
    --k-max 16 --goal-max 48 --steps 40000 --seed "$SEED" --out "$SUB_K16"
  ;;

exp3_train_flow_om_T16)
  # Uses FLOW_HEADS if present, else falls back to standard PUSHT_HEADS
  H_IN="$FLOW_HEADS"
  [ -f "$H_IN" ] || H_IN="$PUSHT_HEADS"
  python -m leom.train_option --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$H_IN" --subgoal "$SUB_K16" \
    --om-kind flow --om-flow-steps 6 --om-chain-weight 0.5 \
    --T-max 16 --chained-hops 30000 --chain-len 2 \
    --plan-cost hilbert --rounds 10 --steps-per-round 4000 \
    --seed "$SEED" --out "$OPT_FLOW_OM_T16"
  ;;

exp3_eval_100|exp3_eval_150)
  OFF="${STAGE#exp3_eval_}"
  BUD=$((2 * OFF))
  H_IN="$FLOW_HEADS"
  [ -f "$H_IN" ] || H_IN="$PUSHT_HEADS"
  python -m leom.evaluate --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$H_IN" --method hier --option "$OPT_FLOW_OM_T16" --cost hilbert \
    --w-dist 4 --search learned --subgoal "$SUB_K16" --snap 0 --mix-bank 0.0 \
    --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-offset "$OFF" --budget "$BUD" --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "exp3_flow_om_T16_chain_off${OFF}_s${SEED}"
  ;;

# ===========================================================================
# Exp 4: Pillar 2B — Residual d_H + Trajectory-Future SMDP-TD (nominal + shift)
# ===========================================================================
exp4_train_res_dH)
  python -m leom.train_option --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$PUSHT_HEADS" --subgoal "$PUSHT_SUB_FM" \
    --T-max 8 --chained-hops 30000 --chain-len 2 \
    --dH-kind residual --dH-loss smdp_td --dH-p-future 0.25 \
    --plan-cost dH_linear --rounds 10 --steps-per-round 4000 \
    --seed "$SEED" --out "$OPT_RES_DH"
  ;;

exp4_eval_res_dH_150)
  python -m leom.evaluate --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$PUSHT_HEADS" --method hier --option "$OPT_RES_DH" --cost dH_linear \
    --w-dist 4 --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-offset 150 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "exp4_res_dH_smdp_nom_off150_s${SEED}"
  ;;

exp4_train_res_dH_aniso)
  python -m leom.train_option --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$PUSHT_HEADS" --subgoal "$PUSHT_SUB_FM" --init "$OPT_RES_DH" \
    --controller weak --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
    --T-max 8 --chained-hops 30000 --chain-len 2 \
    --dH-kind residual --dH-loss smdp_td --dH-p-future 0.25 \
    --plan-cost dH_linear --rounds 6 --steps-per-round 4000 \
    --seed "$SEED" --out "$OPT_RES_DH_ANISO"
  ;;

exp4_eval_res_dH_aniso)
  # Clean unconfounded eval (no fallback) under anisotropic controller shift
  python -m leom.evaluate --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$PUSHT_HEADS" --method hier --option "$OPT_RES_DH_ANISO" --cost dH_linear \
    --controller head --weak-aniso-dim 0 --weak-aniso-scale 0.2 --weak-aniso-sign -1 \
    --w-dist 4 --search learned --subgoal "$PUSHT_SUB_FM" --snap 0 --mix-bank 0.0 \
    --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
    --goal-offset 100 --budget 300 --num-eval 1000 --seed "$SEED" --eval-split val \
    --tag "exp4_res_dH_smdp_aniso_nofb_off100_s${SEED}"
  ;;

# ===========================================================================
# Exp 5: Pillar 3 — Cross-Episode Stitched Proposer (independent, uses heads_s0)
# ===========================================================================
exp5_train_cross_subgoal)
  python -m leom.train_subgoal --task pusht --latents "$PUSHT_LAT" --kind flow \
    --k-max 8 --goal-max 40 --cross-frac 0.25 --cross-pool 16 \
    --heads "$PUSHT_HEADS" --steps 40000 --seed "$SEED" --out "$SUB_CROSS"
  ;;

exp5_eval_cross_pusht)
  python -m leom.evaluate --task pusht --lewm "$PUSHT_CKPT" --latents "$PUSHT_LAT" \
    --heads "$PUSHT_HEADS" --method hier --option "$PUSHT_OPT_QRL" --cost hilbert \
    --w-dist 4 --search learned --subgoal "$SUB_CROSS" --snap 0 --mix-bank 0.0 \
    --no-fallback --p-direct 0.0 --min-hop-dist 5.0 --cross-episode \
    --budget 300 --num-eval 500 --seed "$SEED" --eval-split val \
    --tag "exp5_cross_pusht_stitched_prop_s${SEED}"
  ;;

# ===========================================================================
# Cube-Double: Pillar 3 multi-stage benchmark (collect -> fine-tune LeWM -> encode)
# ===========================================================================
cd_smoke)
  SMOKE_DIR="/tmp/leom_cd_smoke_$$"
  trap 'rm -rf "$SMOKE_DIR"' EXIT
  python -m leom.collect_cube_double --out "$SMOKE_DIR/ogb_cube_double.lance" \
    --episodes 4 --max-episode-steps 60 --num-envs 2 --seed 0 --overwrite
  python -m leom.train_lowlevel --task cube-double \
    --dataset "$SMOKE_DIR/ogb_cube_double.lance" \
    --init quentinll/lewm-cube --arm lewm --epochs 1 --max-steps 5 \
    --batch 8 --workers 2 --out "$SMOKE_DIR/lewm"
  python -m leom.encode --task cube-double \
    --dataset "$SMOKE_DIR/ogb_cube_double.lance" \
    --lewm "$SMOKE_DIR/lewm" --out "$SMOKE_DIR/latents.pt"
  python -m leom.train_heads --task cube-double --lewm "$SMOKE_DIR/lewm" \
    --latents "$SMOKE_DIR/latents.pt" --ctrl-kind flow \
    --steps 20 --out "$SMOKE_DIR/heads.pt"
  python -m leom.evaluate --task cube-double \
    --dataset "$SMOKE_DIR/ogb_cube_double.lance" \
    --lewm "$SMOKE_DIR/lewm" --latents "$SMOKE_DIR/latents.pt" \
    --heads "$SMOKE_DIR/heads.pt" --method pi \
    --goal-offset 20 --budget 40 --num-eval 2 --eval-split val \
    --no-fallback --tag "cd_smoke_s${SEED}"
  ;;

cd_collect)
  python -m leom.collect_cube_double --episodes "${CD_EPISODES:-5000}" \
    --max-episode-steps "${CD_MAX_STEPS:-200}" --num-envs "${CD_NUM_ENVS:-16}" \
    --policy-type markov_oracle --action-noise 0.1 --seed "$SEED"
  ;;

cd_lewm)
  python -m leom.train_lowlevel --task cube-double \
    --init quentinll/lewm-cube --arm lewm \
    --epochs "${CD_LEWM_EPOCHS:-10}" --batch 128 --workers 6 \
    --seed "$SEED" --out "runs/cube_double/lewm_s${SEED}"
  ;;

cd_encode)
  python -m leom.encode --task cube-double \
    --lewm "runs/cube_double/lewm_s${SEED}" \
    --out "latents/cube_double.pt"
  ;;

cd_heads_flow)
  python -m leom.train_heads --task cube-double \
    --lewm "runs/cube_double/lewm_s${SEED}" --latents "latents/cube_double.pt" \
    --ctrl-kind flow --ctrl-depth 4 --ctrl-flow-steps 6 --ctrl-flow-temp 1.0 \
    --near-k-prob 0.30 --steps 40000 --seed "$SEED" \
    --out "runs/cube_double/heads_flow_pi_s${SEED}.pt"
  ;;

cd_subgoal_k16)
  python -m leom.train_subgoal --task cube-double \
    --latents "latents/cube_double.pt" --kind flow \
    --k-max 16 --goal-max 40 --steps 40000 --seed "$SEED" \
    --out "runs/cube_double/subgoal_fm_k16_s${SEED}.pt"
  ;;

cd_flow_om_T16)
  python -m leom.train_option --task cube-double \
    --lewm "runs/cube_double/lewm_s${SEED}" --latents "latents/cube_double.pt" \
    --heads "runs/cube_double/heads_flow_pi_s${SEED}.pt" \
    --subgoal "runs/cube_double/subgoal_fm_k16_s${SEED}.pt" \
    --controller head --om-kind flow --om-flow-steps 6 --om-depth 3 \
    --T-max 16 --chained-hops 40000 --chain-len 2 --om-chain-weight 0.5 \
    --dH-loss smdp_td --dH-p-future 0.25 --plan-cost hilbert \
    --rounds 2 --steps-per-round 6000 --seed "$SEED" \
    --out "runs/cube_double/option_flow_om_T16_s${SEED}.pt"
  ;;

cd_eval_baselines)
  CD_LEWM="runs/cube_double/lewm_s${SEED}"
  CD_LAT="latents/cube_double.pt"
  CD_HEADS="runs/cube_double/heads_flow_pi_s${SEED}.pt"
  CD_SUB="runs/cube_double/subgoal_fm_k16_s${SEED}.pt"
  for pair in "100:200" "150:250"; do
    off="${pair%%:*}"; bud="${pair##*:}"
    python -m leom.evaluate --task cube-double --lewm "$CD_LEWM" --latents "$CD_LAT" \
      --heads "$CD_HEADS" --method pi --pi-samples 1 --no-fallback \
      --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "cd_flow_pi_m1_off${off}_b${bud}_s${SEED}"
    python -m leom.evaluate --task cube-double --lewm "$CD_LEWM" --latents "$CD_LAT" \
      --heads "$CD_HEADS" --method proposer --subgoal "$CD_SUB" --pi-samples 1 --no-fallback \
      --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "cd_proposer_k16_off${off}_b${bud}_s${SEED}"
  done
  ;;

cd_eval_cem)
  CD_LEWM="runs/cube_double/lewm_s${SEED}"
  CD_LAT="latents/cube_double.pt"
  for pair in "100:200" "150:250"; do
    off="${pair%%:*}"; bud="${pair##*:}"
    python -m leom.evaluate --task cube-double --lewm "$CD_LEWM" --latents "$CD_LAT" \
      --method cem --cost l2 --no-fallback \
      --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "cd_flat_cem_l2_off${off}_b${bud}_s${SEED}"
  done
  ;;

cd_eval_hier)
  CD_LEWM="runs/cube_double/lewm_s${SEED}"
  CD_LAT="latents/cube_double.pt"
  CD_HEADS="runs/cube_double/heads_flow_pi_s${SEED}.pt"
  CD_SUB="runs/cube_double/subgoal_fm_k16_s${SEED}.pt"
  CD_OPT="runs/cube_double/option_flow_om_T16_s${SEED}.pt"
  for pair in "100:200" "150:250"; do
    off="${pair%%:*}"; bud="${pair##*:}"
    python -m leom.evaluate --task cube-double --lewm "$CD_LEWM" --latents "$CD_LAT" \
      --heads "$CD_HEADS" --method hier --option "$CD_OPT" --cost hilbert \
      --w-dist 4 --search learned --subgoal "$CD_SUB" --snap 0 --mix-bank 0.0 \
      --pi-samples 1 --om-temp 0.0 --goal-snap --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
      --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "cd_hier_flow_om_T16_t0_gsnap_off${off}_b${bud}_s${SEED}"
  done
  ;;

cd_eval_hier_nogsnap)
  CD_LEWM="runs/cube_double/lewm_s${SEED}"
  CD_LAT="latents/cube_double.pt"
  CD_HEADS="runs/cube_double/heads_flow_pi_s${SEED}.pt"
  CD_SUB="runs/cube_double/subgoal_fm_k16_s${SEED}.pt"
  CD_OPT="runs/cube_double/option_flow_om_T16_s${SEED}.pt"
  for eps in "0" "5.0"; do
    eps_args=()
    eps_tag="epsdef"
    if [[ "$eps" != "0" ]]; then
      eps_args=(--eps "$eps")
      eps_tag="eps${eps}"
    fi
    for pair in "100:200" "150:250"; do
      off="${pair%%:*}"; bud="${pair##*:}"
      python -m leom.evaluate --task cube-double --lewm "$CD_LEWM" --latents "$CD_LAT" \
        --heads "$CD_HEADS" --method hier --option "$CD_OPT" --cost hilbert \
        --w-dist 4 --search learned --subgoal "$CD_SUB" --snap 0 --mix-bank 0.0 \
        --pi-samples 1 --om-temp 0.0 --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
        "${eps_args[@]}" \
        --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
        --tag "cd_hier_flow_om_T16_t0_nogsnap_${eps_tag}_off${off}_b${bud}_s${SEED}"
    done
  done
  ;;

cd_diagnose)
  CD_LEWM="${CD_LEWM:-runs/cube_double/lewm_s${SEED}}"
  CD_LAT="${CD_LAT:-latents/cube_double.pt}"
  python -m leom.diagnose --task cube-double --latents "$CD_LAT" --lewm "$CD_LEWM" \
    --seed "$SEED" --tag "${CD_DIAG_TAG:-_ep1_s${SEED}}"
  python - "$CD_LAT" "$SEED" <<'PY'
import sys, torch
from leom.data import LatentBuffer
from leom.metrics import fit_probe
from leom.common import pick_device, seed_all

lat_path, seed = sys.argv[1], int(sys.argv[2])
gen = seed_all(seed)
dev = pick_device('auto')
tr = LatentBuffer.load(lat_path, dev, 'train', seed=seed)
va = LatentBuffer.load(lat_path, dev, 'val', seed=seed)
q_tr, q_va = tr.extras['qpos'], va.extras['qpos']
print(f'[cd_probe] qpos shape={tuple(q_tr.shape)} obs shape={tuple(tr.extras["observation"].shape)}')
n = min(len(tr), 200_000)
idx = torch.randperm(len(tr), generator=gen)[:n].to(dev)
# OGBench cube-double qpos: [arm+gripper (0:-14), cube0 pos/quat (-14:-7), cube1 pos/quat (-7:)]
D = q_tr.shape[-1]
slices = {
    'arm_gripper': slice(0, D - 14),
    'cube0_pos': slice(D - 14, D - 11),
    'cube0_quat': slice(D - 11, D - 7),
    'cube1_pos': slice(D - 7, D - 4),
    'cube1_quat': slice(D - 4, D),
}
for name, sl in slices.items():
    y_tr, y_va = q_tr[idx, sl], q_va[:, sl]
    probe = fit_probe(tr.z[idx], y_tr)
    pred = probe(va.z)
    mse = (pred - y_va).pow(2).mean().item()
    var = (y_va - y_va.mean(0, keepdim=True)).pow(2).mean().item()
    r2 = 1.0 - mse / max(var, 1e-12)
    l2 = (pred - y_va).norm(dim=-1).mean().item()
    print(f'[cd_probe] {name:12s} R2={r2:.4f} L2={l2:.4f} (std_norm={(y_va - y_va.mean(0)).norm(dim=-1).mean().item():.4f})')
PY
  ;;

cd_lewm_idm)
  python -m leom.train_lowlevel --task cube-double \
    --init "runs/cube_double/lewm_s${SEED}" --arm idm \
    --epochs "${CD_LEWM_EPOCHS:-3}" --batch 128 --workers 6 \
    --seed "$SEED" --out "runs/cube_double/lewm_idm_s${SEED}"
  ;;

# ===========================================================================
# Visual AntMaze-Medium (OGBench official dataset -> LeWM -> Stage 2 -> Eval)
# ===========================================================================
am_smoke)
  SMOKE_DIR="/tmp/leom_am_smoke_$$"
  trap 'rm -rf "$SMOKE_DIR"' EXIT
  python -m leom.fetch_ogbench_antmaze \
    --dataset visual-antmaze-medium-navigate-v0-val \
    --max-episodes 4 --out "$SMOKE_DIR/ogb_visual_antmaze_medium.lance" --overwrite
  python - "$SMOKE_DIR/ogb_visual_antmaze_medium.lance" <<'PY'
import sys, numpy as np, stable_worldmodel as swm
from leom.antmaze_env import register_antmaze
from leom.tasks import TASKS

register_antmaze()
ds = swm.data.LanceDataset(sys.argv[1])
ep0 = ds.load_episode(0)
t = TASKS['antmaze-medium']
env = swm.World(t['env_name'], num_envs=1, image_shape=t['image_shape'], max_episode_steps=100, **t['env_kwargs'])
env.reset()
single = env.envs.envs[0].unwrapped
single.set_state(ep0['qpos'][0], ep0['qvel'][0])
single.set_goal(goal_xy=ep0['pos_agent'][20])
rendered = single.render()  # (64, 64, 3)
ds_px = np.asarray(ep0['pixels'][0])
if ds_px.ndim == 3 and ds_px.shape[0] == 3:
    ds_px = np.transpose(ds_px, (1, 2, 0))
mae = np.abs(rendered.astype(np.float32) - ds_px.astype(np.float32)).mean()
print(f'[am_smoke] render shape={rendered.shape} ds shape={ds_px.shape} MAE={mae:.2f}/255')
PY
  python -m leom.train_lowlevel --task antmaze-medium \
    --dataset "$SMOKE_DIR/ogb_visual_antmaze_medium.lance" \
    --arm lewm --epochs 1 --max-steps 5 \
    --batch 8 --workers 2 --out "$SMOKE_DIR/lewm"
  python -m leom.encode --task antmaze-medium \
    --dataset "$SMOKE_DIR/ogb_visual_antmaze_medium.lance" \
    --lewm "$SMOKE_DIR/lewm" --out "$SMOKE_DIR/latents.pt"
  python -m leom.train_heads --task antmaze-medium --lewm "$SMOKE_DIR/lewm" \
    --latents "$SMOKE_DIR/latents.pt" --ctrl-kind flow \
    --steps 20 --out "$SMOKE_DIR/heads.pt"
  python -m leom.evaluate --task antmaze-medium \
    --dataset "$SMOKE_DIR/ogb_visual_antmaze_medium.lance" \
    --lewm "$SMOKE_DIR/lewm" --latents "$SMOKE_DIR/latents.pt" \
    --heads "$SMOKE_DIR/heads.pt" --method pi \
    --goal-offset 50 --budget 100 --num-eval 2 --eval-split val \
    --no-fallback --tag "am_smoke_s${SEED}"
  ;;

am_fetch)
  python -m leom.fetch_ogbench_antmaze --dataset visual-antmaze-medium-navigate-v0
  ;;

am_lewm)
  python -m leom.train_lowlevel --task antmaze-medium \
    --arm "${AM_LEWM_ARM:-lewm}" \
    --epochs "${AM_LEWM_EPOCHS:-4}" --batch 128 --workers 6 \
    --seed "$SEED" --out "runs/antmaze_medium/lewm_s${SEED}"
  ;;

am_encode)
  python -m leom.encode --task antmaze-medium \
    --lewm "runs/antmaze_medium/lewm_s${SEED}" \
    --out "latents/antmaze_medium.pt"
  ;;

am_diagnose)
  python -m leom.diagnose --task antmaze-medium \
    --latents "latents/antmaze_medium.pt" \
    --lewm "runs/antmaze_medium/lewm_s${SEED}" \
    --seed "$SEED" --tag "_s${SEED}"
  ;;

am_heads_flow)
  python -m leom.train_heads --task antmaze-medium \
    --lewm "runs/antmaze_medium/lewm_s${SEED}" --latents "latents/antmaze_medium.pt" \
    --ctrl-kind flow --ctrl-depth 4 --ctrl-flow-steps 6 --ctrl-flow-temp 1.0 \
    --near-k-prob 0.30 --steps 40000 --seed "$SEED" \
    --out "runs/antmaze_medium/heads_flow_pi_s${SEED}.pt"
  ;;

am_subgoal_k16)
  python -m leom.train_subgoal --task antmaze-medium \
    --latents "latents/antmaze_medium.pt" --kind flow \
    --k-max 16 --goal-max 80 --steps 40000 --seed "$SEED" \
    --out "runs/antmaze_medium/subgoal_fm_k16_s${SEED}.pt"
  ;;

am_flow_om_T16)
  python -m leom.train_option --task antmaze-medium \
    --lewm "runs/antmaze_medium/lewm_s${SEED}" --latents "latents/antmaze_medium.pt" \
    --heads "runs/antmaze_medium/heads_flow_pi_s${SEED}.pt" \
    --subgoal "runs/antmaze_medium/subgoal_fm_k16_s${SEED}.pt" \
    --controller head --om-kind flow --om-flow-steps 6 --om-depth 3 \
    --T-max 16 --chained-hops 40000 --chain-len 2 --om-chain-weight 0.5 \
    --dH-loss smdp_td --dH-p-future 0.25 --plan-cost hilbert \
    --rounds 2 --steps-per-round 6000 --seed "$SEED" \
    --out "runs/antmaze_medium/option_flow_om_T16_s${SEED}.pt"
  ;;

am_eval_baselines)
  AM_LEWM="runs/antmaze_medium/lewm_s${SEED}"
  AM_LAT="latents/antmaze_medium.pt"
  AM_HEADS="runs/antmaze_medium/heads_flow_pi_s${SEED}.pt"
  AM_SUB="runs/antmaze_medium/subgoal_fm_k16_s${SEED}.pt"
  for pair in "200:400" "400:600"; do
    off="${pair%%:*}"; bud="${pair##*:}"
    python -m leom.evaluate --task antmaze-medium --lewm "$AM_LEWM" --latents "$AM_LAT" \
      --heads "$AM_HEADS" --method pi --pi-samples 1 --no-fallback \
      --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "am_flow_pi_m1_off${off}_b${bud}_s${SEED}"
    python -m leom.evaluate --task antmaze-medium --lewm "$AM_LEWM" --latents "$AM_LAT" \
      --heads "$AM_HEADS" --method proposer --subgoal "$AM_SUB" --pi-samples 1 --no-fallback \
      --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "am_proposer_k16_off${off}_b${bud}_s${SEED}"
  done
  ;;

am_eval_cem)
  AM_LEWM="runs/antmaze_medium/lewm_s${SEED}"
  AM_LAT="latents/antmaze_medium.pt"
  for pair in "200:400" "400:600"; do
    off="${pair%%:*}"; bud="${pair##*:}"
    python -m leom.evaluate --task antmaze-medium --lewm "$AM_LEWM" --latents "$AM_LAT" \
      --method cem --cost l2 --no-fallback \
      --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "am_flat_cem_l2_off${off}_b${bud}_s${SEED}"
  done
  ;;

am_eval_hier)
  AM_LEWM="runs/antmaze_medium/lewm_s${SEED}"
  AM_LAT="latents/antmaze_medium.pt"
  AM_HEADS="runs/antmaze_medium/heads_flow_pi_s${SEED}.pt"
  AM_SUB="runs/antmaze_medium/subgoal_fm_k16_s${SEED}.pt"
  AM_OPT="runs/antmaze_medium/option_flow_om_T16_s${SEED}.pt"
  for pair in "200:400" "400:600"; do
    off="${pair%%:*}"; bud="${pair##*:}"
    python -m leom.evaluate --task antmaze-medium --lewm "$AM_LEWM" --latents "$AM_LAT" \
      --heads "$AM_HEADS" --method hier --option "$AM_OPT" --cost hilbert \
      --w-dist 4 --search learned --subgoal "$AM_SUB" --snap 0 --mix-bank 0.0 \
      --pi-samples 1 --om-temp 0.0 --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
      --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "am_hier_flow_om_T16_t0_off${off}_b${bud}_s${SEED}"
  done
  ;;

am_eval_followup)
  AM_LEWM="runs/antmaze_medium/lewm_s${SEED}"
  AM_LAT="latents/antmaze_medium.pt"
  AM_HEADS="runs/antmaze_medium/heads_flow_pi_s${SEED}.pt"
  AM_SUB="runs/antmaze_medium/subgoal_fm_k16_s${SEED}.pt"
  AM_OPT="runs/antmaze_medium/option_flow_om_T16_s${SEED}.pt"
  # 1) Within-episode: isolate --goal-snap (hilbert) and --cost dH_linear
  for cost in hilbert dH_linear; do
    for pair in "200:400" "400:600"; do
      off="${pair%%:*}"; bud="${pair##*:}"
      python -m leom.evaluate --task antmaze-medium --lewm "$AM_LEWM" --latents "$AM_LAT" \
        --heads "$AM_HEADS" --method hier --option "$AM_OPT" --cost "$cost" \
        --w-dist 4 --search learned --subgoal "$AM_SUB" --snap 0 --mix-bank 0.0 \
        --pi-samples 1 --om-temp 0.0 --goal-snap --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
        --goal-offset "$off" --budget "$bud" --num-eval 200 --seed "$SEED" --eval-split val \
        --tag "am_hier_flow_om_T16_t0_gsnap_${cost}_off${off}_b${bud}_s${SEED}"
    done
  done
  # 2) Cross-episode stitching (budget 600, n=200, val)
  python -m leom.evaluate --task antmaze-medium --lewm "$AM_LEWM" --latents "$AM_LAT" \
    --heads "$AM_HEADS" --method pi --pi-samples 1 --no-fallback --cross-episode \
    --budget 600 --num-eval 200 --seed "$SEED" --eval-split val \
    --tag "am_cross_flow_pi_m1_b600_s${SEED}"
  python -m leom.evaluate --task antmaze-medium --lewm "$AM_LEWM" --latents "$AM_LAT" \
    --heads "$AM_HEADS" --method proposer --subgoal "$AM_SUB" --pi-samples 1 --no-fallback --cross-episode \
    --budget 600 --num-eval 200 --seed "$SEED" --eval-split val \
    --tag "am_cross_proposer_k16_b600_s${SEED}"
  for cost in hilbert dH_linear; do
    python -m leom.evaluate --task antmaze-medium --lewm "$AM_LEWM" --latents "$AM_LAT" \
      --heads "$AM_HEADS" --method hier --option "$AM_OPT" --cost "$cost" \
      --w-dist 4 --search learned --subgoal "$AM_SUB" --snap 0 --mix-bank 0.0 \
      --pi-samples 1 --om-temp 0.0 --goal-snap --no-fallback --p-direct 0.0 --min-hop-dist 5.0 \
      --cross-episode --budget 600 --num-eval 200 --seed "$SEED" --eval-split val \
      --tag "am_cross_hier_flow_om_T16_t0_gsnap_${cost}_b600_s${SEED}"
  done
  ;;

am_eval_ogbench5)
  AM_LEWM="runs/antmaze_medium/lewm_s${SEED}"
  AM_LAT="latents/antmaze_medium.pt"
  AM_HEADS="runs/antmaze_medium/heads_flow_pi_s${SEED}.pt"
  AM_SUB="runs/antmaze_medium/subgoal_fm_k16_s${SEED}.pt"
  AM_OPT="runs/antmaze_medium/option_flow_om_T16_s${SEED}.pt"
  python -m leom.eval_ogbench_tasks --env visual-antmaze-medium-v0 --task antmaze-medium \
    --lewm "$AM_LEWM" --latents "$AM_LAT" --heads "$AM_HEADS" \
    --method pi --pi-samples 1 --episodes-per-task 30 --budget 1000 --seed "$SEED" \
    --tag "ogb5_flow_pi_m1_s${SEED}"
  python -m leom.eval_ogbench_tasks --env visual-antmaze-medium-v0 --task antmaze-medium \
    --lewm "$AM_LEWM" --latents "$AM_LAT" --heads "$AM_HEADS" --subgoal "$AM_SUB" \
    --method proposer --pi-samples 1 --episodes-per-task 30 --budget 1000 --seed "$SEED" \
    --tag "ogb5_proposer_k16_s${SEED}"
  for cost in hilbert dH_linear; do
    python -m leom.eval_ogbench_tasks --env visual-antmaze-medium-v0 --task antmaze-medium \
      --lewm "$AM_LEWM" --latents "$AM_LAT" --heads "$AM_HEADS" --subgoal "$AM_SUB" \
      --option "$AM_OPT" --method hier --cost "$cost" --om-temp 0.0 --goal-snap \
      --episodes-per-task 30 --budget 1000 --seed "$SEED" \
      --tag "ogb5_hier_flow_om_T16_t0_gsnap_${cost}_s${SEED}"
  done
  python -m leom.eval_ogbench_tasks --env visual-antmaze-medium-v0 --task antmaze-medium \
    --lewm "$AM_LEWM" --latents "$AM_LAT" --heads "$AM_HEADS" --subgoal "$AM_SUB" \
    --option "$AM_OPT" --method hier --cost dH_linear --om-temp 0.0 \
    --episodes-per-task 30 --budget 1000 --seed "$SEED" \
    --tag "ogb5_hier_flow_om_T16_t0_nogsnap_dH_linear_s${SEED}"
  ;;

am_eval_hjepa_d3)
  AM_LEWM="runs/antmaze_medium/lewm_s${SEED}"
  AM_LAT="latents/antmaze_medium.pt"
  AM_HEADS="runs/antmaze_medium/heads_flow_pi_s${SEED}.pt"
  AM_SUB="runs/antmaze_medium/subgoal_fm_k16_s${SEED}.pt"
  AM_OPT="runs/antmaze_medium/option_flow_om_T16_s${SEED}.pt"
  TRAJS="data/hjepa_eval_trajs/expert_grid_d3_n50.pt"
  python -m leom.eval_ogbench_tasks --env visual-antmaze-medium-v0 --task antmaze-medium \
    --lewm "$AM_LEWM" --latents "$AM_LAT" --heads "$AM_HEADS" \
    --method pi --pi-samples 1 --hjepa-trajs "$TRAJS" --budget 350 --seeds "42,43,44" \
    --tag "hjepa_d3_flow_pi_m1"
  python -m leom.eval_ogbench_tasks --env visual-antmaze-medium-v0 --task antmaze-medium \
    --lewm "$AM_LEWM" --latents "$AM_LAT" --heads "$AM_HEADS" --subgoal "$AM_SUB" \
    --method proposer --pi-samples 1 --hjepa-trajs "$TRAJS" --budget 350 --seeds "42,43,44" \
    --tag "hjepa_d3_proposer_k16"
  for cost in hilbert dH_linear; do
    python -m leom.eval_ogbench_tasks --env visual-antmaze-medium-v0 --task antmaze-medium \
      --lewm "$AM_LEWM" --latents "$AM_LAT" --heads "$AM_HEADS" --subgoal "$AM_SUB" \
      --option "$AM_OPT" --method hier --cost "$cost" --om-temp 0.0 --goal-snap \
      --hjepa-trajs "$TRAJS" --budget 350 --seeds "42,43,44" \
      --tag "hjepa_d3_hier_flow_om_T16_t0_gsnap_${cost}"
  done
  ;;

*)
  echo "Unknown stage: $STAGE" >&2
  exit 1
  ;;
esac
