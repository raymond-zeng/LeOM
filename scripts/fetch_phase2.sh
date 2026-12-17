#!/bin/bash
# Pull completed arms only. Keep the original shared-pool calibration separately.
set -euo pipefail
host=${PACE_HOST:-login-ice.pace.gatech.edu}
root=scratch/LeOM/branch_smoke_01/stage1_18/phase2
dest=results/phase2
mkdir -p "$dest"
cal=cal_s768_k5_om_om
stage=$(mktemp -d)
ssh "$host" "cd $root && tar -cf - */*/episodes.json */*/hops.npz */*/trace.npz disjoint/nominal/$cal/{episodes.json,hops.npz,trace.npz} cross-7805278.log" | tar -xf - -C "$stage"
mkdir -p "$dest/exploratory"
mv "$stage/nominal/$cal" "$stage/exploratory_cal"
cp -R "$stage/exploratory_cal/." "$dest/exploratory"
cp -R "$stage/disjoint/nominal/$cal" "$stage/nominal/"
cp -R "$stage"/{nominal,cross,stitched,cross-7805278.log} "$dest/"
.venv/bin/python -m scripts.phase2_report
