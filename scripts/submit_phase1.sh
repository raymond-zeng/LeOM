#!/bin/bash
# Run in the isolated PACE staging directory after reviewing scripts.phase1_parity.
set -euo pipefail
gpu=(--parsable -p coc-gpu,ice-gpu --constraint=cuda13 --qos=coc-ice --gres=gpu:1 -c 4 --mem=48G -o %x-%A-%a.log --kill-on-invalid-dep=yes)
job=scripts/pace_campaign.sh
a=$(sbatch "${gpu[@]}" -t 00:40:00 -J cohort "$job" anchors)
echo "anchors $a"
b=$(sbatch "${gpu[@]}" -t 03:00:00 --dependency=afterok:$a --array=0-3 -J branches "$job" shard)
echo "shards $b"
c=$(sbatch --parsable -p ice-cpu -c 2 --mem=16G -t 00:30:00 -o audit-%j.log --kill-on-invalid-dep=yes --dependency=afterok:$b -J audit "$job" audit)
echo "verification $c"
d=$(sbatch "${gpu[@]}" -t 04:00:00 --dependency=afterok:$c --array=0-2 -J options "$job" train)
echo "training $d"
sbatch "${gpu[@]}" -t 01:00:00 --dependency=afterok:$d -J predict "$job" predict
