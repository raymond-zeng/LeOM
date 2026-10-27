#!/usr/bin/env bash
# Download any missing datasets and released LeWM checkpoints, then run the tests.
# Usage: ./setup_data.sh [task ...]   (default: pusht cube; also: tworoom)
# Run it where there is internet (e.g. a login node); compute nodes then read the files.
# Everything goes under data/ in this repo ($STABLEWM_HOME overrides): pusht 14 GB,
# cube 20 GB, tworoom 3.4 GB download -> 13 GB unpacked.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$(command -v uv >/dev/null && echo "uv run python" || echo python)}
for task in ${*:-pusht cube}; do
  $PY -m leom.fetch --task $task
done
SDL_VIDEODRIVER=dummy $PY -m pytest -q
