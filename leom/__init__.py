"""Hierarchical JEPA world model: an option model of the agent's own controller.

Stage 1 is a frozen LeWM low level plus a goal-conditioned controller pi.
Stage 2 learns, in imagination, what pi does with each command (the option
model) and a controller-time distance d_H. Phase 3 plans over commands scored
on predicted landings. See README.md for the map from plan phases to modules.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Keep downloads inside the repo: datasets and checkpoints under data/ (both
# stable-worldmodel and lowlevel.checkpoint_root read STABLEWM_HOME, so it is
# set here even if the shell already sets it), and the Hugging Face xet chunk
# cache beside them. LEOM_DATA moves data/ (relative paths are from the repo).
DATA = ROOT / os.environ.get('LEOM_DATA', 'data')
os.environ['STABLEWM_HOME'] = str(DATA)
os.environ['HF_XET_CACHE'] = str(DATA / 'xet')
