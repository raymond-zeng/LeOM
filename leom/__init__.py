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
# stable-worldmodel and lowlevel.checkpoint_root read STABLEWM_HOME), and the
# Hugging Face xet chunk cache beside them. Set either variable to override.
os.environ.setdefault('STABLEWM_HOME', str(ROOT / 'data'))
os.environ.setdefault('HF_XET_CACHE', str(ROOT / 'data' / 'xet'))
