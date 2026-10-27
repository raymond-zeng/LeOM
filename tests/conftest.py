import os
import warnings

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')  # headless pygame (PushT smoke test)

import pytest
import torch

from leom.lowlevel import LeWMLowLevel, build_lewm, lewm_config

warnings.filterwarnings('ignore', message='ale-py not found')


@pytest.fixture(scope='session')
def small_lewm():
    """The released LeWM architecture at 28x28 input (2x2 patches), random
    weights: fast enough for CPU tests, same code paths."""
    torch.manual_seed(0)
    cfg = lewm_config(action_block_dim=10, img_size=28, patch=14)
    model = build_lewm(cfg)
    return LeWMLowLevel(model, frameskip=5, img_size=28), cfg
