"""The frozen low level: a LeWM encoder + predictor behind a small interface.

LeWM is not one-step Markov. Its predictor reads the last `history_size`
latents (3 for the released checkpoints) and the action block leaving each of
them, and one predictor step is one action block of `frameskip` env steps (5
for PushT/Cube, so the block is 5 x 2 = 10 numbers). Every duration in this
package (hop duration tau, T_max, d_H) is counted in these predictor steps.

`Window` carries the history explicitly so imagined rollouts reproduce
`LeWM.rollout` exactly (tests/test_lowlevel.py checks the parity).

Actions everywhere inside the package are z-scored per env-action dim with
the dataset's statistics, the normalisation LeWM was trained with; only the
env adapter in `evaluate.py` converts back to raw actions.
"""

import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from leom.common import save_atomic

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIT_SIZES = {
    'tiny': (192, 12, 3),
    'small': (384, 12, 6),
    'base': (768, 12, 12),
}


def preprocess(pixels, img_size: int = 224, device=None) -> torch.Tensor:
    """uint8 (N, H, W, 3) or (N, 3, H, W) -> ImageNet-normalised float
    (N, 3, S, S), resized like LeWM's training transform."""
    x = torch.as_tensor(pixels, device=device)
    if x.shape[-1] == 3 and x.shape[1] != 3:
        x = x.permute(0, 3, 1, 2)
    is_int = not torch.is_floating_point(x)
    x = x.float()
    if is_int or x.max() > 1.5:
        x = x / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode='bilinear',
                          antialias=True, align_corners=False)
    return x


def embed(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """LeWM's latent: projected CLS token of the ViT."""
    h = model.encoder(x, interpolate_pos_encoding=True)
    return model.projector(h.last_hidden_state[:, 0])


@dataclass
class Window:
    """The predictor's context: latents `z` (B, n, D), newest last, and the
    executed action blocks `a` (B, n - 1, A) between them; n <= history."""

    z: torch.Tensor
    a: torch.Tensor

    @property
    def last(self) -> torch.Tensor:
        return self.z[:, -1]

    def push(self, a_block: torch.Tensor, z_next: torch.Tensor, history: int):
        z = torch.cat([self.z, z_next[:, None]], 1)[:, -history:]
        a = torch.cat([self.a, a_block[:, None]], 1)
        a = a[:, a.size(1) - (z.size(1) - 1):]
        return Window(z, a)

    def select(self, idx) -> 'Window':
        return Window(self.z[idx], self.a[idx])

    def repeat(self, n: int) -> 'Window':
        """(B, ...) -> (B * n, ...), each row repeated n times in place."""
        return Window(
            self.z.repeat_interleave(n, 0), self.a.repeat_interleave(n, 0)
        )

    @staticmethod
    def single(z: torch.Tensor, action_dim: int) -> 'Window':
        return Window(z[:, None], z.new_zeros(z.size(0), 0, action_dim))


class LowLevel(nn.Module):
    """What the option model, controllers and planners need from a world
    model: one predictor step from a `Window` and an action block."""

    history_size: int
    latent_dim: int
    action_dim: int  # size of one action block (frameskip * env action dim)

    def __init__(self):
        super().__init__()
        self.calls = 0  # predictor rows evaluated, for compute accounting
        self.flops = 0.0

    def next(self, window: Window, a_block: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def step(self, window: Window, a_block: torch.Tensor) -> Window:
        return window.push(a_block, self.next(window, a_block), self.history_size)


class LeWMLowLevel(LowLevel):
    """Frozen LeWM. `eval()` is not optional: projector and pred_proj hold
    BatchNorm layers whose running stats must not move."""

    def __init__(self, model: nn.Module, frameskip: int = 5, img_size: int = 224):
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.frameskip = frameskip
        self.img_size = img_size
        self.history_size = model.predictor.num_frames
        self.latent_dim = model.predictor.output_dim
        self.action_dim = model.action_encoder.input_dim
        n_pred = sum(
            p.numel()
            for m in (model.predictor, model.pred_proj, model.action_encoder)
            for p in m.parameters()
        )
        self._flops_per_token = 2.0 * n_pred
        self.register_buffer('_mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        # stays frozen whatever the caller asks
        return super().train(False)

    def preprocess(self, pixels) -> torch.Tensor:
        return preprocess(pixels, self.img_size, self._mean.device)

    @torch.no_grad()
    def encode(self, pixels, chunk: int = 256) -> torch.Tensor:
        out = []
        for i in range(0, len(pixels), chunk):
            out.append(embed(self.model, self.preprocess(pixels[i:i + chunk])))
        return torch.cat(out)

    def next(self, window: Window, a_block: torch.Tensor) -> torch.Tensor:
        act = torch.cat([window.a, a_block[:, None]], 1)
        act_emb = self.model.action_encoder(act)
        self.calls += window.z.size(0)
        self.flops += self._flops_per_token * window.z.size(0) * window.z.size(1)
        return self.model.predict(window.z, act_emb)[:, -1]


# ---------------------------------------------------------------------------
# checkpoints: the stable-worldmodel layout (config.json + weights.pt), built
# without stable-pretraining (its `vit_hf` is a plain HF ViTModel)
# ---------------------------------------------------------------------------


def _kw(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != '_target_'}


def _mlp(d: dict):
    from stable_worldmodel.wm.lewm import module as M

    d = _kw(d)
    norm = d.pop('norm_fn', None)
    if norm is None:
        norm_fn = None
    elif 'BatchNorm1d' in norm.get('_target_', ''):
        norm_fn = nn.BatchNorm1d
    else:
        norm_fn = nn.LayerNorm
    return M.MLP(norm_fn=norm_fn, **d)


def build_lewm(cfg: dict) -> nn.Module:
    """Instantiate a LeWM from a stable-worldmodel `config.json` dict."""
    from stable_worldmodel.wm.lewm import LeWM
    from stable_worldmodel.wm.lewm import module as M
    from transformers import ViTConfig, ViTModel

    enc = cfg['encoder']
    hidden, layers, heads = VIT_SIZES[enc.get('size', 'tiny')]
    vit = ViTModel(
        ViTConfig(
            hidden_size=hidden,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            intermediate_size=4 * hidden,
            image_size=enc.get('image_size', 224),
            patch_size=enc.get('patch_size', 14),
        ),
        add_pooling_layer=False,
        use_mask_token=enc.get('use_mask_token', False),
    )
    vit.config.interpolate_pos_encoding = True
    return LeWM(
        encoder=vit,
        predictor=M.Predictor(**_kw(cfg['predictor'])),
        action_encoder=M.Embedder(**_kw(cfg['action_encoder'])),
        projector=_mlp(cfg['projector']) if cfg.get('projector') else None,
        pred_proj=_mlp(cfg['pred_proj']) if cfg.get('pred_proj') else None,
    )


def lewm_config(action_block_dim: int, embed_dim: int = 192, history: int = 3,
                size: str = 'tiny', img_size: int = 224, patch: int = 14) -> dict:
    """The released LeWM architecture (scripts/train/config/lewm.yaml)."""
    bn = {'_target_': 'torch.nn.BatchNorm1d', '_partial_': True}
    proj = {
        '_target_': 'stable_worldmodel.wm.lewm.module.MLP',
        'input_dim': embed_dim, 'output_dim': embed_dim, 'hidden_dim': 2048,
        'norm_fn': bn,
    }
    return {
        '_target_': 'stable_worldmodel.wm.lewm.LeWM',
        'encoder': {
            '_target_': 'stable_pretraining.backbone.utils.vit_hf',
            'size': size, 'patch_size': patch, 'image_size': img_size,
            'pretrained': False, 'use_mask_token': False,
        },
        'predictor': {
            '_target_': 'stable_worldmodel.wm.lewm.module.Predictor',
            'num_frames': history, 'input_dim': embed_dim,
            'hidden_dim': embed_dim, 'output_dim': embed_dim, 'depth': 6,
            'heads': 16, 'mlp_dim': 2048, 'dim_head': 64, 'dropout': 0.1,
            'emb_dropout': 0.0,
        },
        'action_encoder': {
            '_target_': 'stable_worldmodel.wm.lewm.module.Embedder',
            'input_dim': action_block_dim, 'emb_dim': embed_dim,
        },
        'projector': dict(proj),
        'pred_proj': dict(proj),
    }


def checkpoint_root() -> Path:
    home = os.environ.get('STABLEWM_HOME', str(Path.home() / '.stable_worldmodel'))
    return Path(home) / 'checkpoints'


def resolve_checkpoint(name: str) -> Path:
    """A folder with config.json + one .pt, a .pt file, or an HF repo id
    (cached under the same path stable-worldmodel uses)."""
    for base in (Path(name), checkpoint_root() / name):
        if base.suffix == '.pt' and base.exists():
            return base
        if base.is_dir() and (base / 'weights.pt').exists():
            return base / 'weights.pt'
        if base.is_dir() and list(base.glob('*.pt')):
            pts = sorted(base.glob('*.pt'))
            if len(pts) > 1:
                raise ValueError(f'several .pt files in {base}; name one')
            return pts[0]
    if name.count('/') != 1:  # not an HF repo id: a local path with nothing there yet
        raise FileNotFoundError(f'no LeWM checkpoint at {name}')
    local = checkpoint_root() / f'models--{name.replace("/", "--")}'
    local.mkdir(parents=True, exist_ok=True)
    for fname in ('config.json', 'weights.pt'):
        dest = local / fname
        if not dest.exists():
            url = f'https://huggingface.co/{name}/resolve/main/{fname}'
            logger.info('fetching %s', url)
            tmp = dest.with_suffix('.part')
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)
    return local / 'weights.pt'


def load_lewm(name: str, frameskip: int = 5, device='cpu') -> LeWMLowLevel:
    path = resolve_checkpoint(name)
    cfg = json.loads((path.parent / 'config.json').read_text())
    model = build_lewm(cfg)
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    img = cfg['encoder'].get('image_size', 224)
    return LeWMLowLevel(model, frameskip=frameskip, img_size=img).to(device)


def save_lewm(model: nn.Module, cfg: dict, out_dir: str | Path,
              filename: str = 'weights.pt'):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_atomic(model.state_dict(), out / filename)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
