"""Device, seeding, run naming and CSV logging shared by every entry point."""

import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from leom import ROOT


def pick_device(pref: str = 'auto') -> torch.device:
    """cuda > mps > cpu unless `pref` names one explicitly."""
    # fp32 matmuls (eval rollouts and CEM, heads, option model) on TF32 tensor
    # cores; train_lowlevel already runs in bf16. CUDA only.
    torch.backends.cuda.matmul.allow_tf32 = True
    if pref != 'auto':
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def seed_all(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def save_atomic(obj, path) -> Path:
    """torch.save through a temp file and a rename: a job killed mid-save
    leaves the previous file intact."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)
    return path


def run_tag(**fields) -> str:
    """`k1v1_k2v2...` in insertion order; floats keep their short repr."""
    return '_'.join(f'{k}{v}' for k, v in fields.items())


def results_dir(*parts: str) -> Path:
    root = ROOT / os.environ.get('LEOM_RESULTS', 'results')  # relative to the repo
    path = root.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


class CSVLog:
    """Append-only CSV shared across runs; a row with new columns rewrites the
    file once with the union header so nothing misaligns."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.time()

    def write(self, **row):
        row = {'wall_s': round(time.time() - self._t0, 2), **row}
        rows, fields = [], []
        if self.path.exists():
            with self.path.open(newline='') as f:
                r = csv.DictReader(f)
                fields = list(r.fieldnames or [])
                if any(k not in fields for k in row):
                    rows = list(r)
        new_fields = fields + [k for k in row if k not in fields]
        if rows or not fields or new_fields != fields:
            with self.path.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=new_fields)
                w.writeheader()
                w.writerows(rows)
        with self.path.open('a', newline='') as f:
            csv.DictWriter(f, fieldnames=new_fields, extrasaction='ignore').writerow(row)
        return row


def fmt(row: dict) -> str:
    return '  '.join(
        f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}'
        for k, v in row.items()
    )
