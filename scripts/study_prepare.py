"""Prepare downstream-only splits from released frozen-backbone caches."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from leom.data import build_manifest, read_manifest, verify_population


def prepare(task):
    path = Path(f'../latents/{task}.pt')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    data = torch.load(path, map_location='cpu', weights_only=False)
    ep, step = data['episode'].numpy(), data['step'].numpy()
    manifest = Path(f'splits/{task}.json')
    if task == 'tworoom':
        m = build_manifest(ep, step, task, 'tworoom.h5', digest, cal_count=500)
        manifest.write_text(json.dumps(m))
    m = read_manifest(manifest, task=task)
    verify_population(m, ep, step)
    counts = [len(m[k+'_ids']) for k in ('train', 'cal', 'val')]
    print(task, counts, m['split_sha256'], digest)
    assert counts == ([888, 500, 934] if task == 'pusht' else [9000, 500, 500])
    actions = data['action'].numpy()[np.isin(ep, m['train_ids'])].astype(np.float64)
    for key, fn in [('action_mean', np.nanmean), ('action_std', np.nanstd)]:
        value = torch.tensor(fn(actions, axis=0), dtype=torch.float32)
        assert torch.isfinite(value).all() and value.shape == data[key].shape
        data[key] = value.clamp_min(1e-8) if key == 'action_std' else value
    data.update(split_sha256=m['split_sha256'], normalization_provenance='manifest_train_rows',
                backbone_exposure='released_unknown', source_cache_sha256=digest)
    torch.save(data, f'latents/{task}.pt')


if __name__ == '__main__':
    for name in ('pusht', 'tworoom'):
        prepare(name)
