"""Measures the plan asks for on every run."""

import numpy as np
import torch


def reliability(p: torch.Tensor, y: torch.Tensor, bins: int = 10):
    """Predicted vs empirical success per equal-width bin, and the expected
    calibration error (gate: below 0.1)."""
    p, y = p.detach().float().cpu(), y.detach().float().cpu()
    edges = torch.linspace(0, 1, bins + 1)
    idx = torch.bucketize(p, edges[1:-1])
    rows, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            conf, acc, n = p[m].mean().item(), y[m].mean().item(), int(m.sum())
            ece += n / len(p) * abs(conf - acc)
            rows.append((b, conf, acc, n))
    return ece, rows


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    rx = x.argsort().argsort().float()
    ry = y.argsort().argsort().float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = (rx.norm() * ry.norm()).clamp(min=1e-12)
    return float((rx * ry).sum() / den)


def per_anchor_spearman(cost: torch.Tensor, truth: torch.Tensor) -> float:
    """cost, truth: (anchors, candidates). Mean over anchors of the rank
    correlation among that anchor's candidates, the plan's distance gate
    (>= 0.9 against BFS shortest path), not only the global correlation."""
    vals = [spearman(c, t) for c, t in zip(cost, truth) if t.unique().numel() > 1]
    return float(np.mean(vals)) if vals else float('nan')


@torch.no_grad()
def anchor_candidates(buffer, n_anchors=64, n_cand=32, max_k=60, gen=None):
    """Anchors from the data with candidates later in the same episode; the
    within-episode block offset is the (data-time) ground truth available
    without a simulator. Returns anchor rows (A,), candidate rows (A, C),
    offsets in blocks (A, C)."""
    rows = buffer.sample_rows(n_anchors, 2, 0, gen)
    k = torch.randint(1, max_k + 1, (n_anchors, n_cand), generator=gen).to(rows.device)
    cand = torch.minimum(rows[:, None] + buffer.frameskip * k,
                         buffer.ep_end[rows][:, None] - 1)
    offs = (cand - rows[:, None]) // buffer.frameskip
    return rows, cand, offs


@torch.no_grad()
def saturation_curve(buffer, ds=(1, 2, 5, 10, 20, 40), n=4096, gen=None):
    """Metro-WM's curve: mean latent gap between frames d blocks apart over
    the gap between random frames. Near 1 means l2 cannot rank them."""
    a = buffer.random_rows(n, gen)
    b = buffer.random_rows(n, gen)
    rand = (buffer.z[a] - buffer.z[b]).norm(dim=-1).mean()
    out = {}
    for d in ds:
        rows = buffer.valid_rows(d + 1, 0)
        if len(rows) == 0:
            continue
        r = rows[torch.randint(len(rows), (n,), generator=gen).to(rows.device)]
        gap = (buffer.z[r + d * buffer.frameskip] - buffer.z[r]).norm(dim=-1).mean()
        out[d] = float(gap / rand)
    return out


def effective_rank(z: torch.Tensor) -> float:
    s = torch.linalg.svdvals(z.float() - z.float().mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))


def fit_probe(z: torch.Tensor, y: torch.Tensor, ridge: float = 1e-3):
    """Closed-form ridge probe z -> y (e.g. poses). Rollout error is read
    through frozen probes, never in a model's own latent space."""
    # float64 on CPU: MPS has no float64
    X = torch.cat([z.cpu().double(), torch.ones(len(z), 1, dtype=torch.float64)], 1)
    A = X.T @ X + ridge * torch.eye(X.size(1), dtype=X.dtype)
    W = torch.linalg.solve(A, X.T @ y.cpu().double())

    def probe(q):
        Q = torch.cat([q.cpu().double(), torch.ones(len(q), 1, dtype=torch.float64)], 1)
        return (Q @ W).float().to(q.device)

    return probe


@torch.no_grad()
def rollout_probe_error(lowlevel, buffer, probe, key='state', horizons=(8, 16, 32),
                        n=256, gen=None):
    """Open-loop rollout of recorded action blocks, read through `probe`."""
    out = {}
    h = buffer.history
    # horizons longer than the episodes allow are skipped
    horizons = [H for H in horizons if len(buffer.valid_rows(h + H, h + H))]
    if not horizons:
        return out
    H = max(horizons)
    rows = buffer.sample_rows(n, h + H, h + H, gen)
    z, a, idx = buffer.seq(rows, h + H)
    from leom.lowlevel import Window
    w = Window(z[:, :h], a[:, :h - 1])
    for t in range(H):
        w = lowlevel.step(w, a[:, h - 1 + t])
        if t + 1 in horizons:
            truth = buffer.extras[key][idx[:, h + t]]
            out[t + 1] = float((probe(w.last) - truth).norm(dim=-1).mean())
    return out


def ranking_agreement(pred_cost: torch.Tensor, true_cost: torch.Tensor) -> float:
    """Plan-to-real ranking agreement (DA-LeWM): Spearman between the latent
    cost and the true cost over random plans from one start."""
    return spearman(pred_cost.flatten(), true_cost.flatten())


def auroc(score: torch.Tensor, pos: torch.Tensor) -> float:
    """Exact tie-aware ROC AUC for continuous `score` predicting binary `pos`."""
    from scipy.stats import rankdata

    pos_np = pos.detach().bool().cpu().numpy()
    n1 = int(pos_np.sum())
    n0 = int(len(pos_np) - n1)
    if n1 == 0 or n0 == 0:
        return float('nan')
    ranks = rankdata(score.detach().float().cpu().numpy())
    return float((ranks[pos_np].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
