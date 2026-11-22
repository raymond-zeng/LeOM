"""Reliability diagram and probability calibration analysis for executed hops.

Usage:
    python -m leom.plot_reliability results/learned_search/pusht/hops_dh_w1p0.pt
"""

import argparse
import sys
import torch
import numpy as np


def analyze_hops(path: str):
    data = torch.load(path, map_location='cpu')
    print(f"\n==========================================")
    print(f"Reliability Analysis: {path}")
    print(f"==========================================")
    
    success = data['success'].float().numpy()
    tau = data['tau'].float().numpy()
    n_total = len(success)
    print(f"Total executed hops: {n_total}")
    print(f"Overall real-hop success rate: {success.mean() * 100:.2f}%")
    print(f"Mean real steps per hop: {tau.mean():.2f}")
    
    if 'pred_p' not in data:
        print("Note: 'pred_p' not present in saved hops checkpoint.")
        return

    pred_p = data['pred_p'].float().numpy()
    pred_tau = data['pred_tau'].float().numpy()
    
    print(f"Mean predicted arrival prob (p_hat): {pred_p.mean() * 100:.2f}%")
    print(f"Mean predicted tau: {pred_tau.mean():.2f}")
    
    # 1. Standard Reliability Diagram Bins
    bins = np.linspace(0.0, 1.0, 6)
    bin_indices = np.clip(np.digitize(pred_p, bins) - 1, 0, len(bins) - 2)
    
    print("\n--- Calibration by Predicted Arrival Probability (p_hat) ---")
    print(f"{'Bin':<15} {'Count':<8} {'Mean p_hat':<12} {'Real Success':<14} {'Gap (Empirical - p_hat)':<25}")
    for i in range(len(bins) - 1):
        mask = bin_indices == i
        count = int(mask.sum())
        if count == 0:
            print(f"[{bins[i]:.1f}, {bins[i+1]:.1f}){'':<6} {0:<8} {'N/A':<12} {'N/A':<14} {'N/A':<25}")
            continue
        mean_pred = pred_p[mask].mean()
        real_rate = success[mask].mean()
        gap = real_rate - mean_pred
        print(f"[{bins[i]:.1f}, {bins[i+1]:.1f}){'':<6} {count:<8} {mean_pred * 100:>6.1f}%{'':<5} {real_rate * 100:>6.1f}%{'':<7} {gap * 100:>+6.1f}% {'(Underconfident)' if gap > 0.05 else ('(Overconfident)' if gap < -0.05 else '(Well-calibrated)')}")
    
    # 2. Calibration Stratified by Hop Duration
    print("\n--- Calibration Stratified by Hop Duration (tau) ---")
    tau_bins = [(1, 3, "Short (1-3 steps)"), (3, 6, "Medium (3-6 steps)"), (6, 12, "Long (>6 steps)")]
    print(f"{'Duration':<22} {'Count':<8} {'Mean p_hat':<12} {'Real Success':<14} {'Gap':<15}")
    for t_lo, t_hi, name in tau_bins:
        mask = (pred_tau >= t_lo) & (pred_tau <= t_hi) if t_hi == 12 else (pred_tau >= t_lo) & (pred_tau < t_hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = pred_p[mask].mean()
        real_rate = success[mask].mean()
        gap = real_rate - mean_pred
        print(f"{name:<22} {count:<8} {mean_pred * 100:>6.1f}%{'':<5} {real_rate * 100:>6.1f}%{'':<7} {gap * 100:>+6.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', help='Path to saved hops .pt file')
    args = ap.parse_args()
    analyze_hops(args.path)


if __name__ == '__main__':
    main()
