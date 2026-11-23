"""Diagnostic audit of d_H across training rounds (7, 8, 9, 10).

Investigates the round 10 dH_qrl_viol spike and evaluates:
1. Exact Spearman correlation vs demo offsets (ladder_eval with 512 anchors)
2. QRL local constraint violation (MSE and fraction > tau) on:
   - Imagined validation hops
   - Real executed hops (results/undiscounted_eval/pusht/hops_dh_w4p0_minhop_s0.pt)
3. Dual multiplier lambda and distance scales (mean local d, mean far d)
"""

import argparse
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

from leom.data import LatentBuffer
from leom.heads import QuasimetricHead
from leom.distance import make_cost
from leom.train_option import ladder_eval


def run_audit(latents_path: str, heads_path: str, rounds_dir: str, real_hops_path: str = None, prefix: str = 'option_pr1_s0'):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[audit] Using device: {dev}")
    print(f"[audit] Checking prefix: {prefix} in {rounds_dir}")
    
    buf = LatentBuffer.load(latents_path, device=dev)
    heads_ck = torch.load(heads_path, map_location=dev)
    
    # Load heads
    base_heads = {}
    D = buf.latent_dim
    for name in ('hilbert', 'qrl'):
        if name in heads_ck:
            h = QuasimetricHead(D).to(dev)
            h.load_state_dict(heads_ck[name])
            h.eval()
            base_heads[name] = h
            
    # Load real hops if available
    real_hops = None
    if real_hops_path and Path(real_hops_path).exists():
        real_data = torch.load(real_hops_path, map_location=dev)
        real_hops = {
            'z0': real_data['z0'],
            'landing': real_data['landing'],
            'tau': real_data['tau'].float(),
            'success': real_data['success'].bool(),
        }
        print(f"[audit] Loaded real hops: {len(real_hops['z0'])} transitions (mean tau: {real_hops['tau'].mean().item():.2f})")

    gen = torch.Generator().manual_seed(42)
    
    print("\n" + "=" * 95)
    print(f"{'Round':<7} {'Spearman dH':<13} {'Spearman Hilb':<15} {'Asym dH':<10} {'Viol MSE (Val)':<16} {'Viol % (Val)':<14} {'Viol MSE (Real)':<16} {'Viol % (Real)':<14}")
    print("=" * 95)

    for r in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        ck_path = Path(rounds_dir) / f"{prefix}.round{r}.pt"
        if not ck_path.exists():
            continue
        ck = torch.load(ck_path, map_location=dev)
        dH = QuasimetricHead(D).to(dev)
        dH.load_state_dict(ck['dH'])
        dH.eval()
        
        all_heads = {**base_heads, 'dH': dH}
        eval_metrics = ladder_eval(all_heads, buf, None, gen, n_anchor=512, n_cand=64)
        sp_dh = eval_metrics.get('spearman_dH', float('nan'))
        sp_hilb = eval_metrics.get('spearman_hilbert', float('nan'))
        asym_dh = eval_metrics.get('asym_dH', float('nan'))
        
        # Real hops violation
        real_viol_mse, real_viol_frac = float('nan'), float('nan')
        if real_hops is not None:
            with torch.no_grad():
                d_real = dH(real_hops['z0'], real_hops['landing'])
                diff = d_real - real_hops['tau']
                real_viol_mse = F.relu(diff).square().mean().item()
                real_viol_frac = (diff > 0).float().mean().item() * 100.0
                
        # Random transition pairs from buffer (1024 transitions, step 1)
        with torch.no_grad():
            rows = buf.sample_rows(2048, 2, 0, gen)
            z, z1 = buf.z[rows].to(dev), buf.z[rows + buf.frameskip].to(dev)
            d_trans = dH(z, z1)
            # data transition step cost is 1 block = frameskip env steps
            diff_trans = d_trans - 1.0
            val_viol_mse = F.relu(diff_trans).square().mean().item()
            val_viol_frac = (diff_trans > 0).float().mean().item() * 100.0
            
        print(f"R{r:<6} {sp_dh:<13.4f} {sp_hilb:<15.4f} {asym_dh:<10.4f} {val_viol_mse:<16.4f} {val_viol_frac:>5.1f}%{'':<8} {real_viol_mse:<16.4f} {real_viol_frac:>5.1f}%")

    print("=" * 95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--latents', default='latents/pusht_scratch.pt')
    ap.add_argument('--heads', default='runs/pusht_scratch/heads_s0.pt')
    ap.add_argument('--rounds-dir', default='runs/pusht_scratch')
    ap.add_argument('--prefix', default='option_pr1_s0')
    ap.add_argument('--real-hops', default='results/undiscounted_eval/pusht/hops_dh_w4p0_minhop_s0.pt')
    args = ap.parse_args()
    run_audit(args.latents, args.heads, args.rounds_dir, args.real_hops, prefix=args.prefix)


if __name__ == '__main__':
    main()
