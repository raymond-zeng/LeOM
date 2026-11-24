import json
import glob
import os
import math
from scipy.stats import binomtest, chi2_contingency

def load_ep(path):
    with open(path) as f:
        data = json.load(f)
    return data['episode_successes'], data['row']

def mcnemar(a_succ, b_succ):
    assert len(a_succ) == len(b_succ)
    n = len(a_succ)
    # a: rows, b: cols
    # [ [both fail (0,0), a fail b win (0,1)],
    #   [a win b fail (1,0), both win (1,1)] ]
    n00 = sum(1 for x, y in zip(a_succ, b_succ) if x == 0 and y == 0)
    n01 = sum(1 for x, y in zip(a_succ, b_succ) if x == 0 and y == 1) # b wins, a loses
    n10 = sum(1 for x, y in zip(a_succ, b_succ) if x == 1 and y == 0) # a wins, b loses
    n11 = sum(1 for x, y in zip(a_succ, b_succ) if x == 1 and y == 1)
    
    b = n10 # A wins
    c = n01 # B wins
    discordant = b + c
    
    # Exact two-sided binomial test
    res = binomtest(b, discordant, 0.5, alternative='two-sided')
    p_exact = res.pvalue
    
    # Edwards continuity-corrected chi2
    chi2 = ((abs(b - c) - 1.0) ** 2) / discordant if discordant > 0 else 0.0
    
    return {
        'n': n,
        'a_wins': b,
        'b_wins': c,
        'both_win': n11,
        'both_fail': n00,
        'discordant': discordant,
        'chi2': chi2,
        'p_exact': p_exact,
    }

def main():
    base = '/Users/aaryasingh/Documents/LeOM/results/audit_1000/pusht/episodes'
    
    runs = {
        # off50
        'off50_pi': f'{base}/pi_audit_off50_flat_pi_s0_s0.json',
        'off50_proposer': f'{base}/proposer_audit_off50_proposer_only_s0_s0.json',
        'off50_hilbert': f'{base}/hier_audit_off50_landing_hilbert_w4p0_s0_s0.json',
        'off50_dh': f'{base}/hier_audit_off50_landing_dh_w1p0_s0_s0.json',
        
        # off100
        'off100_pi': f'{base}/pi_audit_off100_flat_pi_s0_s0.json',
        'off100_proposer': f'{base}/proposer_audit_off100_proposer_only_s0_s0.json',
        'off100_hilbert': f'{base}/hier_audit_off100_landing_hilbert_w4p0_s0_s0.json',
        'off100_snap0': f'{base}/hier_audit_off100_snap0_n1000_s0.json',
        'off100_wfail0': f'{base}/hier_audit_off100_wfail0_n1000_s0.json',
        'off100_commanded': f'{base}/hier_audit_off100_commanded_n1000_s0.json',
        'off100_dh': f'{base}/hier_audit_off100_landing_dh_w1p0_n1000_s0.json',
        
        # off150
        'off150_pi': f'{base}/pi_audit_off150_flat_pi_s0_s0.json',
        'off150_proposer': f'{base}/proposer_audit_off150_proposer_only_s0_s0.json',
        'off150_hilbert': f'{base}/hier_audit_off150_landing_hilbert_w4p0_s0_s0.json',
        'off150_dh': f'{base}/hier_audit_off150_landing_dh_w1p0_s0_s0.json',
    }
    
    data = {}
    for k, p in runs.items():
        succ, row = load_ep(p)
        data[k] = (succ, row)
        rate = sum(succ) / len(succ) * 100
        print(f"{k:18s}: {rate:5.1f}% ({sum(succ)}/{len(succ)})")
        
    print("\n" + "="*80)
    print("MCNEMAR PAIRED TESTS ON N=1,000 EPISODES")
    print("="*80)
    
    comparisons = [
        # Horizon 150 (Headline Long-Horizon Comparisons)
        ('LeOM Hilbert vs Flat pi (off150)', 'off150_hilbert', 'off150_pi'),
        ('LeOM Hilbert vs Proposer-Only (off150)', 'off150_hilbert', 'off150_proposer'),
        ('Proposer-Only vs Flat pi (off150)', 'off150_proposer', 'off150_pi'),
        ('LeOM Hilbert vs Fixed d_H (off150)', 'off150_hilbert', 'off150_dh'),
        
        # Horizon 100 (Medium-Horizon & Ablation Comparisons)
        ('LeOM Hilbert vs Flat pi (off100)', 'off100_hilbert', 'off100_pi'),
        ('Proposer-Only vs Flat pi (off100)', 'off100_proposer', 'off100_pi'),
        ('LeOM Snap 0 vs Flat pi (off100)', 'off100_snap0', 'off100_pi'),
        ('LeOM Snap 0 vs Proposer-Only (off100)', 'off100_snap0', 'off100_proposer'),
        ('LeOM Snap 0 vs LeOM Snap 8 (off100)', 'off100_snap0', 'off100_hilbert'),
        ('LeOM Landing vs Blind Commanded (off100)', 'off100_hilbert', 'off100_commanded'),
        ('LeOM w_fail=5 vs w_fail=0 (off100)', 'off100_hilbert', 'off100_wfail0'),
        ('LeOM Hilbert vs Fixed d_H (off100)', 'off100_hilbert', 'off100_dh'),
        
        # Horizon 50 (Short-Horizon Inversion Comparisons)
        ('Flat pi vs Proposer-Only (off50)', 'off50_pi', 'off50_proposer'),
        ('Flat pi vs LeOM Hilbert (off50)', 'off50_pi', 'off50_hilbert'),
        ('Proposer-Only vs LeOM Hilbert (off50)', 'off50_proposer', 'off50_hilbert'),
    ]
    
    for label, kA, kB in comparisons:
        succA, _ = data[kA]
        succB, _ = data[kB]
        res = mcnemar(succA, succB)
        rateA = sum(succA) / len(succA) * 100
        rateB = sum(succB) / len(succB) * 100
        diff = rateA - rateB
        print(f"\n--- {label} ---")
        print(f"Rates: {rateA:.1f}% vs {rateB:.1f}% (Δ = {diff:+.1f} pp)")
        print(f"Contingency: A wins={res['a_wins']}, B wins={res['b_wins']}, Both win={res['both_win']}, Both fail={res['both_fail']}")
        print(f"Discordant pairs: {res['discordant']} ({res['discordant']/res['n']*100:.1f}%)")
        print(f"McNemar chi2 (corrected): {res['chi2']:.3f}")
        print(f"Exact two-sided p-value:  {res['p_exact']:.3e}")

if __name__ == '__main__':
    main()
