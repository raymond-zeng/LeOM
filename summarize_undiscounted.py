import csv
from collections import defaultdict

def main():
    path = 'results/undiscounted_eval/pusht/eval.csv'
    with open(path) as f:
        rows = list(csv.DictReader(f))

    hdr = ['tag', 'cost', 'w_dist', 'min_hop_dist', 'seed', 'success_rate', 'real_hop_success', 'steps_per_hop', 'eval_wall_s']
    fmt_str = '{:<32} {:<15} {:<8} {:<14} {:<6} {:<14} {:<18} {:<15} {:<12}'
    print(fmt_str.format(*hdr))
    print('-' * 135)
    for row in rows:
        tag = row['tag']
        cost = row['cost']
        w = row['w_dist']
        mhd = str(round(float(row['min_hop_dist']), 3))
        s = row['seed']
        sr = f"{float(row['success_rate']):.1f}%"
        rhs = f"{float(row['real_hop_success'])*100:.2f}%"
        sph = f"{float(row['steps_per_hop']):.2f}"
        ew = f"{float(row['eval_wall_s']):.1f}s"
        print(fmt_str.format(tag, cost, w, mhd, s, sr, rhs, sph, ew))

    # Group by condition across seeds
    groups = defaultdict(list)
    hops_groups = defaultdict(list)
    for row in rows:
        key = (row['cost'], float(row['w_dist']), float(row['min_hop_dist']))
        groups[key].append(float(row['success_rate']))
        hops_groups[key].append(float(row['steps_per_hop']))

    print("\n" + "=" * 90)
    print("AGGREGATED MULTI-SEED SUMMARY (Mean ± StdErr across seeds)")
    print("=" * 90)
    print(f"{'Cost Metric':<16} {'w_dist':<8} {'MinHopDist':<12} {'N':<4} {'Success Rate (Mean ± SE)':<25} {'Steps / Hop':<15}")
    print("-" * 90)
    for (cost, w, mhd), vals in sorted(groups.items()):
        n = len(vals)
        mean = sum(vals) / n
        se = (sum((x - mean) ** 2 for x in vals) / (n - 1)) ** 0.5 / (n ** 0.5) if n > 1 else 0.0
        se_str = f"+/- {se:.1f}%" if n > 1 else "(s0 only)"
        mean_steps = sum(hops_groups[(cost, w, mhd)]) / n
        print(f"{cost:<16} {w:<8} {mhd:<12.3f} {n:<4} {mean:.1f}% {se_str:<18} {mean_steps:.2f}")

if __name__ == '__main__':
    main()
