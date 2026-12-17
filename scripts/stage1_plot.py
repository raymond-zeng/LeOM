"""Generate the Stage 1 figure from stage1_report.py outputs."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def main():
    root = Path('results/phase1/stage1')

    def read(file):
        with (root / file).open() as f:
            return list(csv.DictReader(f))

    rates = read('rates.csv')
    contrasts = {r['contrast']: r for r in read('contrasts.csv')}
    ink = '#162b40'
    teal = '#027568'
    orange = '#bc551e'
    blue = '#3457a5'
    plt.rcParams.update(
        {
            'axes.spines.right': False,
            'axes.spines.top': False,
            'axes.edgecolor': '#aab6c1',
            'font.size': 10,
            'text.color': ink,
            'axes.labelcolor': ink,
            'xtick.color': ink,
            'ytick.color': ink,
            'axes.titleweight': 'bold',
            'axes.titlepad': 14,
            'pdf.fonttype': 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3), gridspec_kw=dict(width_ratios=[1, 1, 1.34]))
    fig.subplots_adjust(top=0.76, bottom=0.25, left=0.055, right=0.97, wspace=0.38)
    fig.text(
        0.055,
        0.92,
        'PushT   /   What changes when the planner searches more candidates?',
        fontsize=17,
        weight='bold',
    )
    fig.text(
        0.055,
        0.85,
        '1,000 paired starts from 176 episodes    •    Offset 150    •    Flow M8, radius 12    •    One training seed',
        fontsize=11,
    )
    for ax, key, title in zip(
        axes[:2], ['success_pct', 'selected_direct_pct'], ['Task success', 'Direct goal selected']
    ):
        ax.set_title(title, loc='left')
        ax.set_xticks([0, 1, 2], ['8', '64', '768'])
        ax.set_xlabel('Candidates at depth one', labelpad=8)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis='y', color='#e1e8ed')
        ax.set_axisbelow(True)
        for j, (label, color, marker) in enumerate(
            [('Command', orange, 's'), ('Geometry', blue, '^'), ('Option model', teal, 'o')]
        ):
            data = [float(rates[ix][key]) for ix in [2 + j, 5 + j, 8 + j]]
            ax.plot(data, color=color, lw=2, marker=marker, label=label)
    axes[0].axhline(float(rates[0]['success_pct']), color=ink, ls='--', lw=1.4, label='Uniform proposer')
    axes[0].legend(loc='lower left', bbox_to_anchor=(-0.04, -0.43), ncol=2, frameon=False, fontsize=9)
    ax = axes[2]
    ax.set_title('Paired success differences', loc='left')
    ax.axvline(0, color='#7c8fa0', lw=1)
    labels = [
        'OM vs proposer',
        'OM vs command',
        'OM vs geometry',
        'OM vs OM at K=1',
        'M8 vs M1 model',
        'Ensemble vs M8',
    ]
    keys = [
        'OM/OM minus Proposer uniform',
        'OM/OM minus Cmd/Cmd',
        'OM/OM minus Geo/Geo',
        'OM/OM minus OM 768',
        'M8 matched minus OM/OM',
        'Ensemble minus M8 matched',
    ]
    ax.set_yticks(np.arange(len(keys)), labels, fontsize=9)
    for y, key in enumerate(keys):
        d = contrasts[key]
        x, lo, hi = [float(d[k]) for k in ('pp', 'lo', 'hi')]
        color = teal if y < 4 else blue
        ax.plot([lo, hi], [y, y], color=color, lw=2)
        ax.plot(x, y, 'o', color=color)
        ax.text(x, y - 0.2, f'{x:+.1f}', ha='center', va='bottom', fontsize=9)
    ax.set_ylim(len(keys) - 0.55, -0.8)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Percentage points, 95% interval', labelpad=8)
    fig.text(
        0.36,
        0.064,
        'Direct selection excludes forced goal snaps. Right panel uses depth five and width 768 unless marked.',
        fontsize=9,
    )
    fig.text(
        0.36,
        0.028,
        'OM uses the M1-adapted model. Intervals resample source episodes. The left panels show point estimates.',
        fontsize=9,
    )
    for extension in ('png', 'pdf'):
        fig.savefig(root / f'stage1.{extension}', dpi=190, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
