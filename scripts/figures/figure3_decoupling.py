"""
figure3_decoupling.py
=====================
Figure 3 for King (2026) "Repeat protein evolutionary landscapes
follow Rogers-Ramanujan partition statistics".

Visualises the decoupling test: S_conf(pairs) vs S_conf(single)
for the three repeat protein families.

Single panel: scatter plot of S_conf(pairs) against S_conf(single),
with the independence line S_p = 2*S_s as a dashed reference.
Arrows show the signed mutual information I for each family.

OUTPUT
------
figure3_decoupling.pdf    (vector, for LaTeX inclusion)
figure3_decoupling.tiff   (300 dpi, for PLOS submission)

USAGE
-----
    python3 figure3_decoupling.py [--outdir DIR]
"""

import argparse
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# Configurational entropies from the basin size data (analyse_basin_sizes.py)
DATA = {
    'ANK': {'S_pairs': 5.0914, 'S_single': 3.4437,
            'k_pairs': 1274,   'k_single': 42},
    'LRR': {'S_pairs': 6.0295, 'S_single': 3.3382,
            'k_pairs': 1157,   'k_single': 80},
    'TPR': {'S_pairs': 10.4205, 'S_single': 3.8020,
            'k_pairs': 4368,   'k_single': 100},
}

FAMILIES = ['ANK', 'LRR', 'TPR']

# Colours per family (Paul Tol's bright palette, colour-blind safe)
FAM_COLORS = {
    'ANK': '#4477AA',
    'LRR': '#EE6677',
    'TPR': '#228833',
}

FAM_MARKERS = {
    'ANK': 'o',
    'LRR': 's',
    'TPR': '^',
}


def make_figure(outdir):
    fig, ax = plt.subplots(1, 1, figsize=(5.0, 4.5))
    fig.subplots_adjust(left=0.14, right=0.95, bottom=0.13, top=0.92)

    # Independence line: S_p = 2 * S_s
    s_s_vals = np.linspace(2.8, 4.5, 200)
    ax.plot(s_s_vals, 2 * s_s_vals,
            color='#888888', linestyle='--', linewidth=1.2,
            zorder=1, label=r'$S_p = 2\,S_s$ (independence)')

    for fam in FAMILIES:
        d   = DATA[fam]
        S_s = d['S_single']
        S_p = d['S_pairs']
        I   = 2 * S_s - S_p

        # Data point
        ax.scatter(S_s, S_p,
                   s=100,
                   color=FAM_COLORS[fam],
                   marker=FAM_MARKERS[fam],
                   edgecolors='#333333',
                   linewidths=0.8,
                   zorder=3,
                   label=fam)

        # Arrow from independence prediction (S_s, 2*S_s) to observed (S_s, S_p)
        ax.annotate('',
                    xy=(S_s, S_p),
                    xytext=(S_s, 2 * S_s),
                    arrowprops=dict(
                        arrowstyle='->', color=FAM_COLORS[fam],
                        lw=1.4,
                        connectionstyle='arc3,rad=0.0',
                        shrinkB=6))

        # Label the I value next to the arrow.
        # For families with a short arrow (small |I|), placing the label
        # at the arrow midpoint risks overlapping the independence line.
        # Strategy: place the label below the observed point for I > 0,
        # and above for I < 0, with a small offset away from the line.
        sign = '+' if I >= 0 else ''

        if fam == 'LRR':
            # Short arrow: place label below the observed S_p point,
            # offset left to stay clear of the ANK annotation
            ax.text(S_s - 0.06, S_p - 0.35,
                    f'$I={sign}{I:.2f}$',
                    ha='right', va='top', fontsize=8,
                    color=FAM_COLORS[fam])
        elif fam == 'ANK':
            # Medium arrow: place at midpoint, offset right
            mid_y = (S_p + 2 * S_s) / 2
            ax.text(S_s + 0.06, mid_y,
                    f'$I={sign}{I:.2f}$',
                    ha='left', va='center', fontsize=8,
                    color=FAM_COLORS[fam])
        else:
            # TPR: long arrow, place at midpoint, offset right
            mid_y = (S_p + 2 * S_s) / 2
            ax.text(S_s + 0.06, mid_y,
                    f'$I={sign}{I:.2f}$',
                    ha='left', va='center', fontsize=8,
                    color=FAM_COLORS[fam])

    ax.set_xlabel(r'$S_\mathrm{conf}(\mathrm{single})$ / bits', fontsize=10)
    ax.set_ylabel(r'$S_\mathrm{conf}(\mathrm{pairs})$ / bits', fontsize=10)
    ax.set_title('Decoupling of pair and single-repeat landscapes', fontsize=9, pad=6)
    ax.tick_params(labelsize=9)

    ax.set_xlim(2.8, 4.5)
    ax.set_ylim(3.5, 11.0)

    ax.legend(fontsize=8.5, loc='upper left', framealpha=0.9)
    ax.yaxis.grid(True, linestyle=':', linewidth=0.5, color='#cccccc', zorder=0)
    ax.xaxis.grid(True, linestyle=':', linewidth=0.5, color='#cccccc', zorder=0)
    ax.set_axisbelow(True)

    # Save
    pdf_path  = os.path.join(outdir, 'figure3_decoupling.pdf')
    tiff_path = os.path.join(outdir, 'figure3_decoupling.tiff')

    fig.savefig(pdf_path,  bbox_inches='tight', dpi=300)
    fig.savefig(tiff_path, bbox_inches='tight', dpi=300)
    plt.close(fig)

    print(f'Saved: {pdf_path}')
    print(f'Saved: {tiff_path}')
    print()
    print('Figure 3 caption (suggested):')
    print()
    print('Fig 3. Decoupling test: pair vs single-repeat configurational entropies.')
    print('S_conf(pairs) vs S_conf(single) for ANK (circle), LRR (square),')
    print('and TPR (triangle).')
    print('The dashed line shows the independence prediction S_p = 2*S_s.')
    print('Arrows run from the independence prediction to the observed value')
    print('for each family; the annotated value is the mutual information')
    print('I = 2*S_conf(single) - S_conf(pairs).')
    print('I > 0 (ANK, LRR): the pair landscape is less diverse than the')
    print('independent prediction (inter-repeat interactions constrain the pair space).')
    print('I < 0 (TPR): the pair landscape is more diverse than expected')
    print('(inter-repeat interactions create basin structure not present')
    print('in either repeat alone).')
    print('The ordering I: ANK > LRR > TPR mirrors the known interaction')
    print('strength ordering.')


def main():
    parser = argparse.ArgumentParser(
        description='Generate Figure 3: decoupling test')
    parser.add_argument('--outdir', type=str, default='.',
                        help='Output directory (default: current directory)')
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    make_figure(args.outdir)


if __name__ == '__main__':
    main()
