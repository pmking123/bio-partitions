"""
figure2_entropy_decomposition.py
=================================
Figure 2 for King (2026) "Repeat protein evolutionary landscapes
follow Rogers-Ramanujan partition statistics".

Visualises the five-level entropy hierarchy from Marchi et al. (2019)
Table 1 as a normalised ladder diagram, with partition model predictions
overlaid as horizontal reference lines.

Each family panel shows S_rand, S_1, S_ir, S_{ir,lam}, S_2, S_full
normalised by S_rand, as a descending step ladder.  The partition
model predictions sqrt(2/5) (M5, conservation step) and 2/sqrt(5)
(M4->M5, interaction step) are shown as dashed horizontal lines.

OUTPUT
------
figure2_entropy_decomposition.pdf   (vector, for LaTeX inclusion)
figure2_entropy_decomposition.tiff  (300 dpi, for PLOS submission)

USAGE
-----
    python3 figure2_entropy_decomposition.py [--outdir DIR]

Default output directory is the current working directory.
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

# Entropy hierarchy from Marchi et al. (2019) Table 1, all in bits
ENTROPY = {
    'ANK': {
        'S_rand':    290,
        'S_1':       181.0,
        'S_ir':      176.7,
        'S_ir_lam':  172.0,
        'S_2':       169.7,
        'S_full':    167.2,
    },
    'LRR': {
        'S_rand':    211,
        'S_1':       130.0,
        'S_ir':      123.1,
        'S_ir_lam':  118.8,
        'S_2':       114.0,
        'S_full':    113.2,
    },
    'TPR': {
        'S_rand':    299,
        'S_1':       169.0,
        'S_ir':      157.6,
        'S_ir_lam':  146.9,
        'S_2':       145.4,
        'S_full':    141.4,
    },
}

# Partition model predictions (exact values)
# sqrt(2/5): M5 (RR) / M0 (random) ratio  -- conservation step benchmark
# 2/sqrt(5): M5 (RR) / M4 (distinct)      -- interaction step benchmark
R_M5       = math.sqrt(2 / 5)          # 0.6325
R_M4_TO_M5 = 2 / math.sqrt(5)          # 0.8944

# Entropy levels to plot, in descending order, with display labels
LEVELS = [
    ('S_rand',   r'$S_\mathrm{rand}$'),
    ('S_1',      r'$S_1$'),
    ('S_ir',     r'$S_\mathrm{ir}$'),
    ('S_ir_lam', r'$S_{\mathrm{ir},\lambda}$'),
    ('S_2',      r'$S_2$'),
    ('S_full',   r'$S_\mathrm{full}$'),
]

FAMILIES = ['ANK', 'LRR', 'TPR']

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

# Colours: one per entropy level, chosen to be colour-blind safe
# (Paul Tol's muted palette)
LEVEL_COLORS = {
    'S_rand':   '#332288',
    'S_1':      '#117733',
    'S_ir':     '#44AA99',
    'S_ir_lam': '#88CCEE',
    'S_2':      '#DDCC77',
    'S_full':   '#CC6677',
}

PANEL_LABELS = ['(A)', '(B)', '(C)']

FAMILY_TITLES = {
    'ANK': 'ANK (ankyrin repeats)',
    'LRR': 'LRR (leucine-rich repeats)',
    'TPR': 'TPR (tetratricopeptide repeats)',
}


def make_figure(outdir):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.5), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.18, top=0.88,
                        wspace=0.08)

    for ax, fam, panel_label in zip(axes, FAMILIES, PANEL_LABELS):
        d      = ENTROPY[fam]
        S_rand = d['S_rand']

        # Normalised entropy values for each level
        vals   = {key: d[key] / S_rand for key, _ in LEVELS}
        ys     = [vals[key] for key, _ in LEVELS]
        labels = [lab for _, lab in LEVELS]
        xs     = list(range(len(LEVELS)))

        # --- Ladder: filled markers connected by vertical lines ---
        ax.plot(xs, ys,
                color='#333333', linewidth=1.2,
                zorder=2)

        for i, (key, _) in enumerate(LEVELS):
            ax.scatter(xs[i], ys[i],
                       s=80,
                       color=LEVEL_COLORS[key],
                       edgecolors='#333333',
                       linewidths=0.8,
                       zorder=3)

        # --- Partition model reference lines ---
        ax.axhline(R_M5,
                   color='#AA3377', linestyle='--', linewidth=1.2,
                   zorder=1, alpha=0.85,
                   label=r'$\sqrt{2/5}$ (M5)')
        ax.axhline(R_M4_TO_M5,
                   color='#EE7733', linestyle=':', linewidth=1.4,
                   zorder=1, alpha=0.85,
                   label=r'$2/\sqrt{5}$ (M4$\to$M5)')

        # --- Annotations ---
        # Arrows are avoided because the two ratios (S_1/S_rand and
        # S_full/S_1) are measured on different baselines and cannot both
        # be represented honestly as arrow lengths on the same y-axis.
        # Instead, a text box in the upper-right corner of each panel
        # states both computed ratios explicitly, and small horizontal
        # tick marks highlight the S_1 and S_full data points.

        r_cons     = vals['S_1']        # S_1   / S_rand
        r_full     = vals['S_full']     # S_full / S_rand
        r_int_step = r_full / r_cons    # S_full / S_1

        # Horizontal tick marks on S_1 and S_full to draw the eye
        for x_tick, y_tick, col in [(1, r_cons, LEVEL_COLORS['S_1']),
                                    (5, r_full, LEVEL_COLORS['S_full'])]:
            ax.plot([x_tick - 0.3, x_tick + 0.3], [y_tick, y_tick],
                    color=col, linewidth=2.0, zorder=4, solid_capstyle='round')

        # Text box: computed ratios
        textstr = (f'$S_1/S_{{\\rm rand}} = {r_cons:.3f}$\n'
                   f'$S_{{\\rm full}}/S_1\\ = {r_int_step:.3f}$')
        ax.text(0.97, 0.97, textstr,
                transform=ax.transAxes,
                fontsize=7.5,
                va='top', ha='right',
                linespacing=1.6,
                bbox=dict(boxstyle='round,pad=0.35',
                          facecolor='white',
                          edgecolor='#cccccc',
                          alpha=0.95),
                zorder=5)

        # --- Axes formatting ---
        ax.set_xlim(-0.5, len(LEVELS) - 0.5)
        ax.set_ylim(0.42, 1.08)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=9, rotation=30, ha='right')
        ax.tick_params(axis='y', labelsize=9)
        ax.set_title(f'{panel_label}  {FAMILY_TITLES[fam]}',
                     fontsize=9, pad=6)

        # Grid
        ax.yaxis.grid(True, linestyle=':', linewidth=0.5,
                      color='#cccccc', zorder=0)
        ax.set_axisbelow(True)

    # y-axis label on leftmost panel only (sharey)
    axes[0].set_ylabel(r'Entropy ratio $S / S_\mathrm{rand}$', fontsize=10)

    # Legend (shared, placed below the panels)
    handles = [
        plt.Line2D([0], [0], color='#AA3377', linestyle='--',
                   linewidth=1.2,
                   label=r'$\sqrt{2/5} = 0.6325$ (M5 prediction)'),
        plt.Line2D([0], [0], color='#EE7733', linestyle=':',
                   linewidth=1.4,
                   label=r'$2/\sqrt{5} = 0.8944$ (M4$\to$M5 prediction)'),
    ]
    fig.legend(handles=handles,
               loc='lower center',
               ncol=2,
               fontsize=8.5,
               frameon=True,
               framealpha=0.9,
               bbox_to_anchor=(0.53, -0.02))

    # Save
    pdf_path  = os.path.join(outdir, 'figure2_entropy_decomposition.pdf')
    tiff_path = os.path.join(outdir, 'figure2_entropy_decomposition.tiff')

    fig.savefig(pdf_path,  bbox_inches='tight', dpi=300)
    fig.savefig(tiff_path, bbox_inches='tight', dpi=300)
    plt.close(fig)

    print(f'Saved: {pdf_path}')
    print(f'Saved: {tiff_path}')
    print()
    print('Figure 2 caption (suggested):')
    print()
    print('Fig 2. Entropy decomposition of repeat protein families compared to')
    print('partition model predictions.')
    print('Each panel shows the five-level entropy hierarchy from Marchi et al.')
    print('(2019) Table 1, normalised by S_rand, for (A) ANK, (B) LRR, (C) TPR.')
    print('Filled circles mark each entropy level; the connecting line guides')
    print('the eye through the hierarchy from random (S_rand, top) to full')
    print('pairwise model (S_full, bottom).')
    print('Dashed horizontal line: partition model M5 prediction sqrt(2/5) = 0.6325,')
    print('the predicted ratio of RR to unrestricted partition entropy, corresponding')
    print('to the conservation step S_1/S_rand.')
    print('Dotted horizontal line: M4->M5 prediction 2/sqrt(5) = 0.8944, the')
    print('predicted interaction step S_full/S_1.')
    print('Numerical values of S_1/S_rand (green) and S_full/S_1 (red) are')
    print('annotated on each panel with double-headed arrows.')


def main():
    parser = argparse.ArgumentParser(
        description='Generate Figure 2: entropy decomposition')
    parser.add_argument('--outdir', type=str, default='.',
                        help='Output directory (default: current directory)')
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    make_figure(args.outdir)


if __name__ == '__main__':
    main()
