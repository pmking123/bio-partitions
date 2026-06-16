"""
figure1_rank_frequency.py
=========================
Figure 1 for King (2026) "Repeat protein evolutionary landscapes
follow Rogers-Ramanujan partition statistics".

Log-log rank-frequency plots of basin sizes for the three repeat
protein families (pairs), with partition model predictions overlaid.

Each panel shows:
  - Biological basin sizes (from J. Marchi, pers. comm.) as filled circles
  - OLS power-law fit on large basins (size >= 10) as a solid line,
    with the fitted exponent and 95% CI annotated
  - The two-regime structure indicated by a vertical dashed line at
    the crossover rank

Once the fine MC scan results are available (tasks 33-43 from
mc_bio_comparison.py), the following overlays can be activated by
setting MU_STAR and uncommenting the MC overlay section:
  - RR uniform ensemble (mu=0) as a dotted line
  - Best-matching penalised RR ensemble (mu=mu*) as a dashed line

OUTPUT
------
figure1_rank_frequency.pdf    (vector, for LaTeX inclusion)
figure1_rank_frequency.tiff   (300 dpi, for PLOS submission)

USAGE
-----
    python3 figure1_rank_frequency.py [--datadir DIR] [--outdir DIR]

    --datadir   directory containing basin_sizes_*.txt files (default: .)
    --outdir    output directory (default: .)

MC OVERLAY (once fine scan results are in)
------------------------------------------
Set the MU_STAR dict below to the fitted values from aggregate_bio.py,
then uncomment the 'MC overlay' block in make_panel().
The MC histogram data should be saved as JSON by mc_bio_comparison.py
task outputs; set MC_RESULTS_DIR to the directory containing them.
"""

import argparse
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FAMILIES = ["ANK", "LRR", "TPR"]

FAMILY_TITLES = {
    "ANK": "ANK (ankyrin repeats)",
    "LRR": "LRR (leucine-rich repeats)",
    "TPR": "TPR (tetratricopeptide repeats)",
}

PANEL_LABELS = ["(A)", "(B)", "(C)"]

# Colours per family
FAM_COLORS = {
    "ANK": "#4477AA",
    "LRR": "#EE6677",
    "TPR": "#228833",
}

# OLS fitted exponents from analyse_basin_sizes.py (size >= 2)
BIO_EXPONENTS = {
    "ANK": (1.499, 0.013),  # (exponent, se_95ci/1.96)
    "LRR": (1.383, 0.010),
    "TPR": (0.890, 0.007),
}

# Crossover basin sizes (approximate, from 2.4 broken power-law analysis)
CROSSOVER_SIZE = {
    "ANK": 10,
    "LRR": 10,
    "TPR": 10,
}

# ---------------------------------------------------------------------------
# MC overlay configuration (fill in after fine scan results arrive)
# ---------------------------------------------------------------------------
# Set MU_STAR to the best-matching mu values from aggregate_bio.py.
# Leave as None to suppress the MC overlay (biological data only).
#
# Example (to be updated once cluster results are in):
#   MU_STAR = {'ANK': 1.5, 'LRR': 1.3, 'TPR': 0.8}
MU_STAR = None  # TODO: update after fine scan

# Directory containing mc_bio_comparison.py JSON output files.
# Only needed if MU_STAR is not None.
MC_RESULTS_DIR = "./results_bio"

# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def load_basin_sizes(datadir):
    """Load basin size arrays for all three families (pairs only)."""
    data = {}
    for fam in FAMILIES:
        fname = f"basin_sizes_{fam}_pairs.txt"
        path = os.path.join(datadir, fname)
        if not os.path.exists(path):
            print(f"WARNING: {path} not found.", file=sys.stderr)
            continue
        with open(path) as f:
            vals = [int(x.strip()) for x in f if x.strip()]
        data[fam] = np.array(sorted(vals, reverse=True), dtype=np.int64)
    return data


def fit_ols(arr, min_size=2):
    """OLS fit on log-log rank-frequency for basins >= min_size."""
    sub = arr[arr >= min_size].astype(float)
    n = len(sub)
    if n < 4:
        return float("nan"), float("nan"), float("nan"), n
    xs = np.log(np.arange(1, n + 1))
    ys = np.log(sub)
    slope, intercept, r, p, se = stats.linregress(xs, ys)
    return float(-slope), float(1.96 * se), float(r**2), n


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def make_panel(ax, fam, arr, panel_label):
    """Draw one panel of the rank-frequency figure."""

    n = len(arr)
    ranks = np.arange(1, n + 1)
    sizes = arr.astype(float)

    # --- Biological data points ---
    ax.scatter(
        ranks,
        sizes,
        s=8,
        color=FAM_COLORS[fam],
        alpha=0.7,
        linewidths=0,
        zorder=3,
        label="Biological data",
    )

    # --- OLS fit line (size >= 2, plotted over the full range) ---
    exp_val, ci95, r2, n_fit = fit_ols(arr, min_size=2)
    if not math.isnan(exp_val):
        # Fit the intercept on the large-basin end
        sub = arr[arr >= 2].astype(float)
        m = len(sub)
        xs = np.log(np.arange(1, m + 1))
        ys = np.log(sub)
        sl, intercept, _, _, _ = stats.linregress(xs, ys)

        rank_fit = np.logspace(0, np.log10(m), 200)
        size_fit = np.exp(intercept) * rank_fit**sl
        ax.plot(
            rank_fit,
            size_fit,
            color="#333333",
            linestyle="-",
            linewidth=1.2,
            zorder=2,
            alpha=0.8,
            label=rf"OLS fit $\alpha={exp_val:.3f}\pm{ci95:.3f}$",
        )

    # --- Crossover indicator ---
    cross_size = CROSSOVER_SIZE[fam]
    cross_rank = np.searchsorted(-arr, -cross_size)
    if 0 < cross_rank < n:
        ax.axvline(
            cross_rank,
            color="#888888",
            linestyle=":",
            linewidth=1.0,
            zorder=1,
            alpha=0.7,
        )
        ax.text(
            cross_rank * 1.15,
            sizes[0] * 0.5,
            r"$n_\mathrm{cross}$",
            ha="left",
            va="center",
            fontsize=7,
            color="#888888",
        )

    # ----------------------------------------------------------------
    # MC overlay -- uncomment and populate MU_STAR once results are in
    # ----------------------------------------------------------------
    # import json, glob
    # if MU_STAR is not None:
    #     mu = MU_STAR[fam]
    #     # Load the corresponding JSON result file
    #     pattern = os.path.join(MC_RESULTS_DIR,
    #                            f'bio_*_{fam}_L_res_mu{mu}.json')
    #     files = glob.glob(pattern)
    #     if files:
    #         with open(files[0]) as f:
    #             mc = json.load(f)
    #         # mc['part_size_dist'] is {size: frequency} dict
    #         mc_dist = mc.get('part_size_dist', {})
    #         mc_sizes = np.array(sorted([int(k) for k in mc_dist],
    #                                    reverse=True))
    #         mc_freqs = np.array([mc_dist[str(s)] for s in mc_sizes],
    #                             dtype=float)
    #         mc_freqs /= mc_freqs.sum()
    #         # Scale to match biological total sequences
    #         scale = arr.sum()
    #         mc_freqs_scaled = mc_freqs * scale
    #         mc_ranks = np.arange(1, len(mc_sizes) + 1)
    #         ax.plot(mc_ranks, mc_freqs_scaled,
    #                 color='#EE7733', linestyle='--', linewidth=1.4,
    #                 zorder=2, alpha=0.85,
    #                 label=rf'RR-penalised $\mu={mu}$')
    #
    #     # RR uniform (mu=0)
    #     pattern0 = os.path.join(MC_RESULTS_DIR, f'bio_*_{fam}_L_res.json')
    #     files0 = [f for f in glob.glob(pattern0) if 'mu' not in f]
    #     if files0:
    #         with open(files0[0]) as f:
    #             mc0 = json.load(f)
    #         mc0_dist = mc0.get('part_size_dist', {})
    #         mc0_sizes = np.array(sorted([int(k) for k in mc0_dist],
    #                                     reverse=True))
    #         mc0_freqs = np.array([mc0_dist[str(s)] for s in mc0_sizes],
    #                              dtype=float)
    #         mc0_freqs /= mc0_freqs.sum()
    #         mc0_freqs_scaled = mc0_freqs * arr.sum()
    #         mc0_ranks = np.arange(1, len(mc0_sizes) + 1)
    #         ax.plot(mc0_ranks, mc0_freqs_scaled,
    #                 color='#BBBBBB', linestyle=':', linewidth=1.0,
    #                 zorder=1, alpha=0.7,
    #                 label=r'RR uniform ($\mu=0$)')
    # ----------------------------------------------------------------

    # --- Axes ---
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Rank", fontsize=10)
    if ax.get_subplotspec().colspan.start == 0:
        ax.set_ylabel("Basin size / sequences", fontsize=10)
    ax.set_title(f"{panel_label}  {FAMILY_TITLES[fam]}", fontsize=9, pad=6)
    ax.tick_params(labelsize=8)
    ax.set_xlim(0.8, n * 1.5)
    ax.set_ylim(0.8, sizes[0] * 3)

    # Grid
    ax.grid(True, which="both", linestyle=":", linewidth=0.4, color="#cccccc", zorder=0)
    ax.set_axisbelow(True)

    # Legend
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9, handlelength=1.5)

    # Annotate n_basins and S_conf
    from figure3_decoupling import DATA as dec_data  # reuse computed values

    if fam in dec_data:
        S_conf = dec_data[fam]["S_pairs"]
        ax.text(
            0.03,
            0.05,
            f"$k = {n}$\n$S_\\mathrm{{conf}} = {S_conf:.2f}$ bits",
            transform=ax.transAxes,
            fontsize=7.5,
            va="bottom",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                alpha=0.8,
                edgecolor="#cccccc",
            ),
        )


def make_figure(datadir, outdir):
    data = load_basin_sizes(datadir)
    if not data:
        print("No data found. Check --datadir.", file=sys.stderr)
        sys.exit(1)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.88, wspace=0.30)

    for ax, fam, label in zip(axes, FAMILIES, PANEL_LABELS):
        if fam not in data:
            ax.set_visible(False)
            continue
        make_panel(ax, fam, data[fam], label)

    # Save
    pdf_path = os.path.join(outdir, "figure1_rank_frequency.pdf")
    tiff_path = os.path.join(outdir, "figure1_rank_frequency.tiff")

    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(tiff_path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"Saved: {pdf_path}")
    print(f"Saved: {tiff_path}")
    print()
    print("Figure 1 caption (suggested):")
    print()
    print("Fig 1. Rank-frequency distributions of basin sizes for repeat")
    print("protein families.")
    print("Log-log rank-frequency plots for pair basins of (A) ANK, (B) LRR,")
    print("(C) TPR (data from J. Marchi, personal communication).")
    print("Filled circles: biological basin sizes sorted in descending order.")
    print("Solid line: OLS power-law fit on basins of size >= 2, with fitted")
    print("exponent and 95% CI annotated.")
    print("Dotted vertical line: approximate crossover between the large-basin")
    print("(steep) and small-basin (shallow) regimes.")
    print("The three families have distinct exponents (ANK 1.499, LRR 1.383,")
    print("TPR 0.890), spanning a range of 0.6.")


def main():
    parser = argparse.ArgumentParser(
        description="Generate Figure 1: rank-frequency distributions"
    )
    parser.add_argument(
        "--datadir",
        type=str,
        default=".",
        help="Directory containing basin_sizes_*.txt files",
    )
    parser.add_argument("--outdir", type=str, default=".", help="Output directory")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    make_figure(args.datadir, args.outdir)


if __name__ == "__main__":
    main()
