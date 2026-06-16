"""
aggregate_bio.py
================
Reads all bio_*.json files from a results directory and prints a
consolidated summary table, suitable for inclusion in a paper.

Usage:
    python3 aggregate_bio.py --indir results_bio
    python3 aggregate_bio.py --indir $HOME/output/results_bio --latex
"""

import argparse
import glob
import json
import math
import os


BIOLOGICAL = {
    'ANK': {'S_conf': 5.1,  'k_eff_bio': 34,   'n_clusters': 3,
            'total_basins': 1000, 'k_single_obs': 15},
    'LRR': {'S_conf': 6.0,  'k_eff_bio': 64,   'n_clusters': 4,
            'total_basins': 1000, 'k_single_obs': 100},
    'TPR': {'S_conf': 10.4, 'k_eff_bio': 1350, 'n_clusters': 3,
            'total_basins': 1000, 'k_single_obs': 150},
}


def load_results(indir):
    results = []
    for path in sorted(glob.glob(os.path.join(indir, 'bio_*.json'))):
        with open(path) as f:
            results.append(json.load(f))
    return results


def print_table(results, latex=False):
    # ----------------------------------------------------------------
    # Table 1: Uniform measure, all L choices
    # ----------------------------------------------------------------
    print()
    print("Table 1: Uniform measure — partition statistics vs biological targets")
    print()

    hdr = (f"{'Task':>4}  {'Family':6}  {'L_ch':8}  {'L':>5}  "
           f"{'k_mean':>7}  {'k_mode':>6}  {'KL_BE':>7}  {'KL_geo':>7}  "
           f"{'KL_rat':>7}  {'PL_exp':>7}  {'S_conf':>7}")
    print(hdr)
    print("-" * len(hdr))

    for r in sorted(results, key=lambda x: x['task']):
        if r['measure'] != 'uniform':
            continue
        print(f"{r['task']:>4}  {r['family']:6}  {r['L_choice']:8}  "
              f"{r['L']:>5}  {r['k_mean']:>7.2f}  {r['k_mode']:>6}  "
              f"{r['kl_be']:>7.4f}  {r['kl_geom']:>7.4f}  "
              f"{r['kl_ratio']:>7.2f}  {r['power_law_exp']:>7.3f}  "
              f"{r['S_conf']:>7.1f}")

    # ----------------------------------------------------------------
    # Table 2: Measure comparison at L_res
    # ----------------------------------------------------------------
    print()
    print("Table 2: Measure comparison at L_res — uniform vs RR vs k-constrained")
    print()

    hdr2 = (f"{'Family':6}  {'Measure':20}  {'L':>5}  "
            f"{'k_mean':>7}  {'k_mode':>6}  {'KL_BE':>7}  {'KL_geo':>7}  "
            f"{'PL_exp':>7}  {'S_conf':>7}")
    print(hdr2)
    print("-" * len(hdr2))

    for r in sorted(results, key=lambda x: (x['family'], x['task'])):
        if r['L_choice'] != 'L_res':
            continue
        extra = ''
        if r['measure'] == 'k_constrained':
            extra = f" k<={r.get('k_eff','?')}"
        elif r['measure'] == 'rr':
            extra = f" acc={r.get('rr_accept_rate',0):.2f}"
        label = r['measure'] + extra
        print(f"{r['family']:6}  {label:20}  {r['L']:>5}  "
              f"{r['k_mean']:>7.2f}  {r['k_mode']:>6}  "
              f"{r['kl_be']:>7.4f}  {r['kl_geom']:>7.4f}  "
              f"{r['power_law_exp']:>7.3f}  {r['S_conf']:>7.1f}")

    # ----------------------------------------------------------------
    # Table 3: mu scan — rr_penalised
    # ----------------------------------------------------------------
    rr_pen = [r for r in results if r['measure'].startswith('rr_pen')]
    if rr_pen:
        # Biological targets from analyse_basin_sizes.py (OLS, size >= 2)
        bio_targets = {
            'ANK': (1.499, 0.013),
            'LRR': (1.383, 0.010),
            'TPR': (0.890, 0.007),
        }
        print()
        print("Table 3: RR-penalised mu scan — power-law exponent vs mu")
        print()
        print("  Biological targets (OLS on basin size >= 2, J. Marchi data):")
        for fam, (exp, se) in bio_targets.items():
            print(f"    {fam}: {exp:.3f} +/- {se:.3f}")
        print()
        print(f"  {'Task':>4}  {'Family':6}  {'mu':>6}  {'k_mean':>7}  "
              f"{'k_mode':>6}  {'PL_exp':>7}  {'|PL-bio|':>9}  {'rr_acc':>7}")
        print("  " + "-" * 62)
        for r in sorted(rr_pen, key=lambda x: (x['family'], x.get('mu', 0))):
            mu      = r.get('mu', float('nan'))
            pl      = r['power_law_exp']
            fam     = r['family']
            bio_exp = bio_targets.get(fam, (float('nan'), 0))[0]
            err     = abs(pl - bio_exp) if not math.isnan(pl) else float('nan')
            bio_se  = bio_targets.get(fam, (0, 0))[1]
            marker  = '  <-- best' if (not math.isnan(err) and err < bio_se * 2) else ''
            print(f"  {r['task']:>4}  {fam:6}  {mu:>6.1f}  "
                  f"{r['k_mean']:>7.2f}  {r['k_mode']:>6}  {pl:>7.3f}  "
                  f"{err:>9.3f}  "
                  f"{r.get('rr_accept_rate', 0):>7.3f}{marker}")
        print()
        print("  mu* (closest PL_exp to biological target) per family:")
        for fam in ['ANK', 'LRR', 'TPR']:
            bio_exp = bio_targets.get(fam, (float('nan'), 0))[0]
            fam_res = [r for r in rr_pen
                       if r['family'] == fam
                       and not math.isnan(r.get('power_law_exp', float('nan')))]
            if not fam_res:
                print(f"    {fam}: no results yet")
                continue
            best = min(fam_res, key=lambda r: abs(r['power_law_exp'] - bio_exp))
            print(f"    {fam}: mu*={best.get('mu','?'):.1f}  "
                  f"PL_exp={best['power_law_exp']:.3f}  "
                  f"(bio target={bio_exp:.3f})  "
                  f"k_mean={best['k_mean']:.2f}  k_mode={best['k_mode']}")

    # ----------------------------------------------------------------
    # Table 4: Key matching — which (L, measure) best reproduces biology
    # ----------------------------------------------------------------
    print()
    print("Table 4: Biological targets vs best-matching partition predictions")
    print()

    print(f"{'Family':6}  {'Target':30}  {'Biological':12}  {'Best match':12}  {'Task':>4}")
    print("-" * 70)

    for fam, bd in BIOLOGICAL.items():
        fam_results = [r for r in results if r['family'] == fam]

        # Which task has power_law_exp closest to -1.0?
        best_pl = min(
            (r for r in fam_results if not math.isnan(r.get('power_law_exp', float('nan')))),
            key=lambda r: abs(r['power_law_exp'] - 1.0),
            default=None
        )
        # Which task has k_mode closest to n_clusters?
        best_km = min(
            fam_results,
            key=lambda r: abs(r['k_mode'] - bd['n_clusters']),
            default=None
        )
        # Which task has KL_BE smallest (best BE fit)?
        best_be = min(fam_results, key=lambda r: r['kl_be'], default=None)

        print(f"{fam:6}  {'Power-law exponent ~1.0':30}  "
              f"{'~1.0':12}  "
              f"{best_pl['power_law_exp']:.3f} (t{best_pl['task']}) " if best_pl
              else f"{fam:6}  {'Power-law exponent ~1.0':30}  {'~1.0':12}  {'no data':12}  {'':>4}")
        print(f"{'':6}  {'k_mode ~ n_clusters':30}  "
              f"{bd['n_clusters']:12}  "
              f"{best_km['k_mode']} (t{best_km['task']})" if best_km else "")
        print(f"{'':6}  {'Bose-Einstein fit (KL)':30}  "
              f"{'—':12}  "
              f"{best_be['kl_be']:.4f} (t{best_be['task']})" if best_be else "")
        print()


def print_latex_table(results):
    """Minimal LaTeX table for the paper."""
    print()
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Partition model predictions vs repeat-protein basin data}")
    print(r"\begin{tabular}{llrrrrrr}")
    print(r"\toprule")
    print(r"Family & $L$ choice & $L$ & $\bar{k}$ & $k^*$ & "
          r"$D_\mathrm{KL}(\mathrm{BE})$ & $D_\mathrm{KL}(\mathrm{geo})$ "
          r"& PL exp \\")
    print(r"\midrule")
    for r in sorted(results, key=lambda x: x['task']):
        if r['measure'] != 'uniform':
            continue
        print(f"{r['family']} & {r['L_choice']} & {r['L']} & "
              f"{r['k_mean']:.1f} & {r['k_mode']} & "
              f"{r['kl_be']:.3f} & {r['kl_geom']:.3f} & "
              f"{r['power_law_exp']:.2f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


def main():
    parser = argparse.ArgumentParser(description='aggregate_bio.py')
    parser.add_argument('--indir',  type=str, default='results_bio')
    parser.add_argument('--latex',  action='store_true')
    args = parser.parse_args()

    results = load_results(args.indir)
    if not results:
        print(f"No results found in {args.indir}")
        print("Run mc_bio_comparison.py first.")
        return

    print(f"Loaded {len(results)} result files from {args.indir}")
    print_table(results)

    if args.latex:
        print_latex_table(results)


if __name__ == '__main__':
    main()
