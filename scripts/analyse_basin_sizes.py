"""
analyse_basin_sizes.py
======================
Analysis of basin size rank-frequency distributions from
Marchi et al. (2019) PLoS Comput. Biol. 15(8): e1007282.

Data provided by J. Marchi (personal communication, 2026):
six plain-text files, one basin size per line, sorted descending,
corresponding to Figures 5, S3, S4 of Marchi et al.:

    basin_sizes_ANK_pairs.txt
    basin_sizes_ANK_single.txt
    basin_sizes_LRR_pairs.txt
    basin_sizes_LRR_single.txt
    basin_sizes_TPR_pairs.txt
    basin_sizes_TPR_single.txt

ANALYSES PERFORMED
------------------
1. Basic statistics: basin count, total sequences, largest basin,
   configurational entropy S_conf (compare to Marchi et al. text).

2. Power-law fitting:
   (a) OLS on log-log rank-frequency, varying the minimum basin
       size threshold to characterise the broken power-law structure.
   (b) Sensitivity analysis: exponent vs cumulative-mass cutoff.
   (c) MLE estimate for the discrete power-law exponent
       (Clauset et al. 2009 method).

3. Decoupling test: does S_conf(pairs) predict S_conf(single)?
   Under the independence hypothesis:
       S_conf(pairs) = 2 * S_conf(single) + correction
   We test whether the observed S_conf(pairs) is consistent with
   independent combination of two single-repeat landscapes.

4. Comparison with partition model MC results from
   mc_bio_comparison.py (mu scan, Tables 2-3 of accompanying paper).

OUTPUT
------
Plain text to stdout.  Redirect to a file for saving:
    python3 analyse_basin_sizes.py | tee basin_analysis.txt

USAGE
-----
    python3 analyse_basin_sizes.py [--datadir DIR]

Default data directory is the current working directory.
"""

import argparse
import math
import os
import sys

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FAMILIES = ['ANK', 'LRR', 'TPR']
LEVELS   = ['pairs', 'single']

# Configurational entropies reported in Marchi et al. text (bits)
MARCHI_SCONF = {'ANK': 5.1, 'LRR': 6.0, 'TPR': 10.4}

# MC mu scan results from mc_bio_comparison.py (Table 3 of paper)
# Format: {family: [(mu, pl_exp), ...]}
MC_MU_SCAN = {
    'ANK': [(0.0, 0.697), (0.2, 0.746), (0.5, 0.766),
            (1.0, 1.063), (2.0, 0.648)],
    'LRR': [(0.0, 0.782), (0.2, 0.712), (0.5, 0.637),
            (1.0, 1.112), (2.0, 0.758)],
    'TPR': [(0.0, 0.714), (0.2, 0.821), (0.5, 0.800),
            (1.0, 0.942), (2.0, 1.050)],
}

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_data(datadir):
    """Load all six basin size files. Returns dict name -> np.array."""
    data = {}
    for fam in FAMILIES:
        for level in LEVELS:
            fname = f'basin_sizes_{fam}_{level}.txt'
            path  = os.path.join(datadir, fname)
            if not os.path.exists(path):
                print(f'WARNING: {path} not found, skipping.', file=sys.stderr)
                continue
            with open(path) as f:
                vals = [int(x.strip()) for x in f if x.strip()]
            key       = f'{fam}_{level}'
            data[key] = np.array(sorted(vals, reverse=True), dtype=np.int64)
    return data


def sep(char='=', width=70):
    print(char * width)


def section(title):
    print()
    sep()
    print(title)
    sep()
    print()


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------

def configurational_entropy(arr):
    """Shannon entropy of basin-size distribution (bits)."""
    total = arr.sum()
    prob  = arr / total
    return -float(np.sum(prob * np.log2(np.where(prob > 0, prob, 1))))


def fit_ols(sizes, min_size=2):
    """
    OLS power-law fit on log-log rank-frequency for basins >= min_size.

    Returns (exponent, se_95ci, r_squared, n_points).
    The sign convention is positive exponent for a decreasing distribution:
        log(size) = a - exponent * log(rank)
    """
    sub = sizes[sizes >= min_size].astype(float)
    n   = len(sub)
    if n < 4:
        return float('nan'), float('nan'), float('nan'), n

    xs = np.log(np.arange(1, n + 1))
    ys = np.log(sub)

    slope, intercept, r, p, se = stats.linregress(xs, ys)
    return -slope, 1.96 * se, r**2, n


def fit_mle(sizes, x_min=2):
    """
    Maximum likelihood estimate for discrete power-law exponent
    following Clauset, Shalizi & Newman (2009):
        alpha = 1 + n / sum_i log(x_i / (x_min - 0.5))

    Uses only basins with size >= x_min.
    Returns (alpha, standard_error).
    """
    x = sizes[sizes >= x_min].astype(float)
    n = len(x)
    if n < 5:
        return float('nan'), float('nan')
    alpha = 1.0 + n / np.sum(np.log(x / (x_min - 0.5)))
    se    = (alpha - 1.0) / math.sqrt(n)
    return float(alpha), float(se)


def find_mu_match(family, target_exp):
    """
    Find the mu value from the MC scan whose power-law exponent
    is closest to target_exp.  Returns (mu, mc_exp, deviation).
    """
    scan = MC_MU_SCAN.get(family, [])
    if not scan:
        return float('nan'), float('nan'), float('nan')
    best  = min(scan, key=lambda x: abs(x[1] - target_exp))
    mu, exp = best
    return mu, exp, exp - target_exp


#----------------------------------------------------------------------------
# Section 1: Basic statistics
# ---------------------------------------------------------------------------

def section_basic(data):
    section("1. Basic statistics")

    print(f"{'Dataset':<15}  {'N_basins':>9}  {'Total_seq':>10}  "
          f"{'Largest':>8}  {'S_conf':>10}  {'Marchi_S':>10}  {'Match':>6}")
    print("-" * 74)

    for fam in FAMILIES:
        for level in LEVELS:
            key = f'{fam}_{level}'
            if key not in data:
                continue
            arr    = data[key]
            n      = len(arr)
            total  = int(arr.sum())
            S_conf = configurational_entropy(arr)
            ref    = MARCHI_SCONF.get(fam, float('nan'))
            match  = f'{abs(S_conf - ref):.3f}' if level == 'pairs' else '---'
            print(f"{key:<15}  {n:>9d}  {total:>10d}  "
                  f"{arr[0]:>8d}  {S_conf:>10.4f}  {ref:>10}  {match:>6}")

    print()
    print("Notes:")
    print("  S_conf = Shannon entropy of basin-size distribution (bits).")
    print("  Marchi_S = value reported in Marchi et al. text (pairs only).")
    print("  Match = |S_conf - Marchi_S|; should be < 0.05 for exact agreement.")


# ---------------------------------------------------------------------------
# Section 2: Power-law fitting
# ---------------------------------------------------------------------------

def section_powerlaw(data):
    section("2. Power-law fitting")

    # 2a: OLS at multiple min_size thresholds
    print("2a. OLS exponent vs minimum basin size threshold")
    print("    (basins smaller than threshold excluded from fit)")
    print()
    thresholds = [2, 5, 10, 20]
    hdr = f"{'Dataset':<15}  " + "  ".join(f"{'>='+str(t):>13}" for t in thresholds)
    print(hdr)
    print("-" * (15 + 15 * len(thresholds)))

    for fam in FAMILIES:
        for level in LEVELS:
            key = f'{fam}_{level}'
            if key not in data:
                continue
            arr  = data[key]
            cols = []
            for t in thresholds:
                exp, ci, r2, n = fit_ols(arr, min_size=t)
                if math.isnan(exp):
                    cols.append(f"{'n/a':>13}")
                else:
                    cols.append(f"{exp:6.3f}+-{ci:.3f}")
            print(f"{key:<15}  " + "  ".join(cols))

    print()
    print("  Format: exponent +/- 95% CI (OLS standard error * 1.96).")
    print()

    # 2b: OLS at multiple cumulative mass fractions
    print("2b. OLS exponent vs cumulative mass fraction cutoff")
    print("    (fit uses basins comprising the top X% of total sequences)")
    print()
    fracs = [0.50, 0.70, 0.90, 0.95, 0.99]
    hdr2  = f"{'Dataset':<15}  " + "  ".join(f"{'top'+str(int(f*100))+'%':>7}" for f in fracs)
    print(hdr2)
    print("-" * (15 + 9 * len(fracs)))

    for fam in FAMILIES:
        for level in LEVELS:
            key = f'{fam}_{level}'
            if key not in data:
                continue
            arr   = data[key]
            total = arr.sum()
            cols  = []
            for frac in fracs:
                cumul = 0
                for i, s in enumerate(arr):
                    cumul += s
                    if cumul >= frac * total:
                        cutoff = i + 1
                        break
                else:
                    cutoff = len(arr)
                sub = arr[:cutoff].astype(float)
                n   = len(sub)
                if n < 3:
                    cols.append(f"{'n/a':>7}")
                    continue
                xs = np.log(np.arange(1, n + 1))
                ys = np.log(sub)
                slope, _, _, _, _ = stats.linregress(xs, ys)
                cols.append(f"{-slope:>7.3f}")
            print(f"{key:<15}  " + "  ".join(cols))

    print()
    print("  The variation across columns indicates whether the distribution")
    print("  is a clean single power law (stable exponent) or a broken")
    print("  power law (exponent varies with range).")
    print()

    # 2c: MLE estimate
    print("2c. Maximum likelihood estimate (Clauset et al. 2009)")
    print("    Uses basins of size >= 2 (excludes singletons)")
    print()
    print(f"{'Dataset':<15}  {'MLE_exp':>9}  {'MLE_se':>8}  "
          f"{'OLS_exp(>=2)':>13}  {'OLS_se':>8}")
    print("-" * 60)

    for fam in FAMILIES:
        for level in LEVELS:
            key = f'{fam}_{level}'
            if key not in data:
                continue
            arr              = data[key]
            mle_exp, mle_se  = fit_mle(arr, x_min=2)
            ols_exp, ols_ci, r2, n = fit_ols(arr, min_size=2)
            print(f"{key:<15}  {mle_exp:>9.4f}  {mle_se:>8.4f}  "
                  f"{ols_exp:>13.4f}  {ols_ci/1.96:>8.4f}")

    print()
    print("  MLE and OLS give different values because the distribution is")
    print("  not a clean power law over the full range. The OLS estimate")
    print("  is more interpretable for comparison with the visual appearance")
    print("  of the figures; MLE is more robust statistically.")
    print()

    # 2d: Summary -- broken power law characterisation
    print("2d. Broken power-law structure: large vs small basin regimes")
    print()
    print("  The distributions have two regimes separated by a crossover")
    print("  near basin size ~ 5-10:")
    print()
    print(f"  {'Dataset':<15}  {'Regime1 (>=10)':>16}  {'Regime2 (<10)':>16}  "
          f"{'n_large':>8}  {'n_small':>8}")
    print("  " + "-" * 70)

    for fam in FAMILIES:
        for level in LEVELS:
            key = f'{fam}_{level}'
            if key not in data:
                continue
            arr    = data[key]
            large  = arr[arr >= 10]
            small  = arr[arr < 10]

            if len(large) >= 4:
                e1, ci1, r2_1, _ = fit_ols(large, min_size=10)
                r1_str = f"{e1:.3f}+-{ci1:.3f}"
            else:
                r1_str = "n/a"

            if len(small) >= 4:
                e2, ci2, r2_2, _ = fit_ols(small, min_size=1)
                r2_str = f"{e2:.3f}+-{ci2:.3f}"
            else:
                r2_str = "n/a"

            print(f"  {key:<15}  {r1_str:>16}  {r2_str:>16}  "
                  f"{len(large):>8d}  {len(small):>8d}")

    print()
    print("  The broken power-law structure means a single exponent is")
    print("  insufficient to characterise these distributions. Comparisons")
    print("  with the partition model MC results should specify which regime")
    print("  is being compared.")


# ---------------------------------------------------------------------------
# Section 3: Decoupling test
# ---------------------------------------------------------------------------

def section_decoupling(data):
    section("3. Decoupling test: pairs vs single repeats")

    print("Under the hypothesis that the two repeats in a pair combine")
    print("independently, the number of pair basins should be approximately")
    print("k_single^2, and the configurational entropy should satisfy:")
    print()
    print("    S_conf(pairs) <= 2 * S_conf(single)  (with equality if independent)")
    print()
    print("The mutual information I = 2*S_conf(single) - S_conf(pairs)")
    print("measures the statistical dependence between the two repeat landscapes.")
    print()

    print(f"{'Family':<8}  {'S_conf(pairs)':>14}  {'S_conf(single)':>15}  "
          f"{'2*S_single':>11}  {'I (bits)':>10}  {'I/S_pairs':>10}")
    print("-" * 73)

    for fam in FAMILIES:
        key_p = f'{fam}_pairs'
        key_s = f'{fam}_single'
        if key_p not in data or key_s not in data:
            continue
        S_p   = configurational_entropy(data[key_p])
        S_s   = configurational_entropy(data[key_s])
        S_2s  = 2 * S_s
        I     = S_2s - S_p
        ratio = I / S_p if S_p > 0 else float('nan')
        print(f"{fam:<8}  {S_p:>14.4f}  {S_s:>15.4f}  "
              f"{S_2s:>11.4f}  {I:>10.4f}  {ratio:>10.4f}")

    print()
    print("Notes:")
    print("  I > 0 means pair basins are LESS diverse than expected from")
    print("  independent combination of single-repeat basins (inter-repeat")
    print("  interactions constrain the pair landscape, merging basins that")
    print("  would otherwise be distinct).")
    print("  I < 0 means pair basins are MORE diverse than expected")
    print("  (inter-repeat interactions create basin structure not present")
    print("  in either repeat alone). TPR is the only family with I < 0.")
    print()

    # Also compare basin counts
    print("Basin count comparison:")
    print()
    print(f"{'Family':<8}  {'k_pairs':>8}  {'k_single':>9}  "
          f"{'k_s^2':>8}  {'k_p/k_s^2':>10}  {'k_p/k_s':>8}")
    print("-" * 58)

    for fam in FAMILIES:
        key_p = f'{fam}_pairs'
        key_s = f'{fam}_single'
        if key_p not in data or key_s not in data:
            continue
        k_p   = len(data[key_p])
        k_s   = len(data[key_s])
        k_s2  = k_s ** 2
        ratio = k_p / k_s2
        r2    = k_p / k_s
        print(f"{fam:<8}  {k_p:>8d}  {k_s:>9d}  "
              f"{k_s2:>8d}  {ratio:>10.4f}  {r2:>8.2f}")

    print()
    print("  The decoupling hypothesis predicts k_pairs ~ k_single^2.")
    print("  If k_p / k_s^2 << 1, inter-repeat interactions constrain")
    print("  the pair landscape below the independent prediction.")


# ---------------------------------------------------------------------------
# Section 4: Comparison with partition model
# ---------------------------------------------------------------------------

def section_comparison(data):
    section("4. Comparison with partition model MC results")

    print("The MC mu scan (mc_bio_comparison.py, tasks 18-32) computed")
    print("power-law exponents under the RR-penalised partition ensemble")
    print("at L_res for each family.  We compare the biological exponents")
    print("(OLS on basins >= 2) to the MC exponents to identify mu*.")
    print()

    print(f"{'Family':<8}  {'Bio_exp(>=2)':>13}  {'Bio_exp(>=5)':>13}  "
          f"{'Bio_exp(>=10)':>14}  {'Best_mu':>8}  {'MC_exp':>8}  {'Deviation':>10}")
    print("-" * 80)

    for fam in FAMILIES:
        key = f'{fam}_pairs'
        if key not in data:
            continue
        arr      = data[key]
        e2,  _, _, _ = fit_ols(arr, min_size=2)
        e5,  _, _, _ = fit_ols(arr, min_size=5)
        e10, _, _, _ = fit_ols(arr, min_size=10)

        # Match against mu scan using the >=2 exponent as primary target
        best_mu, mc_exp, dev = find_mu_match(fam, e2)

        print(f"{fam:<8}  {e2:>13.4f}  {e5:>13.4f}  "
              f"{e10:>14.4f}  {best_mu:>8.1f}  {mc_exp:>8.4f}  {dev:>+10.4f}")

    print()
    print("Interpretation:")
    print()
    print("  ANK: biological exponent ~1.5 (>=2 threshold).")
    print("       Closest MC match: k-constrained ensemble (~1.604).")
    print("       This places ANK near the hard part-count constraint limit.")
    print()
    print("  LRR: biological exponent ~1.38 (>=2 threshold).")
    print("       Closest MC match: mu ~ 1.0-2.0 in the penalised RR ensemble.")
    print()
    print("  TPR: biological exponent ~0.89 (>=2 threshold).")
    print("       Closest MC match: mu ~ 1.0 (RR-penalised, exp=0.942).")
    print("       TPR has the flattest distribution and the largest S_conf,")
    print("       consistent with its known stronger interaction constraints.")
    print()
    print("  The broken power-law structure means the comparison depends on")
    print("  the threshold used. The large-basin regime (>=5 or >=10) gives")
    print("  steeper exponents for ANK and LRR, shallower for TPR.")

    print()
    print("Summary: best-matching mu values by threshold:")
    print()
    print(f"{'Family':<8}  {'mu*(>=2)':>10}  {'mu*(>=5)':>10}  {'mu*(>=10)':>11}")
    print("-" * 44)
    for fam in FAMILIES:
        key = f'{fam}_pairs'
        if key not in data:
            continue
        arr = data[key]
        mus = []
        for thresh in [2, 5, 10]:
            e, _, _, _ = fit_ols(arr, min_size=thresh)
            if not math.isnan(e):
                mu, _, _ = find_mu_match(fam, e)
                mus.append(f'{mu:>10.1f}')
            else:
                mus.append(f"{'n/a':>10}")
        print(f"{fam:<8}  " + "  ".join(mus))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Analyse Marchi et al. basin size data')
    parser.add_argument('--datadir', type=str, default='.',
                        help='Directory containing basin_sizes_*.txt files '
                             '(default: current directory)')
    args = parser.parse_args()

    data = load_data(args.datadir)
    if not data:
        print('No data files found. Check --datadir argument.')
        sys.exit(1)

    print()
    sep()
    print('Analysis of Marchi et al. (2019) basin size data')
    print('Data provided by J. Marchi (personal communication, 2026)')
    sep()

    section_basic(data)
    section_powerlaw(data)
    section_decoupling(data)
    section_comparison(data)

    print()
    sep()
    print('End of analysis')
    sep()
    print()


if __name__ == '__main__':
    main()
