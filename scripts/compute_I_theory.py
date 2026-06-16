"""
compute_I_theory.py
===================
Computes the partition-model prediction I_theory for the decoupling
table (tab:decoupling) in repeat_protein_partitions.tex.

I_theory(family, mu) = 2 * S_conf_part(L_res, mu)
                         - S_conf_part(2*L_res, mu)

where S_conf_part(L, mu) is the Shannon entropy (bits) of the
part-count (k) distribution under the Rogers--Ramanujan ensemble
weighted by exp(-mu*k), computed by exact dynamic programming.

Usage:
    python3 compute_I_theory.py

Output:
    Prints a summary table and the exact LaTeX row values for
    tab:decoupling.

Method:
    Uses the bijection RR(n, k) = p(n - k(k-1), k), where p(m, k)
    is the number of ordinary partitions of m into exactly k parts
    each >= 1.  This converts the RR count into an ordinary partition
    count, which is computed by the standard DP recurrence.

Author: computed for King (2026), repeat_protein_partitions paper.
"""

import math


# ---------------------------------------------------------------------------
# Partition counting
# ---------------------------------------------------------------------------

def _ordinary_pk_table(L_max, k_max):
    """
    dp[n][k] = number of ordinary partitions of n into exactly k parts,
    each part >= 1, via the recurrence:
        dp[n][k] = dp[n-1][k-1] + dp[n-k][k]
    (add a new smallest part of size 1, or increase all existing parts by 1).
    """
    dp = [[0] * (k_max + 1) for _ in range(L_max + 1)]
    dp[0][0] = 1
    for n in range(1, L_max + 1):
        for k in range(1, min(k_max, n) + 1):
            v1 = dp[n - 1][k - 1] if n >= 1 else 0
            v2 = dp[n - k][k]     if n >= k else 0
            dp[n][k] = v1 + v2
    return dp


def rr_pk_table(L_max, k_max):
    """
    rr[n][k] = number of Rogers--Ramanujan (gap-2) partitions of n
    into exactly k parts, via the bijection:

        RR(n, k) = p(n - k*(k-1), k)

    where p(m, k) is the number of ordinary partitions of m into k parts.
    The bijection follows because a RR partition lambda_1 > lambda_2 > ...
    with consecutive gaps >= 2 maps to an ordinary partition mu_i =
    lambda_i - 2*(i-1) >= 1 summing to n - k*(k-1).
    """
    p_dp = _ordinary_pk_table(L_max, k_max)
    rr = [[0] * (k_max + 1) for _ in range(L_max + 1)]
    rr[0][0] = 1
    for n in range(1, L_max + 1):
        for k in range(1, k_max + 1):
            shift = k * (k - 1)
            m = n - shift
            if 0 <= m <= L_max:
                rr[n][k] = p_dp[m][k]
    return rr


# ---------------------------------------------------------------------------
# Entropy under the penalised RR ensemble
# ---------------------------------------------------------------------------

def s_conf_rr_penalised(L, mu, k_max=80):
    """
    Shannon entropy (bits) of the k-distribution under the RR ensemble
    weighted by exp(-mu * k):

        P(k) proportional to RR(L, k) * exp(-mu * k)

        H = -sum_k P(k) * log2 P(k)

    Computation is in log-space throughout to avoid overflow at large L.

    Parameters
    ----------
    L     : int   -- partition length
    mu    : float -- penalty strength (>= 0)
    k_max : int   -- maximum k to consider (80 is safe for L <= 200)

    Returns
    -------
    float -- Shannon entropy in bits, or nan if no valid k found.
    """
    rr = rr_pk_table(L, k_max)

    log_weights = {}
    for k in range(1, k_max + 1):
        count = rr[L][k]
        if count > 0:
            log_weights[k] = math.log(count) - mu * k

    if not log_weights:
        return float('nan')

    # Stable log-sum-exp normalisation
    log_max = max(log_weights.values())
    log_Z   = log_max + math.log(
        sum(math.exp(lw - log_max) for lw in log_weights.values())
    )

    probs = {k: math.exp(lw - log_Z) for k, lw in log_weights.items()}

    return -sum(p * math.log2(p) for p in probs.values() if p > 0)


# ---------------------------------------------------------------------------
# Biological data and mu* values
# ---------------------------------------------------------------------------

FAMILIES = {
    'ANK': {
        'L'              : 33,
        'mu_best'        : 3.0,   # converged at 2e7 steps
        'S_conf_single'  : 3.4437,
        'S_conf_pairs'   : 5.0914,
        'k_s'            : 42,
        'k_p'            : 1274,
    },
    'LRR': {
        'L'              : 24,
        'mu_best'        : 1.0,
        'S_conf_single'  : 3.3382,
        'S_conf_pairs'   : 6.0295,
        'k_s'            : 80,
        'k_p'            : 1157,
    },
    'TPR': {
        'L'              : 34,
        'mu_best'        : 0.6,   # mean across 5 independent runs
        'S_conf_single'  : 3.8020,
        'S_conf_pairs'   : 10.4205,
        'k_s'            : 100,
        'k_p'            : 4368,
    },
}


# ---------------------------------------------------------------------------
# Main computation
# ---------------------------------------------------------------------------

def main():
    print()
    print("=" * 72)
    print("I_theory at family-specific mu* values")
    print("I_theory = 2 * S_conf_part(L, mu) - S_conf_part(2L, mu)")
    print("=" * 72)
    print()

    hdr = (f"{'Family':6}  {'L':>4}  {'mu*':>5}  "
           f"{'S_part(L)':>10}  {'S_part(2L)':>11}  "
           f"{'I_theory':>9}  {'I_bio':>8}  {'DeltaI':>8}")
    print(hdr)
    print("-" * len(hdr))

    results = {}
    for fam, d in FAMILIES.items():
        L   = d['L']
        mu  = d['mu_best']
        I_bio = 2 * d['S_conf_single'] - d['S_conf_pairs']

        S_L  = s_conf_rr_penalised(L,     mu)
        S_2L = s_conf_rr_penalised(2 * L, mu)
        I_theory = 2 * S_L - S_2L
        delta_I  = I_bio - I_theory

        results[fam] = {
            'S_L': S_L, 'S_2L': S_2L,
            'I_theory': I_theory, 'I_bio': I_bio, 'delta_I': delta_I,
        }

        sign_I     = '+' if I_bio    >= 0 else ''
        sign_delta = '+' if delta_I  >= 0 else ''
        print(f"{fam:6}  {L:>4}  {mu:>5.1f}  "
              f"{S_L:>10.4f}  {S_2L:>11.4f}  "
              f"{I_theory:>9.4f}  {sign_I}{I_bio:.4f}  "
              f"{sign_delta}{delta_I:.4f}")

    print()
    print("Ordering check (should be ANK > LRR > TPR):")
    order = sorted(results.items(), key=lambda x: -x[1]['delta_I'])
    for fam, r in order:
        print(f"  {fam}: DeltaI = {r['delta_I']:+.4f}")

    print()
    print("=" * 72)
    print("LaTeX rows for tab:decoupling")
    print("=" * 72)
    print()
    for fam, d in FAMILIES.items():
        r  = results[fam]
        ks = d['k_s']
        kp = d['k_p']
        ks2 = ks ** 2
        Ss = d['S_conf_single']
        Sp = d['S_conf_pairs']
        Ib = r['I_bio']
        It = r['I_theory']
        dI = r['delta_I']
        sign_b = '$+$' if Ib >= 0 else '$-$'
        sign_d = '$+$' if dI >= 0 else '$-$'
        print(f"{fam:<3} & {ks} & {kp} & {ks2} & "
              f"{Ss:.3f} & {Sp:.3f} & "
              f"{sign_b}{abs(Ib):.3f} & {It:.3f} & "
              f"{sign_d}{abs(dI):.3f} \\\\")

    print()
    print("=" * 72)
    print("Caption mu* string for tab:decoupling")
    print("=" * 72)
    mu_str = '; '.join(
        f"{fam}: $\\mu = {d['mu_best']}$"
        for fam, d in FAMILIES.items()
    )
    print(f"({mu_str})")


if __name__ == '__main__':
    main()
