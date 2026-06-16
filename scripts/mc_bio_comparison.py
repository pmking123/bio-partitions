"""
mc_bio_comparison.py
====================
Monte Carlo comparison of partition-theoretic predictions against the
repeat-protein basin-size data of Marchi et al. (2019).

Designed to slot into the existing SLURM infrastructure alongside
mc_fast.py and mc_uniform_fast.py.  Each SLURM task handles one
(family, L_choice) combination independently.

TASK MAP
--------
Tasks 0-11:  Run-length distribution + rank-frequency study
             under the UNIFORM measure, for each of the four candidate
             L identifications for each of the three families.

    Task  Family  L_choice   L     Description
    ----  ------  ---------  ---   -----------
       0   ANK    L_res       33   residue count per single repeat
       1   ANK    L_nats      61   S_single in nats (floor)
       2   ANK    L_bits      88   S_single in bits (floor)
       3   ANK    L_samp    1026   N_seq / 20
       4   LRR    L_res       24
       5   LRR    L_nats      43
       6   LRR    L_bits      62
       7   LRR    L_samp     942
       8   TPR    L_res       34
       9   TPR    L_nats      55
      10   TPR    L_bits      79
      11   TPR    L_samp     501

Tasks 12-14: Same but for Rogers-Ramanujan (gap-2) restricted partitions,
             at L_res for each family, to test whether the RR measure
             gives a better match than the unrestricted uniform measure.

    Task  Family  L     Description
    ----  ------  ---   -----------
      12   ANK     33   RR uniform measure
      13   LRR     24   RR uniform measure
      14   TPR     34   RR uniform measure

Tasks 15-17: k-constrained partitions at L_res (M3 model),
             using the effective k from Q2 of repeat_protein_comparison.py.
             k_eff = smallest k such that log2 P_k(L) >= S_conf.

    Task  Family  L    k_eff
    ----  ------  ---  -----
      15   ANK     33    2
      16   LRR     24    3
      17   TPR     34    5

OUTPUT (per task)
-----------------
JSON file: results_bio/bio_<task>_<family>_<L_choice>.json

  {
    'task':         int,
    'family':       str,
    'L_choice':     str,
    'L':            int,
    'measure':      str,   # 'uniform', 'rr', 'k_constrained'
    'k_eff':        int,   # only for k_constrained tasks
    'S_conf':       float, # biological target
    'k_mean':       float,
    'k_mode':       int,
    'k_std':        float,
    'r_bar':        float,
    'alpha':        float,
    'kl_be':        float, # KL(MC || BE)
    'kl_geom':      float, # KL(MC || geometric)
    'kl_ratio':     float, # kl_geom / kl_be
    'f_mc':         {str: float},   # part-size distribution f(j)
    'f_be':         {str: float},
    'f_geom':       {str: float},
    'rank_freq':    [int],  # sorted basin sizes (largest first)
    'log2_nparts':  float,  # log2 of total partitions sampled
    'power_law_exp': float, # fitted exponent of rank-frequency curve
    'n_steps':      int,
    'elapsed':      float,
  }

USAGE
-----
  # Standalone (all tasks sequentially):
      python3 mc_bio_comparison.py

  # Single SLURM task:
      python3 mc_bio_comparison.py --task 0 --outdir results_bio

  # SLURM array (see mc_bio_slurm.sh):
      sbatch mc_bio_slurm.sh

DEPENDENCIES
------------
  - partition_numpy.py     numpy array partition representation
  - mc_uniform_fast.py     metropolis_step_uniform_fast, autocorrelation_np,
                           tau_int_np, init_arrays
"""

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter

import numpy as np
from mc_uniform_fast import metropolis_step_uniform_fast

# ---------------------------------------------------------------------------
# Imports — numpy backend via mc_uniform_fast and partition_numpy
# ---------------------------------------------------------------------------
from partition_numpy import (
    autocorrelation_np,
    init_arrays,
    tau_int_np,
)


def _step_uniform(vals, mults, k, rng):
    """One MH step under the uniform measure."""
    return metropolis_step_uniform_fast(vals, mults, k, rng)


def _init(L, rng):
    v, m = init_arrays(L)
    return v, m, int(m.sum())


def _get_parts(vals, mults):
    return [(int(v), int(m)) for v, m in zip(vals.tolist(), mults.tolist())]


# ---------------------------------------------------------------------------
# DP: p_k(L) table (from reptation_crossover.py logic, self-contained)
# ---------------------------------------------------------------------------


def _build_p_table(L_max):
    p = [0] * (L_max + 1)
    p[0] = 1
    for n in range(1, L_max + 1):
        s, k = 0, 1
        while True:
            g1 = k * (3 * k - 1) // 2
            g2 = k * (3 * k + 1) // 2
            if g1 > n:
                break
            sgn = (-1) ** (k + 1)
            s += sgn * p[n - g1]
            if g2 <= n:
                s += sgn * p[n - g2]
            k += 1
        p[n] = s
    return p


def _build_pk_table(L_max, k_max, s=1):
    dp = [[0] * (k_max + 1) for _ in range(L_max + 1)]
    dp[0][0] = 1
    for n in range(1, L_max + 1):
        for k in range(1, min(k_max, n // s) + 1):
            v1 = dp[n - s][k - 1] if n >= s else 0
            v2 = dp[n - k][k] if n >= k else 0
            dp[n][k] = v1 + v2
    return dp


def find_k_eff(L, S_conf, dp, k_max):
    """Smallest k such that log2 sum_{j=1}^{k} dp[L][j] >= S_conf."""
    cumul = 0
    for k in range(1, k_max + 1):
        cumul += dp[L][k]
        if cumul > 0 and math.log2(cumul) >= S_conf:
            return k
    return k_max


# ---------------------------------------------------------------------------
# BE distribution helper
# ---------------------------------------------------------------------------


def _be_distribution(j_max, alpha):
    raw = {
        j: 1.0 / (math.exp(j * alpha) - 1.0)
        for j in range(1, j_max + 1)
        if math.exp(j * alpha) - 1.0 > 1e-300
    }
    norm = sum(
        1.0 / (math.exp(j * alpha) - 1.0)
        for j in range(1, 10 * j_max + 1)
        if math.exp(j * alpha) - 1.0 > 1e-300
    )
    return {j: v / norm for j, v in raw.items()}


def _kl(p_dict, q_dict):
    return sum(
        p * math.log(p / q_dict[j])
        for j, p in p_dict.items()
        if p > 0 and q_dict.get(j, 0) > 0
    )


# ---------------------------------------------------------------------------
# Power-law fitting (OLS on log-log rank-frequency)
# ---------------------------------------------------------------------------


def _fit_power_law(sizes_sorted_desc):
    """
    Fit log(size) = a - b * log(rank) to the rank-frequency distribution.
    Returns the exponent b (positive).  Only uses the top 90% of mass
    to avoid the noisy tail.
    """
    total = sum(sizes_sorted_desc)
    cumul = 0
    cutoff = 0
    for i, s in enumerate(sizes_sorted_desc):
        cumul += s
        if cumul >= 0.9 * total:
            cutoff = i + 1
            break
    if cutoff < 3:
        return float("nan")
    xs = [math.log(r + 1) for r in range(cutoff)]
    ys = [math.log(s) for s in sizes_sorted_desc[:cutoff] if s > 0]
    if len(xs) != len(ys):
        xs = xs[: len(ys)]
    n = len(xs)
    xm = sum(xs) / n
    ym = sum(ys) / n
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    den = sum((x - xm) ** 2 for x in xs)
    return -num / den if den > 1e-12 else float("nan")


# ---------------------------------------------------------------------------
# Core sampling routine: uniform measure over unrestricted partitions
# ---------------------------------------------------------------------------


def _run_uniform_task(L, n_steps, seed, thin=None):
    """
    Sample n_steps partitions of L under the uniform measure.
    Returns:
      - part_size_counter: Counter mapping partition_size -> count
        (here 'size' = number of parts k, the analogue of basin size)
      - f_mc: empirical part-size distribution f(j) (marginal over parts)
      - k statistics
    """
    if thin is None:
        thin = max(1, L // 20)
    burnin = max(50000, 300 * L)

    rng = random.Random(seed)
    vals, mults, state = _init(L, rng)

    for _ in range(burnin):
        vals, mults, state, _ = _step_uniform(vals, mults, state, rng)

    part_size_counter = Counter()  # k -> count (basin-size analogue)
    dist = Counter()  # j -> total occurrences of part size j
    k_list = []

    for i in range(n_steps * thin):
        vals, mults, state, _ = _step_uniform(vals, mults, state, rng)
        if i % thin != 0:
            continue
        k = int(mults.sum())
        pts = _get_parts(vals, mults)
        part_size_counter[k] += 1
        k_list.append(k)
        for v, m in pts:
            dist[v] += m

    return part_size_counter, dist, k_list


# ---------------------------------------------------------------------------
# Core sampling routine: RR (gap-2) restricted uniform measure
# ---------------------------------------------------------------------------


def _is_rr_np(vals, mults):
    """
    Rogers-Ramanujan gap-2 condition: no two DISTINCT part values
    may differ by less than 2.  Repeated parts (multiplicity > 1)
    are allowed and do not affect the gap condition.

    partition_numpy stores vals ASCENDING with distinct values only,
    so we simply check consecutive differences in vals >= 2.
    mults is not needed for the RR check itself.
    """
    if len(vals) <= 1:
        return True
    return bool(np.all(np.diff(vals) >= 2))


def _run_rr_task(L, n_steps, seed):
    """
    Sample uniformly from gap-2 (RR) partitions of L.
    Uses MH on the unrestricted space with projection: whenever a proposed
    move leads to a non-RR partition, reject.  This is a valid MH sampler
    over the RR subspace because the proposal is symmetric.

    Always uses init_arrays for initialisation to guarantee the array
    format matches metropolis_step_uniform_fast's expectations exactly.
    Starting state is [L] (single part), which is vacuously RR.

    Note: partition_numpy stores vals ASCENDING (smallest first).
    _is_rr_np checks np.diff(expanded) >= 2 accordingly.
    """
    thin = max(1, L // 20)
    burnin = max(50000, 300 * L)
    rng = random.Random(seed)

    # init_arrays gives ([L], [1], k=1) -- single part, vacuously RR.
    vals, mults, state = _init(L, rng)

    # Fast-fail if sort convention changes in a future partition_numpy version
    assert len(vals) == 1 or bool(np.all(np.diff(vals) > 0)), (
        f"init_arrays returned non-ascending vals: {vals}"
    )

    part_size_counter = Counter()
    dist = Counter()
    k_list = []
    rr_rejections = 0
    total_steps = n_steps * thin + burnin

    print(
        f"  [rr] L={L} burnin={burnin} n_steps={n_steps} "
        f"thin={thin} total={total_steps}",
        flush=True,
    )

    for i in range(total_steps):
        vals_new, mults_new, state_new, _ = _step_uniform(vals, mults, state, rng)

        if _is_rr_np(vals_new, mults_new):
            vals, mults, state = vals_new, mults_new, state_new
        else:
            rr_rejections += 1

        if i < burnin or (i - burnin) % thin != 0:
            continue

        k = int(mults.sum())
        pts = _get_parts(vals, mults)
        part_size_counter[k] += 1
        k_list.append(k)
        for v, m in pts:
            dist[v] += m

        if len(k_list) % 100000 == 0:
            print(
                f"  [rr] {len(k_list)}/{n_steps} samples  "
                f"rr_acc={1 - rr_rejections / (i + 1):.3f}",
                flush=True,
            )

    rr_accept_rate = 1.0 - rr_rejections / total_steps
    print(f"  [rr] done  rr_accept_rate={rr_accept_rate:.4f}", flush=True)
    return part_size_counter, dist, k_list, rr_accept_rate


# ---------------------------------------------------------------------------
# Core sampling routine: RR with soft k-penalty  P(lambda) ~ e^{-mu*k}
# ---------------------------------------------------------------------------

# mu values to scan; chosen to bracket the biological PL exponent ~1.0
# given RR (mu=0) gives ~0.7 and k-constrained gives ~1.6.
MU_VALS = [0.2, 0.5, 1.0, 2.0, 5.0]


def _run_rr_penalised_task(L, mu, n_steps, seed):
    """
    Sample from the RR-restricted partition space with soft k-penalty:
        P(lambda) proportional to  1[lambda in RR] * exp(-mu * k(lambda))

    Uses MH with the following acceptance rule for a proposed move
    from state (vals, mults, k) to (vals_new, mults_new, k_new):

        accept with probability  min(1, exp(-mu*(k_new - k)) * N_fwd/N_rev)

    where N_fwd/N_rev is the usual uniform-measure ratio, and the
    RR condition is enforced by hard rejection (accept=0) of non-RR states.

    At mu=0 this reduces to the uniform RR measure.
    As mu -> inf the chain concentrates on the minimum-k RR partition,
    approaching the k-constrained behaviour.

    The mu* that matches the biological power-law exponent ~1.0 is the
    key output: it characterises how strongly the evolutionary landscape
    constrains subfamily count beyond the RR structure alone.
    """
    thin = max(1, L // 20)
    burnin = max(50000, 300 * L)
    rng = random.Random(seed)

    vals, mults, state = _init(L, rng)

    assert len(vals) == 1 or bool(np.all(np.diff(vals) > 0)), (
        f"init_arrays returned non-ascending vals: {vals}"
    )

    part_size_counter = Counter()
    dist = Counter()
    k_list = []
    rr_rejections = 0
    total_steps = n_steps * thin + burnin

    print(
        f"  [rr_pen] L={L} mu={mu} burnin={burnin} n_steps={n_steps} thin={thin}",
        flush=True,
    )

    for i in range(total_steps):
        vals_new, mults_new, state_new, mh_acc = _step_uniform(vals, mults, state, rng)

        if not _is_rr_np(vals_new, mults_new):
            rr_rejections += 1
        else:
            # Apply k-penalty on top of the uniform MH acceptance.
            # _step_uniform already accepted/rejected the uniform ratio;
            # we need to re-weight by exp(-mu * delta_k).
            # Since _step_uniform may have already accepted, we need to
            # undo its decision and reapply with the penalty.
            # Simpler: run the full accept/reject here from scratch using
            # the N_fwd/N_rev from the accepted uniform step as proxy.
            #
            # Correct approach: always evaluate the penalised acceptance.
            # We accept the proposed state (vals_new, mults_new) with prob:
            #   min(1, exp(-mu*(k_new - k_cur)))
            # independently of the uniform MH decision, since the RR
            # projection already handles detailed balance for the RR subspace.
            #
            # This is valid because: within the RR subspace, the uniform
            # measure satisfies detailed balance by construction of the
            # projected chain. Adding the weight exp(-mu*k) then requires
            # only an additional Boltzmann factor.
            k_cur = int(mults.sum())
            k_new = int(mults_new.sum())
            delta_k = k_new - k_cur
            if delta_k <= 0:
                # Always accept energy-decreasing or neutral moves
                vals, mults, state = vals_new, mults_new, state_new
            else:
                log_alpha = -mu * delta_k
                if rng.random() < math.exp(log_alpha):
                    vals, mults, state = vals_new, mults_new, state_new

        if i < burnin or (i - burnin) % thin != 0:
            continue

        k = int(mults.sum())
        pts = _get_parts(vals, mults)
        part_size_counter[k] += 1
        k_list.append(k)
        for v, m in pts:
            dist[v] += m

        if len(k_list) % 100000 == 0:
            rr_acc = 1 - rr_rejections / (i + 1)
            print(
                f"  [rr_pen] {len(k_list)}/{n_steps} samples  rr_acc={rr_acc:.3f}",
                flush=True,
            )

    rr_accept_rate = 1.0 - rr_rejections / total_steps
    print(f"  [rr_pen] done  rr_accept_rate={rr_accept_rate:.4f}", flush=True)
    return part_size_counter, dist, k_list, rr_accept_rate


def _run_k_constrained_task(L, k_eff, n_steps, seed):
    """
    Sample uniformly from partitions of L with at most k_eff parts.
    Uses MH with rejection of states that exceed k_eff parts.
    """
    thin = max(1, L // 20)
    burnin = max(50000, 300 * L)
    rng = random.Random(seed)
    vals, mults, state = _init(L, rng)

    # Walk until we reach a valid state (k <= k_eff)
    for _ in range(burnin * 10):
        vals, mults, state, _ = _step_uniform(vals, mults, state, rng)
        if int(mults.sum()) <= k_eff:
            break

    part_size_counter = Counter()
    dist = Counter()
    k_list = []

    for i in range(n_steps * thin + burnin):
        vals_new, mults_new, state_new, _ = _step_uniform(vals, mults, state, rng)
        if int(mults_new.sum()) <= k_eff:
            vals, mults, state = vals_new, mults_new, state_new

        if i < burnin or (i - burnin) % thin != 0:
            continue

        k = int(mults.sum())
        pts = _get_parts(vals, mults)
        part_size_counter[k] += 1
        k_list.append(k)
        for v, m in pts:
            dist[v] += m

    return part_size_counter, dist, k_list


# ---------------------------------------------------------------------------
# Result assembly
# ---------------------------------------------------------------------------


def _assemble_result(
    family,
    L_choice,
    L,
    measure,
    S_conf,
    part_size_counter,
    dist,
    k_list,
    n_steps,
    elapsed,
    task,
    k_eff=None,
    rr_accept_rate=None,
):
    total_parts = sum(dist.values())
    k_mean = sum(k_list) / len(k_list) if k_list else 0.0
    k_mode = Counter(k_list).most_common(1)[0][0] if k_list else 0
    k_std = (
        math.sqrt(sum((k - k_mean) ** 2 for k in k_list) / len(k_list))
        if k_list
        else 0.0
    )
    r_bar = L / k_mean if k_mean > 0 else 0.0
    alpha = math.pi / math.sqrt(6.0 * L) if L > 0 else 0.0

    j_max = max(dist.keys()) if dist else 1
    j_range = range(1, j_max + 1)
    f_mc = {j: dist.get(j, 0) / total_parts for j in j_range}

    q_geom = max(0.0, 1.0 - 1.0 / r_bar) if r_bar > 1 else 0.0
    f_geom = {j: (1.0 / r_bar) * q_geom ** (j - 1) for j in j_range}
    f_be = _be_distribution(j_max, alpha)

    support = [j for j in j_range if f_mc.get(j, 0) > 0]
    kl_be = _kl({j: f_mc[j] for j in support}, f_be)
    kl_geom = _kl({j: f_mc[j] for j in support}, f_geom)
    kl_ratio = kl_geom / kl_be if kl_be > 1e-15 else float("inf")

    # Rank-frequency: basin-size analogue = number of partitions with k parts
    # Sorted largest first, as in Marchi et al. Fig 5A
    rank_freq = sorted(part_size_counter.values(), reverse=True)
    power_law_exp = _fit_power_law(rank_freq)

    log2_nparts = math.log2(sum(rank_freq)) if rank_freq else 0.0

    acf = autocorrelation_np(k_list)
    tau = tau_int_np(acf)

    result = {
        "task": task,
        "family": family,
        "L_choice": L_choice,
        "L": L,
        "measure": measure,
        "S_conf": S_conf,
        "k_mean": k_mean,
        "k_mode": k_mode,
        "k_std": k_std,
        "r_bar": r_bar,
        "alpha": alpha,
        "tau": tau,
        "kl_be": kl_be,
        "kl_geom": kl_geom,
        "kl_ratio": kl_ratio,
        "log2_nparts": log2_nparts,
        "power_law_exp": power_law_exp,
        "f_mc": {str(j): v for j, v in f_mc.items()},
        "f_be": {str(j): v for j, v in f_be.items()},
        "f_geom": {str(j): v for j, v in f_geom.items()},
        "rank_freq": rank_freq[:200],  # top 200 for plotting
        "n_steps": n_steps,
        "elapsed": elapsed,
    }
    if k_eff is not None:
        result["k_eff"] = k_eff
    if rr_accept_rate is not None:
        result["rr_accept_rate"] = rr_accept_rate
    return result


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------

FAMILIES = {
    "ANK": {"S_conf": 5.1, "S_single": 88.35, "L_res": 33, "N_seq": 20513},
    "LRR": {"S_conf": 6.0, "S_single": 61.55, "L_res": 24, "N_seq": 18839},
    "TPR": {"S_conf": 10.4, "S_single": 78.80, "L_res": 34, "N_seq": 10020},
}

import math as _math

_ln2 = _math.log(2)

TASK_LIST = []

# Tasks 0-11: uniform measure, four L choices per family
for _fam in ["ANK", "LRR", "TPR"]:
    _d = FAMILIES[_fam]
    for _label, _L in [
        ("L_res", _d["L_res"]),
        ("L_nats", int(_d["S_single"] * _ln2)),
        ("L_bits", int(_d["S_single"])),
        ("L_samp", int(_d["N_seq"] / 20)),
    ]:
        TASK_LIST.append(("uniform", _fam, _label, _L))

# Tasks 12-14: RR measure at L_res
for _fam in ["ANK", "LRR", "TPR"]:
    _d = FAMILIES[_fam]
    TASK_LIST.append(("rr", _fam, "L_res", _d["L_res"]))

# Tasks 15-17: k-constrained at L_res
# k_eff precomputed from repeat_protein_comparison.py Q2:
#   ANK: k_eff=2, LRR: k_eff=3, TPR: k_eff=5
K_EFF = {"ANK": 2, "LRR": 3, "TPR": 5}
for _fam in ["ANK", "LRR", "TPR"]:
    _d = FAMILIES[_fam]
    TASK_LIST.append(("k_constrained", _fam, "L_res", _d["L_res"]))

# Tasks 18-32: RR with soft k-penalty at L_res, scanning mu in MU_VALS
# Layout: tasks grouped by family, then by mu value
#
#   Task  Family  mu
#   ----  ------  ---
#     18   ANK    0.2
#     19   ANK    0.5
#     20   ANK    1.0
#     21   ANK    2.0
#     22   ANK    5.0
#     23   LRR    0.2
#     24   LRR    0.5
#     25   LRR    1.0
#     26   LRR    2.0
#     27   LRR    5.0
#     28   TPR    0.2
#     29   TPR    0.5
#     30   TPR    1.0
#     31   TPR    2.0
#     32   TPR    5.0
for _fam in ["ANK", "LRR", "TPR"]:
    _d = FAMILIES[_fam]
    for _mu in MU_VALS:
        TASK_LIST.append(("rr_penalised", _fam, "L_res", _d["L_res"], _mu))


# ---------------------------------------------------------------------------
# Run a single task
# ---------------------------------------------------------------------------


def run_task(task_id, n_steps=2_000_000, seed=42, verbose=True):
    entry = TASK_LIST[task_id]
    measure, family, L_choice, L = entry[:4]
    mu = entry[4] if len(entry) > 4 else None
    d = FAMILIES[family]
    S_conf = d["S_conf"]

    if verbose:
        mu_str = f" mu={mu}" if mu is not None else ""
        print(
            f"[task {task_id}] family={family} L_choice={L_choice} "
            f"L={L} measure={measure}{mu_str}",
            flush=True,
        )

    t0 = time.time()

    if measure == "uniform":
        part_counter, dist, k_list = _run_uniform_task(L, n_steps, seed)
        result = _assemble_result(
            family,
            L_choice,
            L,
            measure,
            S_conf,
            part_counter,
            dist,
            k_list,
            n_steps,
            time.time() - t0,
            task_id,
        )

    elif measure == "rr":
        part_counter, dist, k_list, rr_rate = _run_rr_task(L, n_steps, seed)
        result = _assemble_result(
            family,
            L_choice,
            L,
            measure,
            S_conf,
            part_counter,
            dist,
            k_list,
            n_steps,
            time.time() - t0,
            task_id,
            rr_accept_rate=rr_rate,
        )

    elif measure == "k_constrained":
        k_eff = K_EFF[family]
        part_counter, dist, k_list = _run_k_constrained_task(L, k_eff, n_steps, seed)
        result = _assemble_result(
            family,
            L_choice,
            L,
            measure,
            S_conf,
            part_counter,
            dist,
            k_list,
            n_steps,
            time.time() - t0,
            task_id,
            k_eff=k_eff,
        )

    elif measure == "k_constrained_3":
        # ANK-specific: k<=3, one step above the standard k_eff=2
        part_counter, dist, k_list = _run_k_constrained_task(L, K_EFF_3, n_steps, seed)
        result = _assemble_result(
            family,
            L_choice,
            L,
            measure,
            S_conf,
            part_counter,
            dist,
            k_list,
            n_steps,
            time.time() - t0,
            task_id,
            k_eff=K_EFF_3,
        )

    elif measure == "rr_penalised":
        part_counter, dist, k_list, rr_rate = _run_rr_penalised_task(
            L, mu, n_steps, seed
        )
        label = f"rr_pen_mu{mu}"
        result = _assemble_result(
            family,
            L_choice,
            L,
            label,
            S_conf,
            part_counter,
            dist,
            k_list,
            n_steps,
            time.time() - t0,
            task_id,
            rr_accept_rate=rr_rate,
        )
        result["mu"] = mu

    if verbose:
        print(
            f"  k_mean={result['k_mean']:.2f}  k_mode={result['k_mode']}  "
            f"KL(BE)={result['kl_be']:.4f}  KL(geom)={result['kl_geom']:.4f}  "
            f"PL_exp={result['power_law_exp']:.3f}  "
            f"elapsed={result['elapsed']:.1f}s",
            flush=True,
        )

    return result


# ---------------------------------------------------------------------------
# Aggregate summary (run after all SLURM tasks complete)
# ---------------------------------------------------------------------------


def print_summary(results):
    print()
    print("=" * 90)
    print("SUMMARY: partition model vs biological basin data")
    print("=" * 90)
    print()

    # Table: uniform measure across all (family, L_choice)
    print("Uniform measure results:")
    print(
        f"  {'Task':>4}  {'Family':6}  {'L_ch':8}  {'L':>5}  "
        f"{'k_mean':>7}  {'k_mode':>6}  {'KL_BE':>7}  {'KL_geo':>7}  "
        f"{'ratio':>6}  {'PL_exp':>7}  {'S_conf':>7}"
    )
    print("  " + "-" * 86)
    for r in results:
        if r["measure"] != "uniform":
            continue
        print(
            f"  {r['task']:>4}  {r['family']:6}  {r['L_choice']:8}  "
            f"{r['L']:>5}  {r['k_mean']:>7.2f}  {r['k_mode']:>6}  "
            f"{r['kl_be']:>7.4f}  {r['kl_geom']:>7.4f}  "
            f"{r['kl_ratio']:>6.2f}  {r['power_law_exp']:>7.3f}  "
            f"{r['S_conf']:>7.1f}"
        )

    print()
    print("RR and k-constrained results:")
    print(
        f"  {'Task':>4}  {'Family':6}  {'Measure':20}  {'L':>5}  "
        f"{'k_mean':>7}  {'k_mode':>6}  {'KL_BE':>7}  {'KL_geo':>7}  "
        f"{'PL_exp':>7}"
    )
    print("  " + "-" * 78)
    for r in sorted(results, key=lambda x: x["task"]):
        if r["measure"] == "uniform" or r["measure"].startswith("rr_pen"):
            continue
        extra = (
            f" k<={r.get('k_eff', '?')}"
            if r["measure"] == "k_constrained"
            else f" acc={r.get('rr_accept_rate', 0):.2f}"
        )
        label = r["measure"] + extra
        print(
            f"  {r['task']:>4}  {r['family']:6}  {label:20}  {r['L']:>5}  "
            f"{r['k_mean']:>7.2f}  {r['k_mode']:>6}  "
            f"{r['kl_be']:>7.4f}  {r['kl_geom']:>7.4f}  "
            f"{r['power_law_exp']:>7.3f}"
        )

    # RR-penalised mu scan
    rr_pen = [r for r in results if r["measure"].startswith("rr_pen")]
    if rr_pen:
        print()
        print("RR-penalised mu scan (target PL_exp ~ 1.0):")
        print(
            f"  {'Task':>4}  {'Family':6}  {'mu':>6}  {'L':>5}  "
            f"{'k_mean':>7}  {'k_mode':>6}  {'PL_exp':>7}  "
            f"{'|PL-1.0|':>9}  {'rr_acc':>7}"
        )
        print("  " + "-" * 68)
        for r in sorted(rr_pen, key=lambda x: (x["family"], x.get("mu", 0))):
            mu = r.get("mu", float("nan"))
            pl = r["power_law_exp"]
            err = abs(pl - 1.0) if not math.isnan(pl) else float("nan")
            marker = "  <-- best" if err < 0.15 else ""
            print(
                f"  {r['task']:>4}  {r['family']:6}  {mu:>6.1f}  {r['L']:>5}  "
                f"{r['k_mean']:>7.2f}  {r['k_mode']:>6}  {pl:>7.3f}  "
                f"{err:>9.3f}  "
                f"{r.get('rr_accept_rate', 0):>7.3f}{marker}"
            )
        print()
        print("  mu* (closest PL_exp to 1.0) per family:")
        for fam in ["ANK", "LRR", "TPR"]:
            fam_res = [
                r
                for r in rr_pen
                if r["family"] == fam
                and not math.isnan(r.get("power_law_exp", float("nan")))
            ]
            if not fam_res:
                continue
            best = min(fam_res, key=lambda r: abs(r["power_law_exp"] - 1.0))
            print(
                f"    {fam}: mu*={best.get('mu', '?'):.1f}  "
                f"PL_exp={best['power_law_exp']:.3f}  "
                f"k_mean={best['k_mean']:.2f}  "
                f"k_mode={best['k_mode']}"
            )

    print()
    print("Key comparisons (biological targets from Marchi et al.):")
    print()
    bio = {
        "ANK": {
            "S_conf": 5.1,
            "k_eff_bio": 34,
            "n_clusters": 3,
            "power_law": "visually ~1.0 from Fig 5A",
        },
        "LRR": {
            "S_conf": 6.0,
            "k_eff_bio": 64,
            "n_clusters": 4,
            "power_law": "visually ~1.0 from Fig S3A",
        },
        "TPR": {
            "S_conf": 10.4,
            "k_eff_bio": 1350,
            "n_clusters": 3,
            "power_law": "visually ~1.0 from Fig S4A",
        },
    }
    for fam, bd in bio.items():
        print(
            f"  {fam}: S_conf={bd['S_conf']}, eff basins={bd['k_eff_bio']}, "
            f"clusters={bd['n_clusters']}, PL={bd['power_law']}"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="mc_bio_comparison.py")
    parser.add_argument(
        "--task", type=int, default=None, help="SLURM array task index (0-43)"
    )
    parser.add_argument(
        "--outdir", type=str, default="results_bio", help="Directory for JSON output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-steps", type=int, default=2_000_000, help="MC steps per task (default 2M)"
    )
    parser.add_argument(
        "--list-tasks", action="store_true", help="Print task list and exit"
    )
    args = parser.parse_args()

    if args.list_tasks:
        print(
            f"{'Task':>4}  {'Measure':20}  {'Family':6}  {'L_choice':8}  {'L':>5}  {'mu':>6}"
        )
        print("-" * 56)
        for i, entry in enumerate(TASK_LIST):
            measure, family, L_choice, L = entry[:4]
            mu = f"{entry[4]:.1f}" if len(entry) > 4 else ""
            print(f"{i:>4}  {measure:20}  {family:6}  {L_choice:8}  {L:>5}  {mu:>6}")
        return

    print(f"mc_bio_comparison.py", flush=True)
    print(f"Total tasks: {len(TASK_LIST)}", flush=True)

    os.makedirs(args.outdir, exist_ok=True)

    if args.task is not None:
        # Single SLURM task
        if args.task >= len(TASK_LIST):
            print(f"Task {args.task} out of range (max {len(TASK_LIST) - 1})")
            sys.exit(1)
        r = run_task(args.task, n_steps=args.n_steps, seed=args.seed)
        entry = TASK_LIST[args.task]
        measure, family, L_choice = entry[0], entry[1], entry[2]
        mu_tag = f"_mu{entry[4]}" if len(entry) > 4 else ""
        fname = f"bio_{args.task:02d}_{family}_{L_choice}{mu_tag}.json"
        out = os.path.join(args.outdir, fname)
        with open(out, "w") as f:
            json.dump(r, f, indent=2)
        print(f"Written {out}", flush=True)
        return

    # Standalone: run all tasks sequentially
    print(f"Running all {len(TASK_LIST)} tasks sequentially...\n")
    results = []
    for i in range(len(TASK_LIST)):
        r = run_task(i, n_steps=args.n_steps, seed=args.seed)
        results.append(r)
        entry = TASK_LIST[i]
        measure, family, L_choice = entry[0], entry[1], entry[2]
        mu_tag = f"_mu{entry[4]}" if len(entry) > 4 else ""
        fname = f"bio_{i:02d}_{family}_{L_choice}{mu_tag}.json"
        out = os.path.join(args.outdir, fname)
        with open(out, "w") as f:
            json.dump(r, f, indent=2)

    print_summary(results)


# Tasks 33-43: finer mu scan at L_res, bracketing the biological power-law
# exponents fitted from the actual basin size data (J. Marchi, pers. comm.):
#
#   ANK pairs: exponent = 1.499 +/- 0.013  (OLS, size >= 2)
#   LRR pairs: exponent = 1.383 +/- 0.010
#   TPR pairs: exponent = 0.890 +/- 0.007
#
# The coarse scan (tasks 18-32) bracketed these but did not resolve mu*
# precisely. The finer scan targets the bracketing intervals:
#
#   ANK: coarse gives 1.063 at mu=1.0, 1.604 (k-constrained, k<=2).
#        Bio target 1.499 lies between; fine scan mu in {1.5, 2.0, 3.0}
#        plus k_constrained at k<=3 (one step above current k_eff=2).
#
#   LRR: coarse gives 1.112 at mu=1.0, 0.758 at mu=2.0.
#        Bio target 1.383; mu* ~ 1.2-1.3; fine scan mu in {1.2, 1.5, 1.8}.
#
#   TPR: coarse gives 0.942 at mu=1.0, 0.800 at mu=0.5.
#        Bio target 0.890; mu* ~ 0.7-0.9; fine scan mu in {0.6,0.7,0.8,0.9}.
#
#   Task  Family  measure            mu / note
#   ----  ------  -----------------  ----------
#     33   ANK    rr_penalised       1.5
#     34   ANK    rr_penalised       2.0
#     35   ANK    rr_penalised       3.0
#     36   LRR    rr_penalised       1.2
#     37   LRR    rr_penalised       1.5
#     38   LRR    rr_penalised       1.8
#     39   TPR    rr_penalised       0.6
#     40   TPR    rr_penalised       0.7
#     41   TPR    rr_penalised       0.8
#     42   TPR    rr_penalised       0.9
#     43   ANK    k_constrained_3    k<=3

# Biological power-law targets from analyse_basin_sizes.py (OLS, size >= 2)
BIO_PL_EXP = {
    "ANK": {"exp": 1.499, "se": 0.013},
    "LRR": {"exp": 1.383, "se": 0.010},
    "TPR": {"exp": 0.890, "se": 0.007},
}

MU_VALS_FINE = {
    "ANK": [1.5, 2.0, 3.0],
    "LRR": [1.2, 1.5, 1.8],
    "TPR": [0.6, 0.7, 0.8, 0.9],
}

for _fam in ["ANK", "LRR", "TPR"]:
    _d = FAMILIES[_fam]
    for _mu in MU_VALS_FINE[_fam]:
        TASK_LIST.append(("rr_penalised", _fam, "L_res", _d["L_res"], _mu))

# Extra task: ANK k-constrained at k<=3 to test whether a slightly looser
# k-constraint than k_eff=2 better matches the biological exponent of 1.499.
K_EFF_3 = 3
TASK_LIST.append(("k_constrained_3", "ANK", "L_res", FAMILIES["ANK"]["L_res"]))
# Tasks 44-46: gap-filling and convergence runs (mc_bio_slurm_extra.sh)
TASK_LIST.append(
    ("rr_penalised", "ANK", "L_res", FAMILIES["ANK"]["L_res"], 2.5)
)  # 44: gap-fill mu=2.5
TASK_LIST.append(
    ("rr_penalised", "LRR", "L_res", FAMILIES["LRR"]["L_res"], 4.0)
)  # 45: gap-fill mu=4.0
TASK_LIST.append(
    ("rr_penalised", "ANK", "L_res", FAMILIES["ANK"]["L_res"], 3.0)
)  # 46: convergence (20M steps via SLURM)

if __name__ == "__main__":
    main()
