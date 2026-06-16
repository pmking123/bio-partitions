# Repeat protein evolutionary landscapes follow Rogers–Ramanujan partition statistics

Code for the paper:

> King, P.M. (2026). Repeat protein evolutionary landscapes follow
> Rogers–Ramanujan partition statistics. *Journal of Computational Biology*.

---

## Overview

This repository contains the Monte Carlo simulation code, analytical scripts,
and figure generation scripts used to establish that the basin-size structure
of repeat protein evolutionary landscapes is described by the
Rogers–Ramanujan class of integer partitions.

The analysis covers three repeat protein families from Marchi et al. (2019)
— ankyrin repeats (ANK), leucine-rich repeats (LRR), and tetratricopeptide
repeats (TPR) — and demonstrates four results:

1. The marginal part-size distribution under the Rogers–Ramanujan (RR)
   ensemble is Bose–Einstein, fitting the biological basin-size marginal
   decisively better than the geometric distribution (KL ratio 17–3000-fold).
2. The biological power-law rank-frequency exponents (ANK 1.499, LRR 1.383,
   TPR 0.890) are bracketed by the RR ensemble from below (~0.7) and by the
   k-constrained ensemble from above (~1.6).
3. Dimensionless entropy ratios from Marchi et al. (2019) Table 1 match the
   exact partition-model predictions √(2/5) and 2/√5 to within 1–7%.
4. The mutual information between single-repeat and pair landscapes follows
   the ordering ANK > LRR > TPR, mirroring known inter-repeat interaction
   strengths.

---

## Repository structure

```
.
├── analysis/
│   └── repeat_protein_comparison.py   # Initial analytical exploration
├── docs/                              # Per-script technical summaries (PDF)
│   ├── mc_bio_comparison_summary.pdf
│   ├── mc_uniform_fast_summary.pdf
│   ├── partition_numpy_summary.pdf
│   ├── mc_fast_summary.pdf
│   ├── basin_decoupling_summaries.pdf
│   └── remaining_summaries.pdf
└── scripts/
    ├── figures/                       # Figure generation scripts
    │   ├── figure1_rank_frequency.py
    │   ├── figure2_entropy_decomposition.py
    │   └── figure3_decoupling.py
    ├── mc_uniform_fast.py             # Uniform-measure partition sampler
    ├── partition_numpy.py             # Numpy partition infrastructure
    ├── mc_bio_comparison.py           # Main simulation: all 47 tasks
    ├── mc_bio_slurm.sh                # SLURM array: tasks 0–43
    ├── mc_bio_slurm_extra.sh          # SLURM array: tasks 44–46
    ├── mc_bio_local.sh                # Sequential local runner
    ├── aggregate_bio.py               # Aggregate JSON results into tables
    ├── analyse_basin_sizes.py         # Power-law fitting on basin size data
    ├── decoupling_analysis.py         # Pair vs single-repeat decoupling
    ├── entropy_decomposition.py       # Entropy ratio vs partition hierarchy
    └── compute_I_theory.py            # DP computation of I_theory
```

---

## Data

The basin size data analysed in this study were provided by J. Marchi
(personal communication, 2026), corresponding to the distributions in
Figures 5, S3, and S4 of:

> Marchi, J. et al. (2019). Size and structure of the sequence space of
> repeat proteins. *PLoS Computational Biology* 15(8): e1007282.

**These data files are not distributed with this repository.** Researchers
wishing to reproduce the basin-size analyses should contact J. Marchi
directly. The scripts that require the data files are:

- `scripts/analyse_basin_sizes.py`
- `scripts/decoupling_analysis.py`
- `scripts/figures/figure1_rank_frequency.py`
- `scripts/figures/figure3_decoupling.py`

All other scripts (`mc_bio_comparison.py`, `entropy_decomposition.py`,
`compute_I_theory.py`, `mc_uniform_fast.py`, `partition_numpy.py`,
`repeat_protein_comparison.py`) run without the data files.

---

## Dependencies

Python 3.9 or later. Required packages:

```
numpy
scipy
matplotlib
```

Install with:

```bash
pip install numpy scipy matplotlib
```

No additional packages are required. The partition sampling and DP
computations use only the Python standard library and NumPy.

---

## Reproducing the results

### Step 1 — Run the Monte Carlo simulations

The main simulation script is `scripts/mc_bio_comparison.py`. It defines
47 tasks (indexed 0–46) covering the uniform measure, RR restricted measure,
k-constrained measure, and RR-penalised μ scan for three repeat protein
families.

**On a SLURM cluster** (run from `scripts/`):

```bash
# Main runs: tasks 0–43 (2 × 10^6 steps each, ~5 min per task at L_res)
sbatch mc_bio_slurm.sh

# Gap-fill and convergence runs: tasks 44–46
# (tasks 44–45: 8 × 10^6 steps; task 46: 2 × 10^7 steps)
sbatch mc_bio_slurm_extra.sh
```

Results are written to `$HOME/output/results_bio/` (tasks 0–43) and
`$HOME/output/results_bio_extra/` (tasks 44–46). Edit the `--outdir` and
`$HOME/python_scripts/` path in the SLURM scripts to match your cluster
layout.

**Locally** (run from `scripts/`):

```bash
# All main tasks sequentially (slow; ~hours total)
bash mc_bio_local.sh

# Single task
TASK_ID=20 bash mc_bio_local.sh

# Gap-fill tasks only
START=44 END=46 bash mc_bio_local.sh
```

**List all tasks:**

```bash
python3 scripts/mc_bio_comparison.py --list-tasks
```

### Step 2 — Aggregate results

```bash
python3 scripts/aggregate_bio.py --indir results_bio
python3 scripts/aggregate_bio.py --indir results_bio_extra
```

This prints the summary tables (Tables 2 and 3 of the paper) to stdout.
Use `--latex` for a LaTeX-formatted table.

### Step 3 — Analyse basin size data

These steps require the Marchi basin size data files (see Data section above),
placed in a single directory:

```bash
python3 scripts/analyse_basin_sizes.py --datadir /path/to/basin/data
python3 scripts/decoupling_analysis.py --datadir /path/to/basin/data
```

### Step 4 — Compute entropy ratios and I_theory

These steps use only the published Marchi et al. Table 1 values (hardcoded)
and require no data files:

```bash
python3 scripts/entropy_decomposition.py   # Table 4 and Figure 2 inputs
python3 scripts/compute_I_theory.py        # Table 5 I_theory column
```

### Step 5 — Generate figures

Figure scripts require the Marchi basin size data (Figures 1 and 3) or
only published values (Figure 2). Run from the `scripts/figures/` directory:

```bash
cd scripts/figures
python3 figure1_rank_frequency.py   --datadir /path/to/basin/data
python3 figure2_entropy_decomposition.py
python3 figure3_decoupling.py       --datadir /path/to/basin/data
```

Figures are written as PDF and TIFF to the current directory.

---

## Script documentation

Detailed technical summaries of each script — covering theory, implementation,
output, and what each script establishes — are in the `docs/` directory:

| Summary file | Scripts covered |
|---|---|
| `partition_numpy_summary.pdf` | `partition_numpy.py` |
| `mc_uniform_fast_summary.pdf` | `mc_uniform_fast.py` |
| `mc_fast_summary.pdf` | (weighted-measure sampler, King 2026) |
| `mc_bio_comparison_summary.pdf` | `mc_bio_comparison.py` |
| `basin_decoupling_summaries.pdf` | `analyse_basin_sizes.py`, `decoupling_analysis.py` |
| `remaining_summaries.pdf` | `aggregate_bio.py`, `entropy_decomposition.py`, `compute_I_theory.py`, `repeat_protein_comparison.py` |

---

## Citation

If you use this code, please cite:

```bibtex
@article{King2026rp,
  author  = {King, Paul M.},
  title   = {Repeat protein evolutionary landscapes follow
             {Rogers--Ramanujan} partition statistics},
  journal = {Journal of Computational Biology},
  year    = {2026},
}
```

The partition framework itself is described in the companion paper:

```bibtex
@article{King2026,
  author  = {King, Paul M.},
  title   = {Reptating polymers and integer partitions:
             a {Bose--Einstein} correspondence},
  year    = {2026},
  note    = {Preprint},
}
```

The biological data are from:

```bibtex
@article{Marchi2019,
  author  = {Marchi, Jacopo and Gueudré, Thomas and Procaccini, Andrea
             and Mora, Thierry and Walczak, Aleksandra M.},
  title   = {Size and structure of the sequence space of repeat proteins},
  journal = {PLOS Computational Biology},
  volume  = {15},
  number  = {8},
  pages   = {e1007282},
  year    = {2019},
}
```

---

## Acknowledgements

The author thanks J. Marchi for providing the basin size data, and
T. Mora and A. Walczak for facilitating this exchange. Computations were
performed on the Birkbeck HPC cluster (AMD EPYC 9454).

---

## License

MIT License. See `LICENSE` for details.
