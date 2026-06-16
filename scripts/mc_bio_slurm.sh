#!/bin/bash
#SBATCH --job-name=mc_bio
#SBATCH --array=0-43
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=jobs/bio_%A_%a.out
#SBATCH --error=jobs/bio_%A_%a.err
#SBATCH --partition=CPU

# ---------------------------------------------------------------------------
# SLURM job array for mc_bio_comparison.py
# Runs all 44 main tasks (indices 0-43).
#
# Tasks 0-11: Uniform measure, four L identifications per family
#   Index  Family  L_choice   L
#   -----  ------  ---------  ----
#       0   ANK    L_res        33
#       1   ANK    L_nats       61
#       2   ANK    L_bits       88
#       3   ANK    L_samp     1026
#       4   LRR    L_res        24
#       5   LRR    L_nats       43
#       6   LRR    L_bits       62
#       7   LRR    L_samp      942
#       8   TPR    L_res        34
#       9   TPR    L_nats       55
#      10   TPR    L_bits       79
#      11   TPR    L_samp      501
#
# Tasks 12-14: Rogers-Ramanujan (gap-2) restricted uniform measure at L_res
#   Index  Family  L
#   -----  ------  ---
#      12   ANK     33
#      13   LRR     24
#      14   TPR     34
#
# Tasks 15-17: k-constrained uniform measure at L_res
#   Index  Family  L    k_eff
#   -----  ------  ---  -----
#      15   ANK     33    2
#      16   LRR     24    3
#      17   TPR     34    5
#
# Tasks 18-32: RR-penalised, coarse mu scan {0.2, 0.5, 1.0, 2.0, 5.0}
#   Index  Family  mu
#   -----  ------  ---
#      18   ANK    0.2
#      19   ANK    0.5
#      20   ANK    1.0
#      21   ANK    2.0
#      22   ANK    5.0
#      23   LRR    0.2
#      24   LRR    0.5
#      25   LRR    1.0
#      26   LRR    2.0
#      27   LRR    5.0
#      28   TPR    0.2
#      29   TPR    0.5
#      30   TPR    1.0
#      31   TPR    2.0
#      32   TPR    5.0
#
# Tasks 33-43: Fine mu scan and k-constrained variant
#   (biological power-law targets from J. Marchi, personal communication)
#
#   Biological power-law exponents (OLS, basin size >= 2):
#     ANK: 1.499 +/- 0.013
#     LRR: 1.383 +/- 0.010
#     TPR: 0.890 +/- 0.007
#
#   Index  Family  Measure            mu / note
#   -----  ------  -----------------  ----------
#      33   ANK    rr_penalised       1.5
#      34   ANK    rr_penalised       2.0
#      35   ANK    rr_penalised       3.0
#      36   LRR    rr_penalised       1.2
#      37   LRR    rr_penalised       1.5
#      38   LRR    rr_penalised       1.8
#      39   TPR    rr_penalised       0.6
#      40   TPR    rr_penalised       0.7
#      41   TPR    rr_penalised       0.8
#      42   TPR    rr_penalised       0.9
#      43   ANK    k_constrained_3    k<=3
#
# Estimated wall time per task:
#   L_res tasks (L=24-34):    ~5 min
#   L_nats tasks (L=43-61):   ~10 min
#   L_bits tasks (L=62-88):   ~15 min
#   L_samp tasks (L=501-1026): ~2h (increase --time if needed)
#   RR tasks (L_res):          ~5 min (57-62% of proposals satisfy gap-2)
#   k_constrained (L_res):     ~5 min
#   Fine mu scan (L_res):      ~5 min
#
# After all tasks complete, aggregate results:
#   python3 aggregate_bio.py --indir $HOME/output/results_bio
#
# Gap-fill and convergence runs (tasks 44-46) are in mc_bio_slurm_extra.sh.
# ---------------------------------------------------------------------------

set -euo pipefail

mkdir -p $HOME/output/results_bio
mkdir -p $HOME/output/jobs

echo "Host:      $(hostname)"
echo "Task ID:   ${SLURM_ARRAY_TASK_ID}"
echo "Job ID:    ${SLURM_JOB_ID}"
echo "Started:   $(date)"
echo ""

# Print task description
python3 $HOME/python_scripts/mc_bio_comparison.py \
    --list-tasks 2>/dev/null | grep "^[ ]*${SLURM_ARRAY_TASK_ID} " || true

echo ""

python3 $HOME/python_scripts/mc_bio_comparison.py \
    --task    "${SLURM_ARRAY_TASK_ID}" \
    --outdir  $HOME/output/results_bio \
    --seed    42 \
    --n-steps 2000000

echo ""
echo "Finished:  $(date)"
