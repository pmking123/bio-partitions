#!/bin/bash
#SBATCH --job-name=mc_bio_extra
#SBATCH --array=44-46
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=jobs/bio_%A_%a.out
#SBATCH --error=jobs/bio_%A_%a.err
#SBATCH --partition=CPU

# ---------------------------------------------------------------------------
# SLURM job array for mc_bio_comparison.py: gap-fill and convergence runs.
# Runs tasks 44-46 only. Tasks 0-43 are handled by mc_bio_slurm.sh.
#
# Tasks 44-46: Additional gap-filling and convergence runs
#
#   Motivation:
#     Task 44: ANK mu=2.5 fills the only untested gap in the mu scan.
#              mu=2.0 gives PL_exp~0.635, mu=3.0 gives ~1.405; no value
#              was tried between them. The non-monotone behaviour means a
#              peak near the biological target 1.499 cannot be ruled out
#              without data.
#
#     Task 45: LRR mu=4.0 fills the gap between mu=2.0 (~0.762) and mu=5.0
#              (nan) to check whether a local peak exists that could bring
#              PL_exp closer to the LRR biological target of 1.383, which
#              no scanned mu value has approached within 27 SE.
#
#     Task 46: ANK mu=3.0 long convergence run. The seed=42 sequence shows
#              a downward drift: 1.428 (2M) -> 1.408 (5M) -> 1.394 (8M).
#              20M steps settle the asymptotic value and confirm the gap to
#              the biological target (1.499) is stable.
#              This task uses 20000000 steps; tasks 44-45 use 8000000.
#
#   Index  Family  Measure         mu    n_steps
#   -----  ------  --------------  ----  --------
#      44   ANK    rr_penalised    2.5    8000000
#      45   LRR    rr_penalised    4.0    8000000
#      46   ANK    rr_penalised    3.0   20000000
#
# Estimated wall time:
#   Tasks 44-45 (8M steps, L_res=33/24): ~20 min each
#   Task  46    (20M steps, L_res=33):   ~50 min
# All three are well within the 12h limit.
#
# After all tasks complete, aggregate results:
#   python3 aggregate_bio.py --indir $HOME/output/results_bio_extra
# ---------------------------------------------------------------------------

set -euo pipefail

mkdir -p $HOME/output/results_bio_extra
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

# Task 46 requires 20M steps for convergence analysis; tasks 44-45 use 8M.
if [ "${SLURM_ARRAY_TASK_ID}" -eq 46 ]; then
    N_STEPS=20000000
else
    N_STEPS=8000000
fi

python3 $HOME/python_scripts/mc_bio_comparison.py \
    --task    "${SLURM_ARRAY_TASK_ID}" \
    --outdir  $HOME/output/results_bio_extra \
    --seed    42 \
    --n-steps "${N_STEPS}"

echo ""
echo "Finished:  $(date)"
