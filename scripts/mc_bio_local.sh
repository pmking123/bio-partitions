#!/bin/bash
# ---------------------------------------------------------------------------
# Local single-processor version of mc_bio_slurm.sh / mc_bio_slurm_extra.sh
# Runs tasks sequentially on a single machine.
#
# Must be run from the scripts/ directory (mc_bio_comparison.py must be
# in the current working directory).
#
# Usage:
#   Run all main tasks (0-43):    bash mc_bio_local.sh
#   Run a single task:            TASK_ID=35 bash mc_bio_local.sh
#   Run gap-fill tasks (44-46):   START=44 END=46 bash mc_bio_local.sh
#
# Task overview:
#   0-11:  Uniform measure, four L identifications per family
#   12-14: RR uniform measure at L_res
#   15-17: k-constrained measure at L_res
#   18-32: RR-penalised, coarse mu scan {0.2, 0.5, 1.0, 2.0, 5.0}
#   33-43: RR-penalised, fine mu scan + ANK k<=3
#   44-45: Gap-fill runs (ANK mu=2.5, LRR mu=4.0), 8M steps each
#   46:    ANK mu=3.0 convergence run, 20M steps
#
# Note: task 46 uses 20000000 steps rather than 2000000.
# All other tasks use 2000000 steps.
# ---------------------------------------------------------------------------

set -euo pipefail

OUTDIR="results_bio"
JOBDIR="jobs"
SCRIPT="mc_bio_comparison.py"

mkdir -p "$OUTDIR"
mkdir -p "$JOBDIR"

run_task() {
    local task_id=$1

    # Task 46 requires 20M steps for convergence; all others use 2M
    # (tasks 44-45 use 8M on the cluster but 2M is acceptable locally
    # for verification; set N_STEPS=8000000 manually if needed)
    if [[ "$task_id" -eq 46 ]]; then
        local n_steps=20000000
    else
        local n_steps=2000000
    fi

    echo "========================================"
    echo "Host:      $(hostname)"
    echo "Task ID:   ${task_id}"
    echo "N steps:   ${n_steps}"
    echo "Started:   $(date)"
    echo ""

    # Print task description
    python3 "$SCRIPT" --list-tasks 2>/dev/null | grep "^[ ]*${task_id} " || true
    echo ""

    python3 "$SCRIPT" \
        --task    "${task_id}" \
        --outdir  "$OUTDIR" \
        --seed    42 \
        --n-steps "${n_steps}" \
        > "$JOBDIR/bio_local_${task_id}.out" 2> "$JOBDIR/bio_local_${task_id}.err"

    echo "Finished:  $(date)"
    echo ""
}

# Run a single task if TASK_ID is set, otherwise run the range START..END
# (default: all main tasks 0-43)
if [[ -n "${TASK_ID:-}" ]]; then
    run_task "$TASK_ID"
else
    start="${START:-0}"
    end="${END:-43}"
    for task_id in $(seq "$start" "$end"); do
        run_task "$task_id"
    done
fi
