#!/usr/bin/env bash
set -euo pipefail

# Run the ATAX OpenMP implementations across the selected PolyBench datasets.
#
# Optional environment variables:
#   REPS=<n>            number of executions per configuration (default: 1)
#   OMP_NUM_THREADS=<n> number of OpenMP threads (default: OpenMP runtime default)
#   VERBOSE=<0|1>       whether to print verbose build output (default: 0)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OPENMP_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
ATAX_DIR="${OPENMP_DIR}/linear-algebra/kernels/atax"
RESULTS_DIR="${OPENMP_DIR}/results"

IMPLEMENTATIONS=(
    "atax_seq.c"
    "atax_tmp.c"
    "atax_A.c"
    "atax_partial.c"
)

DATASETS=(
    "MINI_DATASET"
    "SMALL_DATASET"
    "STANDARD_DATASET"
    "LARGE_DATASET"
)

REPS="${REPS:-1}"
if ! [[ "${REPS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: REPS must be a positive integer (got '${REPS}')" >&2
    exit 1
fi

VERBOSE="${VERBOSE:-0}"
if ! [[ "${VERBOSE}" =~ ^[01]$ ]]; then
    echo "Error: VERBOSE must be 0 or 1 (got '${VERBOSE}')" >&2
    exit 1
fi

# Check that the ATAX directory and implementation files exist
if [[ ! -d "${ATAX_DIR}" ]]; then
    echo "Error: ATAX directory not found: ${ATAX_DIR}" >&2
    exit 1
fi

for implementation in "${IMPLEMENTATIONS[@]}"; do
    if [[ ! -f "${ATAX_DIR}/${implementation}" ]]; then
        echo "Error: implementation not found: ${ATAX_DIR}/${implementation}" >&2
        exit 1
    fi
done

mkdir -p "${RESULTS_DIR}"
LOG_FILE="${RESULTS_DIR}/benchmark_$(date +%Y%m%d_%H%M%S).log"

# Write the header of the log file with thread and machine state info
{
    echo "ATAX OpenMP benchmark runs"
    echo "Repetitions per configuration: ${REPS}"
    echo "Date: $(date)"
    echo "Host: $(hostname) | cores: $(nproc) | OMP_NUM_THREADS: ${OMP_NUM_THREADS:-not set (OpenMP default)}"
    echo "Log file: ${LOG_FILE}"
    echo
} | tee "${LOG_FILE}"

FAILED=0

# Run every implementation with each dataset
for dataset in "${DATASETS[@]}"; do
    for implementation in "${IMPLEMENTATIONS[@]}"; do
        make_args=(
            -C "${ATAX_DIR}"
            "IMPL=${implementation}"
            "EXT_CFLAGS=-D${dataset} -DPOLYBENCH_TIME"
        )

        echo "============================================================" | tee -a "${LOG_FILE}"
        echo "Dataset: ${dataset} | Implementation: ${implementation}" | tee -a "${LOG_FILE}"
        echo "============================================================" | tee -a "${LOG_FILE}"

        # Build once per (dataset, implementation) (default silent build, print output only on error)
        if build_out=$(make "${make_args[@]}" clean all 2>&1); then
            if [[ "${VERBOSE}" == "1" ]]; then
                echo "${build_out}" | tee -a "${LOG_FILE}"
            fi
        else
            echo "${build_out}" | tee -a "${LOG_FILE}"
            echo "!!! BUILD FAILED: ${dataset} (${implementation})" | tee -a "${LOG_FILE}"
            FAILED=$((FAILED + 1))
            echo | tee -a "${LOG_FILE}"
            continue
        fi

        # Run the executable REPS times (no rebuild needed in between)
        for ((rep = 1; rep <= REPS; rep++)); do
            echo "--- Run ${rep}/${REPS} ---" | tee -a "${LOG_FILE}"
            if ! make -s "${make_args[@]}" run 2>&1 | tee -a "${LOG_FILE}"; then
                echo "!!! RUN FAILED: ${dataset} (${implementation}), run ${rep}" | tee -a "${LOG_FILE}"
                FAILED=$((FAILED + 1))
            fi
            echo | tee -a "${LOG_FILE}"
        done
    done
done

echo "All benchmark runs completed." | tee -a "${LOG_FILE}"

if (( FAILED > 0 )); then
    echo "WARNING: ${FAILED} build/run step(s) failed, check ${LOG_FILE}." >&2
    exit 1
fi