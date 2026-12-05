#!/usr/bin/env bash
set -euo pipefail

# Run the ATAX comparison (sequential / OpenMP / OpenMP + transposition /
# CUDA / CUDA + transposition) across the selected PolyBench datasets.
#
# atax_comparison.cu already runs all five versions inside a single
# executable, so there is only one implementation to build. It is built and
# run three times for every dataset, once per host<->device memory mode:
#   - default      pageable host memory + cudaMalloc + cudaMemcpy
#   - pinned       -DUSE_PINNED: host buffers page-locked (cudaMallocHost)
#   - managed      -DUSE_MANAGED: unified memory (cudaMallocManaged), no copies
# Each memory mode is written to its own log file, so that the results can be
# compared side by side. The three modes are run back to back for each
# dataset (dataset -> mode), so the measurements of a dataset are taken close
# in time and are less affected by drifts of the machine state.
#
# How to read the logs against each other:
#   - default vs pinned:  the GPU "total" times change (DMA transfers without
#                         staging copies), and the HOST times may differ slightly
#                         because A and x live in page-locked memory from the start.
#   - default vs managed: the GPU "total" times change, and the HOST times may
#                         change too, because in managed mode A and x are
#                         allocated in managed memory from the beginning and the
#                         host versions read them from there.
#
# Optional environment variable:
#   REPS=<n>       number of executions of each configuration (default: 1) e.g.  REPS=5 ./run_benchmarks.sh
#   VERBOSE=<0|1>  whether to print verbose build output (default: 0)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
ATAX_DIR="${CUDA_DIR}/linear-algebra/kernels/atax"
RESULTS_DIR="${CUDA_DIR}/results"

IMPLEMENTATION="atax_comparison.cu"

DATASETS=(
    "MINI_DATASET"
    "SMALL_DATASET"
    "STANDARD_DATASET"
    "LARGE_DATASET"
)

# Memory modes: name used in the log file name, and extra compiler flags
MODE_NAMES=("default" "pinned"       "managed")
MODE_FLAGS=(""        "-DUSE_PINNED" "-DUSE_MANAGED")
MODE_DESCS=("pageable host memory" "page-locked (cudaMallocHost)" "unified memory (cudaMallocManaged)")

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

# Check that the ATAX directory and the implementation file exist
if [[ ! -d "${ATAX_DIR}" ]]; then
    echo "Error: ATAX directory not found: ${ATAX_DIR}" >&2
    exit 1
fi

if [[ ! -f "${ATAX_DIR}/${IMPLEMENTATION}" ]]; then
    echo "Error: implementation not found: ${ATAX_DIR}/${IMPLEMENTATION}" >&2
    exit 1
fi

mkdir -p "${RESULTS_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

# One log file per memory mode, sharing the same timestamp
LOG_FILES=()
for mode_name in "${MODE_NAMES[@]}"; do
    LOG_FILES+=("${RESULTS_DIR}/benchmark_${TIMESTAMP}_${mode_name}.log")
done

# Write the header of every log file, including some information on the
# machine state that can explain differences between runs
for m in "${!MODE_NAMES[@]}"; do
    log="${LOG_FILES[$m]}"
    {
        echo "ATAX comparison benchmark runs"
        echo "Implementation: ${IMPLEMENTATION}"
        echo "Memory mode: ${MODE_NAMES[$m]} - ${MODE_DESCS[$m]} (extra flags: ${MODE_FLAGS[$m]:-none})"
        echo "Repetitions per configuration: ${REPS}"
        echo "Date: $(date)"
        echo "Host: $(hostname) | cores: $(nproc) | OMP_NUM_THREADS: ${OMP_NUM_THREADS:-not set (OpenMP default)}"
        echo "Log file: ${log}"
        echo
    } | tee "${log}"
done

FAILED=0

# Run every dataset in every memory mode
for dataset in "${DATASETS[@]}"; do
    for m in "${!MODE_NAMES[@]}"; do
        log="${LOG_FILES[$m]}"
        flags="${MODE_FLAGS[$m]}"

        # The same arguments must be given to every make call: IMPL selects
        # the source file, EXT_CFLAGS is forwarded to both nvcc and gcc.
        make_args=(
            -C "${ATAX_DIR}"
            "IMPL=${IMPLEMENTATION}"
            "EXT_CFLAGS=-D${dataset} -DPOLYBENCH_TIME${flags:+ ${flags}}"
        )

        {
            echo "================================================================================="
            echo "Dataset: ${dataset} | Implementation: ${IMPLEMENTATION} | Memory: ${MODE_NAMES[$m]}"
            echo "================================================================================="
        } | tee -a "${log}"

        # Build once per configuration (default silent build, print output only on error);
        # A failure is logged and the script goes on with the next configuration
        if build_out=$(make "${make_args[@]}" clean all 2>&1); then
            if [[ "${VERBOSE}" == "1" ]]; then
                echo "${build_out}" | tee -a "${log}"
            fi
        else
            echo "${build_out}" | tee -a "${log}"
            echo "!!! BUILD FAILED: ${dataset} (${MODE_NAMES[$m]})" | tee -a "${log}"
            FAILED=$((FAILED + 1))
            echo | tee -a "${log}"
            continue
        fi

        # Run the executable REPS times (no rebuild needed in between)
        for ((rep = 1; rep <= REPS; rep++)); do
            echo "--- Run ${rep}/${REPS} ---" | tee -a "${log}"
            if ! make -s "${make_args[@]}" run 2>&1 | tee -a "${log}"; then
                echo "!!! RUN FAILED: ${dataset} (${MODE_NAMES[$m]}), run ${rep}" | tee -a "${log}"
                FAILED=$((FAILED + 1))
            fi
            echo | tee -a "${log}"
        done
    done
done

for log in "${LOG_FILES[@]}"; do
    echo "All benchmark runs completed." | tee -a "${log}"
done

echo
echo "Logs written to:"
printf '  %s\n' "${LOG_FILES[@]}"

if (( FAILED > 0 )); then
    echo "WARNING: ${FAILED} build/run step(s) failed, check the logs." >&2
    exit 1
fi