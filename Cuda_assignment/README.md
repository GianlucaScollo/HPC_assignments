# CUDA Assignment

This directory contains the code and experiments for the CUDA assignment.

## Contents

- `linear-algebra/kernels/atax/`: ATAX benchmark kernel and its CPU/GPU comparison implementation.
- `presentation/`: slides summarizing design choices and experimental results.
- `scripts/`: scripts used to reproduce benchmark runs across datasets and memory modes.
- `utilities/`: shared PolyBench support files and common CUDA/C Makefile infrastructure.

## Requirements

The current ATAX CUDA implementation is built with:

- NVIDIA CUDA Toolkit (`nvcc`);
- GCC with OpenMP support (`-Xcompiler -fopenmp`);
- GNU Make;
- a Linux environment with an NVIDIA GPU (tested on NVIDIA Jetson Nano, compute capability `sm_53`).

The Makefile compiles `.cu` sources with `nvcc -O2 -g` and links `-lm -lcudart -lgomp`. PolyBench support code is included from `utilities/`.

## Build and run

The ATAX kernel has its own README containing the available implementations, memory modes, dataset options, and complete commands:

[`linear-algebra/kernels/atax/README.md`](linear-algebra/kernels/atax/README.md)

For example, from the ATAX directory (`linear-algebra/kernels/atax/`:):

```bash
make IMPL=atax_comparison.cu EXT_CFLAGS="-DMINI_DATASET -DPOLYBENCH_TIME" clean all run
```

## Reproducing benchmark runs

From this directory (`Cuda_assignment/`), run:

```bash
chmod +x scripts/run_benchmarks.sh
./scripts/run_benchmarks.sh
```

The script builds and runs `atax_comparison.cu` across the `MINI`, `SMALL`, `STANDARD`, and `LARGE` datasets in three host-device memory modes (`default`, `pinned`, and `managed`). For each dataset, the three modes are executed back to back and written to separate log files under `results/` sharing the same timestamp:
- `results/benchmark_<TIMESTAMP>_default.log`
- `results/benchmark_<TIMESTAMP>_pinned.log`
- `results/benchmark_<TIMESTAMP>_managed.log`

You can customize the benchmark execution through optional environment variables:

```bash
REPS=5 OMP_NUM_THREADS=4 ./scripts/run_benchmarks.sh
```

- `REPS=<n>`: number of executions per configuration without rebuilding (default: 1).
- `OMP_NUM_THREADS=<n>`: number of CPU threads used by the OpenMP host baselines (default: OpenMP runtime default).
- `VERBOSE=<0|1>`: set to 1 to include full nvcc/ptxas compilation output in the logs (default: 0, prints compiler output only on error).

**Important:** the script assumes that `atax_comparison.cu` is present in `linear-algebra/kernels/atax/` and that the ATAX Makefile automatically includes the validation source and header. Update the implementation list if filenames change.
