# OpenMP Assignment

This directory contains the code and experiments for the OpenMP assignment.

## Contents

- `linear-algebra/kernels/atax/`: ATAX benchmark kernel and its implementations.
- `presentation/`: slides summarizing design choices and experimental results.
- `scripts/`: scripts used to reproduce benchmark runs across datasets and implementations.
- `utilities/`: shared PolyBench support files and common Makefile infrastructure.

## Requirements

The current ATAX implementation is built with:

- GCC with OpenMP support (`-fopenmp`);
- GNU Make;
- a Linux environment or another environment providing a compatible GCC/OpenMP toolchain.

The Makefile currently uses `gcc`, `-O2`, `-g`, and `-fopenmp`. PolyBench support code is included from `utilities/`.

## Build and run

The ATAX kernel has its own README containing the available implementations, dataset options, and complete commands:

[`linear-algebra/kernels/atax/README.md`](linear-algebra/kernels/atax/README.md)

For example, from the ATAX directory (`linear-algebra/kernels/atax/`:):

```bash
make IMPL=atax_seq.c EXT_CFLAGS="-DMINI_DATASET -DPOLYBENCH_TIME" clean all run
```

## Reproducing benchmark runs

From this directory (`OpenMP_assignment/`), run:

```bash
chmod +x scripts/run_benchmarks.sh
./scripts/run_benchmarks.sh
```

The script builds and runs the ATAX implementations listed in the script using the `MINI`, `SMALL`, `STANDARD`, and `LARGE` datasets. By default, the number of OpenMP threads is determined by the OpenMP runtime. The script writes its log output to `results/`.

You can customize the benchmark execution through optional environment variables:

```bash
REPS=3 OMP_NUM_THREADS=8 ./scripts/run_benchmarks.sh
```

- `REPS=<n>`: number of executions per configuration without rebuilding (default: 1).
- `OMP_NUM_THREADS=<n>`: number of CPU threads used by the OpenMP host baselines (default: OpenMP runtime default).
- `VERBOSE=<0|1>`: set to 1 to include full nvcc/ptxas compilation output in the logs (default: 0, prints compiler output only on error).

**Important:** the script assumes that the implementation source files listed in it are present in `linear-algebra/kernels/atax/` and that the ATAX Makefile automatically includes the validation source and header. Update the implementation list if filenames change.
