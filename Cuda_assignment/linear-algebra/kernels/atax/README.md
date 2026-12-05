# ATAX – CUDA & CPU Comparison Implementations

This directory contains the CUDA and comparative CPU/GPU implementations of the ATAX kernel from the PolyBench linear-algebra benchmarks.

ATAX computes:

```text
tmp = A * x
y   = A^T * tmp
```

where `A` is an `NX × NY` matrix and `x`, `tmp`, and `y` are vectors of the corresponding dimensions.

## Files

| File | Description |
|---|---|
| `atax.cu` | Original PolyBench CUDA reference implementation. |
| `atax_comparison.cu` | Main benchmark running five CPU and GPU implementations sequentially on the same input data and validating every result. |
| `atax_validation.c`, `atax_validation.h` | Save and compare output vectors against reference values. |
| `atax.h` | Shared kernel declarations and PolyBench definitions. |
| `References/` | Reference output files used by the validation code. |

## Implementations compared in `atax_comparison.cu`

1. **HOST (CPU) sequential**: original PolyBench sequential baseline (`atax_seq`).
2. **HOST (CPU) OpenMP**: parallelizes `tmp = A * x` across rows of `A` and `y = A^T * tmp` across columns of `A` (baseline `atax_A`).
3. **HOST (CPU) OpenMP + transposition**: performs a cache-blocked transposition `At = A^T` (`HOST_TILE_DIM = 32`) so both matrix-vector products access memory with unit stride.
4. **DEVICE (GPU) CUDA (no transposition)**:
    - `atax_kernel1` (`tmp = A * x`): loads 32 × 32 tiles of `A` into padded shared memory (`TILE_DIM × (TILE_DIM + 1)`) using 32 × 8 thread blocks with coalesced reads, then reduces partial row sums across the 8 thread rows.
    - `atax_kernel2` (`y = A^T * tmp`): assigns one thread per column `j` of `A` for coalesced global reads, staging chunks of `tmp` (`BLOCK_SIZE_1D = 256`) in shared memory.
5. **DEVICE (GPU) CUDA + transposition**:
    - `transpose_kernel`: computes `At = A^T` out-of-place via `32 × (32 + 1)` shared-memory tiles with coalesced reads on `A` and coalesced writes on `At`.
    - `gemv_t_kernel`: reuses a single column-oriented matrix-vector kernel for both `tmp = At^T * x` and `y = A^T * tmp`.

## Build configuration

The Makefile uses the shared CUDA build infrastructure in `utilities/`. It selects the source file through `IMPL` and links the validation helper locally.

The ATAX Makefile defines these variables **before** including `cuda.mk`:

```makefile
IMPL ?= atax_comparison.cu
EXTRA_SRC = atax_validation.c
EXTRA_HEADERS = atax_validation.h

-include ../../../utilities/options_cuda.mk
-include ../../../utilities/cuda.mk
```

This allows the validation files to be included automatically, without specifying `EXTRA_SRC` and `EXTRA_HEADERS` on every command line.

## Dataset options

The PolyBench dataset is selected through a compiler definition:

| Dataset | Dimensions |
|---|:---:|
| `MINI_DATASET` | 32 × 32 |
| `SMALL_DATASET` | 500 × 500 |
| `STANDARD_DATASET` | 4000 × 4000 |
| `LARGE_DATASET` | 8000 × 8000 |

The `EXTRALARGE_DATASET` is not included in the standard reproduction script because its memory requirements are very high.

## Memory modes (`EXT_CFLAGS`)

atax_comparison.cu supports three mutually exclusive host-device memory management strategies selected at compile time:

| Flag | Mode | Description |
|:---:|:---:|---|
| (none) | **Pageable (default)** | Standard host `malloc`, separate device `cudaMalloc` buffers, and explicit `cudaMemcpy` calls included in the GPU total time. |
| <code>&#8209;DUSE_PINNED</code> | **Pinned** | Host buffers (`A`, `x`, `y_gpu`, `y_gpu_t`) are allocated in page-locked memory via `cudaMallocHost` (compatible with Jetson) and transferred with explicit `cudaMemcpy`. |
| <code>&#8209;DUSE_MANAGED</code> | **Managed (Unified)** | Shared buffers (`A`, `x`, `y_gpu`, `y_gpu_t`) are allocated with `cudaMallocManaged`; no explicit `cudaMemcpy` is performed and `cudaDeviceSynchronize()` is called before stopping the timer. |  

## Build and run

Run the commands from this directory (`linear-algebra/kernels/atax/`).

Default pageable memory, MINI dataset:

```bash
make IMPL=atax_comparison.cu EXT_CFLAGS="-DMINI_DATASET -DPOLYBENCH_TIME" clean all run
```

Pinned host memory, STANDARD dataset:

```bash
make IMPL=atax_comparison.cu EXT_CFLAGS="-DSTANDARD_DATASET -DPOLYBENCH_TIME -DUSE_PINNED" clean all run
```

Managed (unified) memory, LARGE dataset:

```bash
make IMPL=atax_comparison.cu EXT_CFLAGS="-DLARGE_DATASET -DPOLYBENCH_TIME -DUSE_MANAGED" clean all run
```

You can also control the number of CPU threads used by the OpenMP versions via `OMP_NUM_THREADS`:

```bash
OMP_NUM_THREADS=4 make IMPL=atax_comparison.cu EXT_CFLAGS="-DLARGE_DATASET -DPOLYBENCH_TIME" clean all run
```

## Timing and output validation

- **Timing**: `-DPOLYBENCH_TIME` is mandatory. For GPU versions, both the total time (transfers + kernels, or kernels + synchronization in managed mode) and the kernel-only time (measured via `cudaEvent_t`) are reported.
- **Validation**: Every implementation writes to its own output vector and is validated independently via `check_reference()` using combined absolute and relative tolerances:

```Plaintext
absolute_error <= atol + rtol * abs(reference)
```

with `atol = 1e-10` and `rtol = 1e-8`.

## Reproducing performance runs

From `Cuda_assignment/`, run:

```bash
chmod +x scripts/run_benchmarks.sh
./scripts/run_benchmarks.sh
```

The script runs all datasets across the `default`, `pinned`, and `managed` memory modes and saves separate log files in `Cuda_assignment/results/`.

## Notes

- Because floating-point addition is not associative, `atax_kernel1` (which splits row dot products across `BLOCK_ROWS = 8` threads before reducing) exhibits small rounding differences relative to the sequential baseline while staying well within validation tolerances. Conversely, `gemv_t_kernel` accumulates sequentially along each column and matches the sequential reference to `0.0` error.
