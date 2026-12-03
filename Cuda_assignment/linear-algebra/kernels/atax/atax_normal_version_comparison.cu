/*
 * ATAX: y = A^T * (A * x)
 *
 * This file runs THREE implementations of the same kernel, one after the
 * other, on the same input data, and compares their execution times:
 *
 *  1) HOST   (CPU) sequential  - the original PolyBench kernel (atax_seq)
 *  2) HOST   (CPU) OpenMP      - rows of A for tmp, columns of A for y (atax_A)
 *  3) DEVICE (GPU) CUDA        - two kernels, described below
 *
 * Every result is validated against the reference file with check_reference()
 * (the same validation used by the other atax_*.cu versions).
 *
 * CUDA version
 * ------------
 * The computation is split in two kernels executed in sequence on the GPU;
 * the intermediate vector tmp stays in device memory.
 *
 *  1) atax_kernel1: tmp = A * x
 *     Each block (TILE x ROWS = 32 x 8 threads) computes TILE = 32 rows of
 *     tmp. The matrix is traversed in TILE x TILE tiles loaded into shared
 *     memory with coalesced reads (consecutive threads read consecutive
 *     columns of the same row). In the product, each row of the tile is
 *     handled by a column of threads (tx), and the ROWS thread rows (ty)
 *     split the columns of the tile among themselves. The shared memory
 *     padding (TILE + 1) avoids bank conflicts in the "transposed" access
 *     As[tx][c]. At the end, the ROWS partial sums of each row are reduced
 *     in shared memory.
 *
 *  2) atax_kernel2: y = A^T * tmp
 *     One thread per element y[j] (i.e. per column of A). Consecutive
 *     threads read A[i][j] with consecutive j: the accesses are coalesced
 *     without having to transpose A. The vector tmp is loaded in chunks of
 *     BS2 elements into shared memory and re-read in broadcast by all the
 *     threads of the block.
 *
 * Timing
 * ------
 * All the times are measured with the PolyBench timers (so the build must
 * define -DPOLYBENCH_TIME), which keeps them comparable with the other
 * atax_*.cu versions. For the GPU two numbers are reported:
 *   - total   : host->device copies + kernels + device->host copy
 *   - kernels : the two kernels only, measured with CUDA events
 *
 * Optional build flag:
 *   -DUSE_PINNED : register the host buffers as pinned memory to speed up
 *                  the host<->device transfers.
 */

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <omp.h>

/* Include polybench common header. */
#include <polybench.h>

/* Include benchmark-specific header. */
#include "atax.h"

/* Include utils-function header (check_reference). */
#include "atax_validation.h"

#ifndef POLYBENCH_TIME
#error "This file reports its timings through the PolyBench timers: compile with -DPOLYBENCH_TIME"
#endif

/* CUDA error checking: prints file/line and exits on error */
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true)
{
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) exit(code);
  }
}

#define TILE 32   /* side of the A tile (kernel1) = rows of tmp per block = warp width */
#define ROWS 8    /* thread rows per block in kernel1 (32x8 block = 256 threads) */
#define BS2  256  /* threads per block in kernel2 and size of the tmp chunk in shared memory */

/* Array initialization (identical to the original PolyBench version) */
static void init_array(int nx, int ny,
                       DATA_TYPE POLYBENCH_2D(A, NX, NY, nx, ny),
                       DATA_TYPE POLYBENCH_1D(x, NY, ny))
{
  int i, j;
  for (i = 0; i < ny; i++)
    x[i] = i * M_PI;
  for (i = 0; i < nx; i++)
    for (j = 0; j < ny; j++)
      A[i][j] = ((DATA_TYPE)i * (j + 1)) / nx;
}

/* DCE code: scans the whole live-out data so that the compiler cannot
   remove the computation. */
static void print_array(int ny, DATA_TYPE POLYBENCH_1D(y, NY, ny))
{
  int i;
  for (i = 0; i < ny; i++) {
    fprintf(stderr, DATA_PRINTF_MODIFIER, y[i]);
    if (i % 20 == 0) fprintf(stderr, "\n");
  }
  fprintf(stderr, "\n");
}

/* ------------------------------------------------------------------------ */
/* HOST version 1: sequential ATAX kernel (same code as atax_seq)           */
/* ------------------------------------------------------------------------ */
static void kernel_atax_seq(int nx, int ny,
                            DATA_TYPE POLYBENCH_2D(A, NX, NY, nx, ny),
                            DATA_TYPE POLYBENCH_1D(x, NY, ny),
                            DATA_TYPE POLYBENCH_1D(y, NY, ny),
                            DATA_TYPE POLYBENCH_1D(tmp, NX, nx))
{
  int i, j;

  /* Initialize the output vector y to zero */
  for (i = 0; i < _PB_NY; i++)
    y[i] = 0;

  for (i = 0; i < _PB_NX; i++)
  {
    tmp[i] = 0;

    /* Compute tmp = A * x */
    for (j = 0; j < _PB_NY; j++)
      tmp[i] = tmp[i] + A[i][j] * x[j];

    /* Accumulate the contribution of row i into y = A^T * tmp */
    for (j = 0; j < _PB_NY; j++)
      y[j] = y[j] + A[i][j] * tmp[i];
  }
}

/* ------------------------------------------------------------------------ */
/* HOST version 2: OpenMP ATAX kernel (same code as atax_A)                 */
/* ------------------------------------------------------------------------ */
static void kernel_atax_omp(int nx, int ny,
                            DATA_TYPE POLYBENCH_2D(A, NX, NY, nx, ny),
                            DATA_TYPE POLYBENCH_1D(x, NY, ny),
                            DATA_TYPE POLYBENCH_1D(y, NY, ny),
                            DATA_TYPE POLYBENCH_1D(tmp, NX, nx))
{
  int i, j;

  #pragma omp parallel private(i,j)
  {
    /* Compute tmp = A * x in parallel.
       Each iteration processes an independent row of A. */
    #pragma omp for
    for (i = 0; i < _PB_NX; i++)
    {
      tmp[i] = 0;

      for (j = 0; j < _PB_NY; j++)
        tmp[i] = tmp[i] + A[i][j] * x[j];
    }

    /* Compute y = A^T * tmp in parallel (the implicit barrier at the end of
       the previous "omp for" guarantees that tmp is complete).
       Each iteration computes a distinct element of y. */
    #pragma omp for
    for (j = 0; j < _PB_NY; j++)
    {
      y[j] = 0;

      for (i = 0; i < _PB_NX; i++)
        y[j] += A[i][j] * tmp[i];
    }
  }
}

/* ------------------------------------------------------------------------ */
/* DEVICE version: CUDA kernels                                             */
/* ------------------------------------------------------------------------ */

/*
 * Kernel 1: tmp = A * x
 * Block of TILE x ROWS threads; block blockIdx.x computes the rows
 * [row0, row0 + TILE) of tmp.
 */
__global__ void atax_kernel1(int nx, int ny,
                             const DATA_TYPE *__restrict__ A,
                             const DATA_TYPE *__restrict__ x,
                             DATA_TYPE *__restrict__ tmp)
{
  __shared__ DATA_TYPE As[TILE][TILE + 1]; /* tile of A; +1 padding against bank conflicts */
  __shared__ DATA_TYPE xs[TILE];           /* slice of x matching the columns of the tile */
  __shared__ DATA_TYPE part[ROWS][TILE];   /* partial sums for the final reduction */

  int tx = threadIdx.x, ty = threadIdx.y;
  int row0 = blockIdx.x * TILE;            /* first row of A handled by this block */
  DATA_TYPE sum = 0;                       /* partial sum for row row0 + tx */

  /* Walk the columns of A in steps of TILE */
  for (int j0 = 0; j0 < ny; j0 += TILE) {
    int col = j0 + tx;

    /* Coalesced tile load: each thread row (ty) loads TILE/ROWS (4) rows;
       the borders outside the matrix are filled with 0 */
    for (int r = ty; r < TILE; r += ROWS) {
      int row = row0 + r;
      As[r][tx] = (row < nx && col < ny) ? A[(size_t)row * ny + col] : (DATA_TYPE)0;
    }
    /* The first thread row loads the segment of x */
    if (ty == 0)
      xs[tx] = (col < ny) ? x[col] : (DATA_TYPE)0;
    __syncthreads();  /* tile and xs complete before the computation */

    /* Thread (tx, ty) accumulates, for row tx, the columns ty, ty+ROWS, ...
       Access As[tx][c]: thanks to the padding the 32 threads of a warp hit
       different banks; xs[c] is read in broadcast */
    for (int c = ty; c < TILE; c += ROWS)
      sum += As[tx][c] * xs[c];
    __syncthreads();  /* nobody overwrites the tile until everyone is done */
  }

  /* Reduction: for each row tx, sum the ROWS partial contributions */
  part[ty][tx] = sum;
  __syncthreads();
  if (ty == 0) {
    DATA_TYPE s = 0;
    for (int k = 0; k < ROWS; k++)
      s += part[k][tx];
    int row = row0 + tx;
    if (row < nx)
      tmp[row] = s;  /* coalesced write of the result */
  }
}

/*
 * Kernel 2: y = A^T * tmp
 * One thread per column j of A: y[j] = sum_i A[i][j] * tmp[i].
 */
__global__ void atax_kernel2(int nx, int ny,
                             const DATA_TYPE *__restrict__ A,
                             const DATA_TYPE *__restrict__ tmp,
                             DATA_TYPE *__restrict__ y)
{
  __shared__ DATA_TYPE ts[BS2];  /* chunk of tmp shared by the whole block */

  int j = blockIdx.x * blockDim.x + threadIdx.x;  /* column handled by this thread */
  DATA_TYPE sum = 0;

  /* Walk the rows of A in chunks of BS2 */
  for (int i0 = 0; i0 < nx; i0 += BS2) {
    /* Cooperative (coalesced) load of the tmp chunk */
    int i = i0 + threadIdx.x;
    ts[threadIdx.x] = (i < nx) ? tmp[i] : (DATA_TYPE)0;
    __syncthreads();

    /* Accumulation: A[i0+k][j] is coalesced along j, ts[k] is a broadcast.
       The j < ny check comes after the load so that every thread takes part
       in __syncthreads() */
    int lim = min(BS2, nx - i0);
    if (j < ny)
      for (int k = 0; k < lim; k++)
        sum += A[(size_t)(i0 + k) * ny + j] * ts[k];
    __syncthreads();  /* ts can be overwritten only after it has been used */
  }

  if (j < ny)
    y[j] = sum;
}

int main(int argc, char **argv)
{
  int nx = NX;
  int ny = NY;

  /* Host data allocation.
     y_seq, y_omp and y_gpu hold the result of each version, so that every
     one of them can be validated separately; tmp is only used by the two
     host versions (the GPU keeps its own tmp in device memory). */
  POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, NX, NY, nx, ny);
  POLYBENCH_1D_ARRAY_DECL(x, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(tmp, DATA_TYPE, NX, nx);
  POLYBENCH_1D_ARRAY_DECL(y_seq, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(y_omp, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(y_gpu, DATA_TYPE, NY, ny);

  /* Initialize array(s). */
  init_array(nx, ny, POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(x));

  printf("ATAX: HOST sequential vs HOST OpenMP vs DEVICE CUDA\n");
  printf("OpenMP threads: %d\n\n", omp_get_max_threads());

  /* ---------------------------- HOST: sequential ------------------------ */
  polybench_start_instruments;
  kernel_atax_seq(nx, ny,
                  POLYBENCH_ARRAY(A),
                  POLYBENCH_ARRAY(x),
                  POLYBENCH_ARRAY(y_seq),
                  POLYBENCH_ARRAY(tmp));
  polybench_stop_instruments;
  printf("[HOST   (CPU) sequential] time (s): ");
  polybench_print_instruments;
  check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_seq));
  printf("\n");

  /* ----------------------------- HOST: OpenMP --------------------------- */
  polybench_start_instruments;
  kernel_atax_omp(nx, ny,
                  POLYBENCH_ARRAY(A),
                  POLYBENCH_ARRAY(x),
                  POLYBENCH_ARRAY(y_omp),
                  POLYBENCH_ARRAY(tmp));
  polybench_stop_instruments;
  printf("[HOST   (CPU) OpenMP    ] time (s): ");
  polybench_print_instruments;
  check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_omp));
  printf("\n");

  /* ----------------------------- DEVICE: CUDA --------------------------- */

  /* Flat pointers to the host arrays (A is contiguous, row-major) */
  DATA_TYPE *h_A = &POLYBENCH_ARRAY(A)[0][0];
  DATA_TYPE *h_x = &POLYBENCH_ARRAY(x)[0];
  DATA_TYPE *h_y = &POLYBENCH_ARRAY(y_gpu)[0];

  size_t bytesA = (size_t)nx * ny * sizeof(DATA_TYPE);

#ifdef USE_PINNED
  /* Register the host memory as pinned: faster DMA transfers */
  gpuErrchk(cudaHostRegister(h_A, bytesA, cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_x, ny * sizeof(DATA_TYPE), cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_y, ny * sizeof(DATA_TYPE), cudaHostRegisterDefault));
#endif

  /* Device allocation; d_tmp is the intermediate vector and never goes back
     to the host. Allocation is done before the timer starts, as in the
     original version. */
  DATA_TYPE *d_A, *d_x, *d_y, *d_tmp;
  gpuErrchk(cudaMalloc((void **)&d_A,   bytesA));
  gpuErrchk(cudaMalloc((void **)&d_x,   ny * sizeof(DATA_TYPE)));
  gpuErrchk(cudaMalloc((void **)&d_y,   ny * sizeof(DATA_TYPE)));
  gpuErrchk(cudaMalloc((void **)&d_tmp, nx * sizeof(DATA_TYPE)));

  /* Launch configuration:
     kernel1 -> one 32x8 block every TILE rows of A
     kernel2 -> one thread per column, blocks of BS2 threads */
  dim3 block1(TILE, ROWS);
  dim3 grid1((nx + TILE - 1) / TILE);
  dim3 block2(BS2);
  dim3 grid2((ny + BS2 - 1) / BS2);

  /* CUDA events to time the kernels alone */
  cudaEvent_t k_start, k_stop;
  gpuErrchk(cudaEventCreate(&k_start));
  gpuErrchk(cudaEventCreate(&k_stop));

  /* The PolyBench time includes transfers + kernels */
  polybench_start_instruments;

  /* Host -> device */
  gpuErrchk(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
  gpuErrchk(cudaMemcpy(d_x, h_x, ny * sizeof(DATA_TYPE), cudaMemcpyHostToDevice));

  /* The two kernels are on the same (default) stream: kernel2 starts only
     after kernel1 has completed tmp, without explicit synchronization */
  gpuErrchk(cudaEventRecord(k_start));
  atax_kernel1<<<grid1, block1>>>(nx, ny, d_A, d_x, d_tmp);
  gpuErrchk(cudaPeekAtLastError());
  atax_kernel2<<<grid2, block2>>>(nx, ny, d_A, d_tmp, d_y);
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaEventRecord(k_stop));

  /* Device -> host (cudaMemcpy is blocking: it also waits for the kernels) */
  gpuErrchk(cudaMemcpy(h_y, d_y, ny * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));

  polybench_stop_instruments;

  /* Kernel-only time (the events are already complete after the blocking copy) */
  float k_ms;
  gpuErrchk(cudaEventSynchronize(k_stop));
  gpuErrchk(cudaEventElapsedTime(&k_ms, k_start, k_stop));

  printf("[DEVICE (GPU) CUDA total  ] time (s): ");
  polybench_print_instruments;
  printf("[DEVICE (GPU) CUDA kernels] time (s): %0.6f\n", k_ms * 1.0e-3);
  check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_gpu));
  printf("\n");

  /* Prevent dead-code elimination. All live-out data must be printed
     by the function call in argument. */
  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y_seq)));
  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y_omp)));
  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y_gpu)));

  /* Release resources */
  gpuErrchk(cudaEventDestroy(k_start));
  gpuErrchk(cudaEventDestroy(k_stop));
  gpuErrchk(cudaFree(d_A));
  gpuErrchk(cudaFree(d_x));
  gpuErrchk(cudaFree(d_y));
  gpuErrchk(cudaFree(d_tmp));
#ifdef USE_PINNED
  gpuErrchk(cudaHostUnregister(h_A));
  gpuErrchk(cudaHostUnregister(h_x));
  gpuErrchk(cudaHostUnregister(h_y));
#endif
  POLYBENCH_FREE_ARRAY(A);
  POLYBENCH_FREE_ARRAY(x);
  POLYBENCH_FREE_ARRAY(tmp);
  POLYBENCH_FREE_ARRAY(y_seq);
  POLYBENCH_FREE_ARRAY(y_omp);
  POLYBENCH_FREE_ARRAY(y_gpu);

  return 0;
}
