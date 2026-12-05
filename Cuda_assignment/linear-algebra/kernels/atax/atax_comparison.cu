/*
 * ATAX: y = A^T * (A * x)
 *
 * This file runs FIVE implementations of the same kernel, one after the
 * other, on the same input data, and compares their execution times:
 *
 *  1) HOST   (CPU) sequential              - original PolyBench kernel (atax_seq)
 *  2) HOST   (CPU) OpenMP                  - rows of A for tmp, columns of A for y (atax_A)
 *  3) HOST   (CPU) OpenMP + transposition  - blocked transposition A -> At, then
 *                                            both products walk memory by rows
 *  4) DEVICE (GPU) CUDA                    - two kernels, no transposition
 *  5) DEVICE (GPU) CUDA + transposition    - tiled transposition kernel + two
 *                                            gemv kernels (atax_t)
 *
 * Every result is validated against the reference file with check_reference().
 *
 * 
 * OpenMP version with transposition (3)
 * -------------------------------------
 * In atax_A the second product y[j] = sum_i A[i][j] * tmp[i] walks A by
 * columns: every access jumps ny elements ahead, so cache lines are used
 * badly and the hardware prefetcher cannot help. Here A is first transposed
 * into At (ny x nx) with a blocked (tiled) algorithm: the matrix is split in
 * HOST_TILE_DIM x HOST_TILE_DIM blocks, small enough that the source block and the destination
 * block both stay in L1/L2 cache, so neither the reads nor the writes thrash
 * the cache. The blocks are distributed among the threads (collapse(2)).
 * After that:
 *   - tmp[i] = sum_j A[i][j]  * x[j]    -> row i of A,  contiguous
 *   - y[j]   = sum_i At[j][i] * tmp[i]  -> row j of At, contiguous
 * Both inner loops are unit-stride dot products (allowing automatic
 * vectorization by the compiler). The transposition time is included in the
 * total and is also reported separately.
 *
 * 
 * CUDA version without transposition (4)
 * --------------------------------------
 *  1) atax_kernel1: tmp = A * x
 *     Each block (TILE_DIM x BLOCK_ROWS = 32 x 8 threads) computes TILE_DIM = 32 rows of
 *     tmp. The matrix is traversed in TILE_DIM x TILE_DIM tiles loaded into shared
 *     memory with coalesced reads (consecutive threads read consecutive
 *     columns of the same row). In the product, each row of the tile is
 *     handled by a column of threads (tx), and the BLOCK_ROWS thread rows (ty)
 *     split the columns of the tile among themselves. The shared memory
 *     padding (TILE_DIM + 1) avoids bank conflicts in the "transposed" access
 *     As[tx][c]. At the end, the BLOCK_ROWS partial sums of each row are reduced
 *     in shared memory.
 *
 *  2) atax_kernel2: y = A^T * tmp
 *     One thread per element y[j] (i.e. per column of A). Consecutive
 *     threads read A[i][j] with consecutive j: the accesses are coalesced
 *     without having to transpose A. The vector tmp is loaded in chunks of
 *     BLOCK_SIZE_1D elements into shared memory and re-read in broadcast by all the
 *     threads of the block.
 *
 * 
 * CUDA version with transposition (5)
 * -----------------------------------
 *  1) transpose_kernel: At = A^T, using TILE_DIM x (TILE_DIM+1) tiles in shared
 *     memory, so that both the read of A and the write of At are coalesced.
 *  2) gemv_t_kernel(At, x) -> tmp: out[c] = sum_r M[r][c] * v[r], one thread
 *     per column. With M = At, column c of At is row c of A, so this gives
 *     tmp = A * x with coalesced accesses.
 *  3) gemv_t_kernel(A, tmp) -> y: the same kernel on A gives y = A^T * tmp.
 *  So a single "column" gemv kernel is reused for both products, at the
 *  price of the transposition and of an extra nx*ny buffer on the device.
 *
 * 
 * Host <-> device memory modes
 * ----------------------------
 * The kernels are exactly the same in every mode: the build flag only changes
 * how the data are allocated and moved. At most one flag can be given.
 *
 *  (default)      Pageable memory. The host arrays come from malloc (through
 *                 PolyBench), the device buffers from cudaMalloc, and the data
 *                 are moved with explicit cudaMemcpy calls, which are part of
 *                 the timed region.
 *
 *  -DUSE_PINNED   Pinned memory. Like the default, but the host buffers that
 *                 are copied (A, x, y_gpu, y_gpu_t) are allocated in page-locked
 *                 memory with cudaMallocHost from the very beginning (via
 *                 pinned_swap), so the driver does not need a staging copy and
 *                 the HOST versions also read from pinned memory. Unlike
 *                 cudaHostRegister, cudaMallocHost is supported on Jetson.
 *
 *  -DUSE_MANAGED  Managed (unified) memory. A, x and the two GPU result
 *                 vectors (y_gpu, y_gpu_t) are allocated with
 *                 cudaMallocManaged: the same pointer is valid on host and
 *                 device and there are no cudaMemcpy calls. The device-only
 *                 buffers (d_tmp, d_At) stay plain cudaMalloc, since the host
 *                 never needs them. Things to keep in mind when reading the
 *                 results:
 *                  - A and x are managed from the very beginning, so the three
 *                    HOST versions also read them from managed memory: their
 *                    times can differ from the other modes (an effect of the
 *                    mode, not only noise);
 *                  - the Jetson Nano (Maxwell) has no page-fault based
 *                    migration: the host must not touch managed data while a
 *                    kernel is running, so every GPU version calls
 *                    cudaDeviceSynchronize() before stopping the timer;
 *                  - any one-time cost of making the managed data visible to
 *                    the GPU falls on the first GPU version that uses them
 *                    (version 4), so versions 4 and 5 are not perfectly
 *                    symmetric in this mode.
 *
 * 
 * Timing
 * ------
 * All the times are measured with the PolyBench timers (so the build must
 * define -DPOLYBENCH_TIME), which keeps them comparable with the other
 * atax_*.cu versions. For the GPU versions two numbers are reported:
 *   - total   : everything between the start and the end of the timer:
 *               host->device copies + kernels + device->host copy (default and
 *               pinned modes), or kernels + synchronization (managed mode)
 *   - kernels : the kernels only, measured with CUDA events
 * (for version 5 the kernel time is also split into transposition and
 * products).
 *
 * Build flags:
 *   -DPOLYBENCH_TIME  mandatory, enables the PolyBench timers
 *   -DUSE_PINNED      pinned host memory (see above)
 *   -DUSE_MANAGED     managed memory (see above)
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
#define gpuErrchk(ans) do { gpuAssert((ans), __FILE__, __LINE__); } while (0)
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true)
{
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) exit(code);
  }
}


#if defined(USE_PINNED) && defined(USE_MANAGED)
#error "USE_PINNED and USE_MANAGED are mutually exclusive: choose one memory mode"
#endif

#if (defined(USE_MANAGED) || defined(USE_PINNED)) && defined(POLYBENCH_PADDING_FACTOR) && (POLYBENCH_PADDING_FACTOR != 0)
#error "USE_MANAGED and USE_PINNED assume POLYBENCH_PADDING_FACTOR == 0 (flat, unpadded arrays)"
#endif

/* Name of the memory mode, printed at the beginning of the run */
#if defined(USE_MANAGED)
#define MEM_MODE "managed (cudaMallocManaged, no explicit copies)"
#elif defined(USE_PINNED)
#define MEM_MODE "pinned (cudaMallocHost + cudaMemcpy)"
#else
#define MEM_MODE "pageable (malloc + cudaMalloc + cudaMemcpy)"
#endif

#ifdef USE_MANAGED
/* Replace an array declared with the PolyBench macros (malloc) with a buffer
   in managed memory. A template is used so that it works whatever pointer
   type the PolyBench macros declare. It is called right after the
   declarations, before the array is used, so the malloc'ed buffer is never
   touched. */
template <typename T>
static void managed_swap(T *&ptr, size_t bytes)
{
  void *p = NULL;
  free(ptr);
  gpuErrchk(cudaMallocManaged(&p, bytes));
  ptr = (T *)p;
}

/* Release a buffer obtained with managed_swap (it must not go to free()) */
template <typename T>
static void managed_free(T *ptr)
{
  gpuErrchk(cudaFree(ptr));
}
#endif 

#ifdef USE_PINNED
/* Replace a PolyBench array (malloc) with a page-locked buffer (cudaMallocHost) */
template <typename T>
static void pinned_swap(T *&ptr, size_t bytes)
{
  void *p = NULL;
  free(ptr);
  gpuErrchk(cudaMallocHost(&p, bytes));
  ptr = (T *)p;
}

template <typename T>
static void pinned_free(T *ptr)
{
  gpuErrchk(cudaFreeHost(ptr));
}
#endif

#define TILE_DIM       32   /* side of the A tile (kernel1, transpose) = warp width */
#define BLOCK_ROWS     8    /* thread rows per block in kernel1 / transpose (32x8 = 256 threads) */
#define BLOCK_SIZE_1D  256  /* threads per block in the gemv kernels and size of the vector chunk in shared memory */

#define HOST_TILE_DIM  32   /* side of the blocks of the host (OpenMP) transposition */

#define MIN(a, b) ((a) < (b) ? (a) : (b))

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
/* HOST version 3: OpenMP ATAX kernel with blocked transposition            */
/* ------------------------------------------------------------------------ */
static void kernel_atax_omp_t(int nx, int ny,
                              DATA_TYPE POLYBENCH_2D(A, NX, NY, nx, ny),
                              DATA_TYPE POLYBENCH_2D(At, NY, NX, ny, nx),
                              DATA_TYPE POLYBENCH_1D(x, NY, ny),
                              DATA_TYPE POLYBENCH_1D(y, NY, ny),
                              DATA_TYPE POLYBENCH_1D(tmp, NX, nx),
                              double *t_transpose)
{
  int i, j, ii, jj;
  double t0 = omp_get_wtime();
  double t1 = t0;

  #pragma omp parallel private(i, j, ii, jj)
  {
    /* 
      Step 1: At = A^T, block by block.
      Each (ii, jj) block is an independent unit of work; collapse(2) distributes 
      all the blocks of the matrix among the threads. Inside a block, the 
      HOST_TILE_DIM rows of A being read and the HOST_TILE_DIM rows of At 
      being written all fit in cache at the same time. 
    */
    #pragma omp for collapse(2)
    for (ii = 0; ii < _PB_NX; ii += HOST_TILE_DIM)
      for (jj = 0; jj < _PB_NY; jj += HOST_TILE_DIM)
      {
        int imax = MIN(ii + HOST_TILE_DIM, _PB_NX);
        int jmax = MIN(jj + HOST_TILE_DIM, _PB_NY);
        for (i = ii; i < imax; i++)
          for (j = jj; j < jmax; j++)
            At[j][i] = A[i][j];
      }
    /* implicit barrier: At is complete */

    #pragma omp master
    t1 = omp_get_wtime();

    /* Step 2: tmp = A * x (row-wise access on A) */
    #pragma omp for
    for (i = 0; i < _PB_NX; i++)
    {
      tmp[i] = 0;
      for (j = 0; j < _PB_NY; j++)
        tmp[i] += A[i][j] * x[j];
    }
    /* implicit barrier: tmp is complete */

    /* Step 3: y = At * tmp (row-wise access on At, contiguous in memory) */
    #pragma omp for
    for (j = 0; j < _PB_NY; j++)
    {
      y[j] = 0;
      for (i = 0; i < _PB_NX; i++)
        y[j] += At[j][i] * tmp[i];
    }
  }

  *t_transpose = t1 - t0;
}

/* ------------------------------------------------------------------------ */
/* DEVICE version 4: CUDA kernels without transposition                     */
/* ------------------------------------------------------------------------ */

/*
 * Kernel 1: tmp = A * x
 * Block size: TILE_DIM x BLOCK_ROWS (32 x 8 = 256 threads).
 * Each block computes TILE_DIM consecutive elements of tmp starting at row0.
 *
 * Key design detail (role swap of tx):
 * - During global->shared loads, tx indexes COLUMNS so memory reads are coalesced.
 * - During dot-product accumulation, tx indexes ROWS of the tile so each
 *   column of threads computes one output row tmp[row0 + tx] without bank conflicts.
 */
__global__ void atax_kernel1(int nx, int ny,
                             const DATA_TYPE *__restrict__ A,
                             const DATA_TYPE *__restrict__ x,
                             DATA_TYPE *__restrict__ tmp)
{
  __shared__ DATA_TYPE As[TILE_DIM][TILE_DIM + 1];  /* tile of A; +1 padding avoids shared-memory bank conflicts */
  __shared__ DATA_TYPE xs[TILE_DIM];                /* chunk of x matching the current tile columns */
  __shared__ DATA_TYPE part[BLOCK_ROWS][TILE_DIM];  /* partial sums per row before final reduction */

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int row0 = blockIdx.x * TILE_DIM; /* first output row handled by this block */

  DATA_TYPE partial_sum = 0; /* accumulates row (row0 + tx) for columns ty, ty+8, ... */

  /* Walk across columns of A in tiles of width TILE_DIM */
  for (int col0 = 0; col0 < ny; col0 += TILE_DIM) {
    int global_col = col0 + tx;

    /* 1. Coalesced load of a TILE_DIM x TILE_DIM tile of A (each warp reads a row) */
    for (int tile_r = ty; tile_r < TILE_DIM; tile_r += BLOCK_ROWS) {
      int global_row = row0 + tile_r;
      As[tile_r][tx] = (global_row < nx && global_col < ny)
                           ? A[(size_t)global_row * ny + global_col]
                           : (DATA_TYPE)0;
    }

    /* Load the matching slice of vector x (only the first row of threads is needed) */
    if (ty == 0)
      xs[tx] = (global_col < ny) ? x[global_col] : (DATA_TYPE)0;

    __syncthreads(); /* tile and xs complete before the computation */

    /* 2. Partial dot product: thread (tx, ty) sums columns ty, ty+BLOCK_ROWS, ... of tile row tx */
    int tile_row = tx;
    for (int tile_c = ty; tile_c < TILE_DIM; tile_c += BLOCK_ROWS)
      partial_sum += As[tile_row][tile_c] * xs[tile_c];

    __syncthreads(); /* nobody overwrites the tile until everyone is done */
  }

  /* 3. Reduce the BLOCK_ROWS partial sums for each row tx and write tmp[row0 + tx] */
  part[ty][tx] = partial_sum;
  __syncthreads();

  if (ty == 0) {
    DATA_TYPE row_sum = 0;
    for (int k = 0; k < BLOCK_ROWS; k++)
      row_sum += part[k][tx];

    int out_row = row0 + tx;
    if (out_row < nx)
      tmp[out_row] = row_sum; /* coalesced write of the result */
  }
}

/*
 * Kernel 2: y = A^T * tmp
 * 1D grid of BLOCK_SIZE_1D threads: one thread per column j of A.
 * Consecutive threads read consecutive columns j -> coalesced global reads on A.
 */
__global__ void atax_kernel2(int nx, int ny,
                             const DATA_TYPE *__restrict__ A,
                             const DATA_TYPE *__restrict__ tmp,
                             DATA_TYPE *__restrict__ y)
{
  __shared__ DATA_TYPE ts[BLOCK_SIZE_1D]; /* chunk of tmp shared by the whole block */

  int j = blockIdx.x * blockDim.x + threadIdx.x; /* column handled by this thread */
  DATA_TYPE sum = 0;

  /* Walk the rows of A in chunks of BLOCK_SIZE_1D */
  for (int row0 = 0; row0 < nx; row0 += BLOCK_SIZE_1D) {
    /* All threads cooperate in a coalesced load of tmp[row0 ... row0 + BLOCK_SIZE_1D - 1] */
    int i = row0 + threadIdx.x;
    ts[threadIdx.x] = (i < nx) ? tmp[i] : (DATA_TYPE)0;
    __syncthreads();

    /* Accumulate A[row0 + k][j] * ts[k]; keep j < ny inside so all threads hit __syncthreads() */
    int valid_rows = min(BLOCK_SIZE_1D, nx - row0);
    if (j < ny) {
      for (int k = 0; k < valid_rows; k++)
        sum += A[(size_t)(row0 + k) * ny + j] * ts[k];
    }
    __syncthreads(); /* ts can be overwritten only after it has been used */
  }

  if (j < ny)
    y[j] = sum;
}

/* ------------------------------------------------------------------------ */
/* DEVICE version 5: CUDA kernels with transposition (atax_t)               */
/* ------------------------------------------------------------------------ */

/*
 * Out-of-place tiled transposition: At = A^T (A is nx x ny, At is ny x nx).
 * Block size: TILE_DIM x BLOCK_ROWS (32 x 8 threads), moving a TILE_DIM x TILE_DIM tile.
 * - Global read from A is coalesced along columns of A (threadIdx.x).
 * - Global write to At is coalesced along columns of At (threadIdx.x).
 * - Shared memory tile with +1 padding avoids bank conflicts during the transpose.
 */
__global__ void transpose_kernel(int nx, int ny,
                                 const DATA_TYPE *__restrict__ A,
                                 DATA_TYPE *__restrict__ At)
{
  __shared__ DATA_TYPE tile[TILE_DIM][TILE_DIM + 1];

  /* 1. Coalesced read from A (nx x ny) into shared memory tile */
  int in_col = blockIdx.x * TILE_DIM + threadIdx.x;
  int in_row = blockIdx.y * TILE_DIM + threadIdx.y;

  for (int k = 0; k < TILE_DIM; k += BLOCK_ROWS) {
    if (in_col < ny && (in_row + k) < nx)
      tile[threadIdx.y + k][threadIdx.x] = A[(size_t)(in_row + k) * ny + in_col];
  }

  __syncthreads();

  /* 2. Coalesced write from transposed tile into At (ny x nx) by swapping block indices */
  int out_col = blockIdx.y * TILE_DIM + threadIdx.x;
  int out_row = blockIdx.x * TILE_DIM + threadIdx.y;

  for (int k = 0; k < TILE_DIM; k += BLOCK_ROWS) {
    if (out_col < nx && (out_row + k) < ny)
      At[(size_t)(out_row + k) * nx + out_col] = tile[threadIdx.x][threadIdx.y + k];
  }
}

/*
 * Column-wise matrix-vector product: out[c] = sum_r M[r][c] * v[r] (M is rows x cols).
 * Identical in structure to atax_kernel2: consecutive threads process consecutive
 * columns c -> coalesced global memory reads on M.
 *   - Call 1: M = At (ny x nx), v = x   -> out = tmp = A * x
 *   - Call 2: M = A  (nx x ny), v = tmp -> out = y   = A^T * tmp
 */
__global__ void gemv_t_kernel(int rows, int cols,
                              const DATA_TYPE *__restrict__ M,
                              const DATA_TYPE *__restrict__ v,
                              DATA_TYPE *__restrict__ out)
{
  __shared__ DATA_TYPE vs[BLOCK_SIZE_1D];

  int c = blockIdx.x * blockDim.x + threadIdx.x;
  DATA_TYPE sum = 0;

  for (int r0 = 0; r0 < rows; r0 += BLOCK_SIZE_1D) {
    int r = r0 + threadIdx.x;
    vs[threadIdx.x] = (r < rows) ? v[r] : (DATA_TYPE)0;
    __syncthreads();

    int valid_rows = min(BLOCK_SIZE_1D, rows - r0);
    if (c < cols) {
      for (int k = 0; k < valid_rows; k++)
        sum += M[(size_t)(r0 + k) * cols + c] * vs[k];
    }
    __syncthreads();
  }

  if (c < cols)
    out[c] = sum;
}

int main(int argc, char **argv)
{
  int nx = NX;
  int ny = NY;

  size_t bytesA = (size_t)nx * ny * sizeof(DATA_TYPE);  /* matrix A / At  */
  size_t bytesY = (size_t)ny * sizeof(DATA_TYPE);       /* vectors x, y   */
  size_t bytesTmp = (size_t)nx * sizeof(DATA_TYPE);     /* vector tmp     */

  /* Host data allocation.
     y_seq, y_omp, y_omp_t, y_gpu and y_gpu_t hold the result of each
     version, so that every one of them can be validated separately; tmp is
     only used by the host versions (the GPU keeps its own tmp in device
     memory); At is the transposed matrix used by the OpenMP version 3. */
  POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, NX, NY, nx, ny);
  POLYBENCH_2D_ARRAY_DECL(At, DATA_TYPE, NY, NX, ny, nx);
  POLYBENCH_1D_ARRAY_DECL(x, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(tmp, DATA_TYPE, NX, nx);
  POLYBENCH_1D_ARRAY_DECL(y_seq, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(y_omp, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(y_omp_t, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(y_gpu, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(y_gpu_t, DATA_TYPE, NY, ny);

#if defined(USE_MANAGED)
  /* Managed mode: A, x and the two GPU result vectors live in unified memory */
  managed_swap(A,       bytesA);
  managed_swap(x,       bytesY);
  managed_swap(y_gpu,   bytesY);
  managed_swap(y_gpu_t, bytesY);
#elif defined(USE_PINNED)
  /* Pinned mode: A, x and the two GPU result vectors live in page-locked host memory */
  pinned_swap(A,       bytesA);
  pinned_swap(x,       bytesY);
  pinned_swap(y_gpu,   bytesY);
  pinned_swap(y_gpu_t, bytesY);
#endif

  /* Initialize array(s). */
  init_array(nx, ny, POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(x));

  printf("ATAX: HOST sequential vs HOST OpenMP (with/without transposition) "
         "vs DEVICE CUDA (with/without transposition)\n");
  printf("Memory mode: %s\n", MEM_MODE);
  printf("OpenMP threads: %d\n\n", omp_get_max_threads());

  /* ---------------------------- HOST: sequential ------------------------ */
  polybench_start_instruments;
  kernel_atax_seq(nx, ny,
                  POLYBENCH_ARRAY(A),
                  POLYBENCH_ARRAY(x),
                  POLYBENCH_ARRAY(y_seq),
                  POLYBENCH_ARRAY(tmp));
  polybench_stop_instruments;
  printf("[ HOST    (CPU)  sequential ]                          time (s): ");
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
  printf("[ HOST    (CPU)  OpenMP ]                              time (s): ");
  polybench_print_instruments;
  check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_omp));
  printf("\n");

  /* ------------------ HOST: OpenMP with blocked transposition ----------- */
  double t_omp_tr;
  polybench_start_instruments;
  kernel_atax_omp_t(nx, ny,
                    POLYBENCH_ARRAY(A),
                    POLYBENCH_ARRAY(At),
                    POLYBENCH_ARRAY(x),
                    POLYBENCH_ARRAY(y_omp_t),
                    POLYBENCH_ARRAY(tmp),
                    &t_omp_tr);
  polybench_stop_instruments;
  printf("[ HOST    (CPU)  OpenMP transp. total ]                time (s): ");
  polybench_print_instruments;
  printf("[ HOST    (CPU)  OpenMP transp. only transposition ]   time (s): %0.6f\n", t_omp_tr);
  check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_omp_t));
  printf("\n");

  /* ------------------------- DEVICE: common setup ----------------------- */

  /* Flat pointers to the host arrays (A is contiguous, row-major) */
  DATA_TYPE *h_A   = &POLYBENCH_ARRAY(A)[0][0];
  DATA_TYPE *h_x   = &POLYBENCH_ARRAY(x)[0];
  DATA_TYPE *h_y   = &POLYBENCH_ARRAY(y_gpu)[0];
  DATA_TYPE *h_y_t = &POLYBENCH_ARRAY(y_gpu_t)[0];

  /* Device pointers used by the kernels.
     d_At and d_tmp are device-only buffers in every mode (d_At is used only
     by version 5); d_tmp is the intermediate vector and never goes back to
     the host.
     d_A, d_x and the two result pointers depend on the memory mode:
       - default / pinned: separate device buffers (cudaMalloc); both GPU
         versions share the same output buffer d_y, so d_y_t == d_y;
       - managed: the kernels work directly on the managed host arrays, and
         each version writes its own result array.
     Allocation is done before the timers start, as in the original version,
     so the CUDA context creation is not measured. */
  DATA_TYPE *d_A, *d_At, *d_x, *d_y, *d_y_t, *d_tmp;
  gpuErrchk(cudaMalloc((void **)&d_At,  bytesA));
  gpuErrchk(cudaMalloc((void **)&d_tmp, bytesTmp));
#ifdef USE_MANAGED
  d_A   = h_A;
  d_x   = h_x;
  d_y   = h_y;
  d_y_t = h_y_t;
#else
  gpuErrchk(cudaMalloc((void **)&d_A, bytesA));
  gpuErrchk(cudaMalloc((void **)&d_x, bytesY));
  gpuErrchk(cudaMalloc((void **)&d_y, bytesY));
  d_y_t = d_y;
#endif

  /* CUDA events to time the kernels alone */
  cudaEvent_t k_start, k_mid, k_stop;
  gpuErrchk(cudaEventCreate(&k_start));
  gpuErrchk(cudaEventCreate(&k_mid));
  gpuErrchk(cudaEventCreate(&k_stop));

  /* --------------------- DEVICE: CUDA, no transposition ----------------- */
  {
    /* Launch configuration:
       kernel1 -> one 32x8 block every TILE_DIM rows of A
       kernel2 -> one thread per column, blocks of BLOCK_SIZE_1D threads */
    dim3 block1(TILE_DIM, BLOCK_ROWS);
    dim3 grid1((nx + TILE_DIM - 1) / TILE_DIM);
    dim3 block2(BLOCK_SIZE_1D);
    dim3 grid2((ny + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D);

    /* The PolyBench time includes transfers + kernels (default / pinned) or
       kernels + synchronization (managed) */
    polybench_start_instruments;

#ifndef USE_MANAGED
    /* Host -> device */
    gpuErrchk(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_x, h_x, bytesY, cudaMemcpyHostToDevice));
#endif

    /* The two kernels are on the same (default) stream: kernel2 starts only
       after kernel1 has completed tmp, without explicit synchronization */
    gpuErrchk(cudaEventRecord(k_start));
    atax_kernel1<<<grid1, block1>>>(nx, ny, d_A, d_x, d_tmp);
    gpuErrchk(cudaPeekAtLastError());
    atax_kernel2<<<grid2, block2>>>(nx, ny, d_A, d_tmp, d_y);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaEventRecord(k_stop));

#ifdef USE_MANAGED
    /* No copy back: wait for the kernels, after which the host can read the
       managed result (it must not touch managed data while the GPU works) */
    gpuErrchk(cudaDeviceSynchronize());
#else
    /* Device -> host (cudaMemcpy is blocking: it also waits for the kernels) */
    gpuErrchk(cudaMemcpy(h_y, d_y, bytesY, cudaMemcpyDeviceToHost));
#endif

    polybench_stop_instruments;

    /* Kernel-only time (the events are already complete at this point) */
    float k_ms;
    gpuErrchk(cudaEventSynchronize(k_stop));
    gpuErrchk(cudaEventElapsedTime(&k_ms, k_start, k_stop));

    printf("[ DEVICE  (GPU)  CUDA total ]                          time (s): ");
    polybench_print_instruments;
    printf("[ DEVICE  (GPU)  CUDA kernels ]                        time (s): %0.6f\n", k_ms * 1.0e-3);
    check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_gpu));
    printf("\n");
  }

  /* -------------------- DEVICE: CUDA with transposition ----------------- */
  {
    /* Launch configuration:
       transpose -> one 32x8 block per 32x32 tile of A
       gemv_t    -> one thread per output element, blocks of BLOCK_SIZE_1D threads */
    dim3 blockT(TILE_DIM, BLOCK_ROWS);
    dim3 gridT((ny + TILE_DIM - 1) / TILE_DIM, (nx + TILE_DIM - 1) / TILE_DIM);
    dim3 blockV(BLOCK_SIZE_1D);
    dim3 gridV1((nx + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D);  /* tmp has nx elements */
    dim3 gridV2((ny + BLOCK_SIZE_1D - 1) / BLOCK_SIZE_1D);  /* y   has ny elements */

    /* Clear the output buffers, so this version cannot "pass" by reusing
       the results left by version 4 (d_tmp is always reused; d_y_t is the
       same buffer as d_y in default / pinned mode) */
    gpuErrchk(cudaMemset(d_tmp, 0, bytesTmp));
    gpuErrchk(cudaMemset(d_y_t, 0, bytesY));

    /* The PolyBench time includes transfers + kernels (default / pinned) or
       kernels + synchronization (managed). In default / pinned mode A and x
       are copied again so that both GPU versions are measured in the same
       way; in managed mode there is nothing to copy. */
    polybench_start_instruments;

#ifndef USE_MANAGED
    gpuErrchk(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(d_x, h_x, bytesY, cudaMemcpyHostToDevice));
#endif

    gpuErrchk(cudaEventRecord(k_start));
    transpose_kernel<<<gridT, blockT>>>(nx, ny, d_A, d_At);
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaEventRecord(k_mid));
    gemv_t_kernel<<<gridV1, blockV>>>(ny, nx, d_At, d_x, d_tmp);  /* tmp = A * x     */
    gpuErrchk(cudaPeekAtLastError());
    gemv_t_kernel<<<gridV2, blockV>>>(nx, ny, d_A, d_tmp, d_y_t); /* y = A^T * tmp   */
    gpuErrchk(cudaPeekAtLastError());
    gpuErrchk(cudaEventRecord(k_stop));

#ifdef USE_MANAGED
    /* No copy back: wait for the kernels before the host reads y_gpu_t */
    gpuErrchk(cudaDeviceSynchronize());
#else
    gpuErrchk(cudaMemcpy(h_y_t, d_y_t, bytesY, cudaMemcpyDeviceToHost));
#endif

    polybench_stop_instruments;

    float t_tr, t_mv;
    gpuErrchk(cudaEventSynchronize(k_stop));
    gpuErrchk(cudaEventElapsedTime(&t_tr, k_start, k_mid));
    gpuErrchk(cudaEventElapsedTime(&t_mv, k_mid, k_stop));

    printf("[ DEVICE  (GPU)  CUDA transp. total ]                  time (s): ");
    polybench_print_instruments;
    printf("[ DEVICE  (GPU)  CUDA transp. kernels ]                time (s): %0.6f\n", (t_tr + t_mv) * 1.0e-3);
    printf("    of which transposition                             time (s): %0.6f\n", t_tr * 1.0e-3);
    printf("    of which two products                              time (s): %0.6f\n", t_mv * 1.0e-3);
    check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_gpu_t));
    printf("\n");
  }

  /* Prevent dead-code elimination. All live-out data must be printed
     by the function call in argument. */
  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y_seq)));
  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y_omp)));
  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y_omp_t)));
  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y_gpu)));
  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y_gpu_t)));

  /* Release resources */
  gpuErrchk(cudaEventDestroy(k_start));
  gpuErrchk(cudaEventDestroy(k_mid));
  gpuErrchk(cudaEventDestroy(k_stop));
  gpuErrchk(cudaFree(d_At));
  gpuErrchk(cudaFree(d_tmp));
#ifndef USE_MANAGED
  /* In managed mode d_A, d_x, d_y, d_y_t are the managed arrays, released
     below with managed_free */
  gpuErrchk(cudaFree(d_A));
  gpuErrchk(cudaFree(d_x));
  gpuErrchk(cudaFree(d_y));
#endif
#if defined(USE_MANAGED)
  managed_free(A);
  managed_free(x);
  managed_free(y_gpu);
  managed_free(y_gpu_t);
#elif defined(USE_PINNED)
  pinned_free(A);
  pinned_free(x);
  pinned_free(y_gpu);
  pinned_free(y_gpu_t);
#else
  POLYBENCH_FREE_ARRAY(A);
  POLYBENCH_FREE_ARRAY(x);
  POLYBENCH_FREE_ARRAY(y_gpu);
  POLYBENCH_FREE_ARRAY(y_gpu_t);
#endif
  POLYBENCH_FREE_ARRAY(At);
  POLYBENCH_FREE_ARRAY(tmp);
  POLYBENCH_FREE_ARRAY(y_seq);
  POLYBENCH_FREE_ARRAY(y_omp);
  POLYBENCH_FREE_ARRAY(y_omp_t);

  return 0;
}