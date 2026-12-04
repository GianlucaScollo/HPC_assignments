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
 * Every result is validated against the reference file with check_reference()
 * (the same validation used by the other atax_*.cu versions).
 *
 * 
 * OpenMP version with transposition (3)
 * -------------------------------------
 * In atax_A the second product y[j] = sum_i A[i][j] * tmp[i] walks A by
 * columns: every access jumps ny elements ahead, so cache lines are used
 * badly and the hardware prefetcher cannot help. Here A is first transposed
 * into At (ny x nx) with a blocked (tiled) algorithm: the matrix is split in
 * HTB x HTB blocks, small enough that the source block and the destination
 * block both stay in L1/L2 cache, so neither the reads nor the writes thrash
 * the cache. The blocks are distributed among the threads (collapse(2)).
 * After that:
 *   - tmp[i] = sum_j A[i][j]  * x[j]    -> row i of A,  contiguous
 *   - y[j]   = sum_i At[j][i] * tmp[i]  -> row j of At, contiguous
 * Both inner loops are unit-stride dot products, vectorized with
 * "omp simd reduction". The transposition time is included in the total and
 * is also reported separately.
 *
 * 
 * CUDA version without transposition (4)
 * --------------------------------------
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
 * 
 * CUDA version with transposition (5)
 * -----------------------------------
 *  1) transpose_kernel: At = A^T, using TILE x (TILE+1) tiles in shared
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
 *                 are copied are page-locked with cudaHostRegister, so the
 *                 driver does not need a staging copy. The registration is
 *                 done after the three HOST versions have run, so their times
 *                 are not affected. On the Jetson, where CPU and GPU share
 *                 the same DRAM, the gain can be small.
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
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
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

#if defined(USE_MANAGED) && defined(POLYBENCH_PADDING_FACTOR) && (POLYBENCH_PADDING_FACTOR != 0)
#error "USE_MANAGED assumes POLYBENCH_PADDING_FACTOR == 0 (flat, unpadded arrays)"
#endif

/* Name of the memory mode, printed at the beginning of the run */
#if defined(USE_MANAGED)
#define MEM_MODE "managed (cudaMallocManaged, no explicit copies)"
#elif defined(USE_PINNED)
#define MEM_MODE "pinned (cudaHostRegister + cudaMemcpy)"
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
  free((void *)ptr);
  gpuErrchk(cudaMallocManaged(&p, bytes));
  ptr = (T *)p;
}

/* Release a buffer obtained with managed_swap (it must not go to free()) */
template <typename T>
static void managed_free(T *ptr)
{
  gpuErrchk(cudaFree((void *)ptr));
}
#endif 


#define TILE 32   /* side of the A tile (kernel1, transpose) = warp width */
#define ROWS 8    /* thread rows per block in kernel1 / transpose (32x8 = 256 threads) */
#define BS2  256  /* threads per block in the gemv kernels and size of the vector chunk in shared memory */

#define HTB  32   /* side of the blocks of the host (OpenMP) transposition */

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

  #pragma omp parallel private(i,j,ii,jj)
  {
    /* Step 1: At = A^T, block by block.
       Each (ii, jj) block is an independent unit of work; collapse(2)
       distributes all the blocks of the matrix among the threads.
       Inside a block, the HTB rows of A being read and the HTB rows of At
       being written all fit in cache at the same time. */
    #pragma omp for collapse(2) schedule(static)
    for (ii = 0; ii < _PB_NX; ii += HTB)
      for (jj = 0; jj < _PB_NY; jj += HTB)
      {
        int imax = MIN(ii + HTB, _PB_NX);
        int jmax = MIN(jj + HTB, _PB_NY);
        for (i = ii; i < imax; i++)
          for (j = jj; j < jmax; j++)
            At[j][i] = A[i][j];
      }
    /* implicit barrier: At is complete */

    #pragma omp master
    t1 = omp_get_wtime();

    /* Step 2: tmp = A * x. Row i of A is contiguous: unit-stride dot product */
    #pragma omp for schedule(static)
    for (i = 0; i < _PB_NX; i++)
    {
      DATA_TYPE s = 0;
      #pragma omp simd reduction(+:s)
      for (j = 0; j < _PB_NY; j++)
        s += A[i][j] * x[j];
      tmp[i] = s;
    }
    /* implicit barrier: tmp is complete */

    /* Step 3: y = A^T * tmp = At * tmp. Row j of At (= column j of A) is
       now contiguous too: no more strided accesses */
    #pragma omp for schedule(static)
    for (j = 0; j < _PB_NY; j++)
    {
      DATA_TYPE s = 0;
      #pragma omp simd reduction(+:s)
      for (i = 0; i < _PB_NX; i++)
        s += At[j][i] * tmp[i];
      y[j] = s;
    }
  }

  *t_transpose = t1 - t0;
}

/* ------------------------------------------------------------------------ */
/* DEVICE version 4: CUDA kernels without transposition                     */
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

/* ------------------------------------------------------------------------ */
/* DEVICE version 5: CUDA kernels with transposition (atax_t)               */
/* ------------------------------------------------------------------------ */

/*
 * Transposition At = A^T (A is nx x ny, At is ny x nx).
 * Block of TILE x ROWS threads, each block moves one TILE x TILE tile:
 * read of A coalesced along the columns of A, write of At coalesced along
 * the columns of At; the tile in shared memory (with +1 padding) does the
 * "turn" without bank conflicts.
 */
__global__ void transpose_kernel(int nx, int ny,
                                 const DATA_TYPE *__restrict__ A,
                                 DATA_TYPE *__restrict__ At)
{
  __shared__ DATA_TYPE tile[TILE][TILE + 1];

  /* Read: (r, c) in A */
  int c = blockIdx.x * TILE + threadIdx.x;
  int r = blockIdx.y * TILE + threadIdx.y;
  for (int k = 0; k < TILE; k += ROWS)
    if (c < ny && r + k < nx)
      tile[threadIdx.y + k][threadIdx.x] = A[(size_t)(r + k) * ny + c];

  __syncthreads();

  /* Write: the block indices are swapped, (r, c) is now in At */
  c = blockIdx.y * TILE + threadIdx.x;
  r = blockIdx.x * TILE + threadIdx.y;
  for (int k = 0; k < TILE; k += ROWS)
    if (c < nx && r + k < ny)
      At[(size_t)(r + k) * nx + c] = tile[threadIdx.x][threadIdx.y + k];
}

/*
 * "Column" gemv: out[c] = sum_r M[r][c] * v[r], M is rows x cols.
 * One thread per column; the accesses M[r][c] are coalesced along c and the
 * vector v is staged in shared memory in chunks of BS2 elements.
 *   M = At (ny x nx), v = x   -> out = tmp = A * x
 *   M = A  (nx x ny), v = tmp -> out = y   = A^T * tmp
 */
__global__ void gemv_t_kernel(int rows, int cols,
                              const DATA_TYPE *__restrict__ M,
                              const DATA_TYPE *__restrict__ v,
                              DATA_TYPE *__restrict__ out)
{
  __shared__ DATA_TYPE vs[BS2];

  int c = blockIdx.x * blockDim.x + threadIdx.x;
  DATA_TYPE sum = 0;

  for (int r0 = 0; r0 < rows; r0 += BS2) {
    int r = r0 + threadIdx.x;
    vs[threadIdx.x] = (r < rows) ? v[r] : (DATA_TYPE)0;
    __syncthreads();

    int lim = min(BS2, rows - r0);
    if (c < cols)
      for (int k = 0; k < lim; k++)
        sum += M[(size_t)(r0 + k) * cols + c] * vs[k];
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

#ifdef USE_MANAGED
  /* Managed mode: the arrays that cross the host/device boundary (the input
    A and x, and the two GPU results) live in managed memory. They are
    swapped before init_array(), so every access, host or device, uses the
    managed buffers. */
  managed_swap(A,       bytesA);
  managed_swap(x,       bytesY);
  managed_swap(y_gpu,   bytesY);
  managed_swap(y_gpu_t, bytesY);
#endif

  /* Initialize array(s). */
  init_array(nx, ny, POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(x));

  printf("ATAX: HOST sequential vs HOST OpenMP (with/without transposition) "
         "vs DEVICE CUDA (with/without transposition)\n");
  printf("OpenMP threads: %d\n\n", omp_get_max_threads());

  /* ---------------------------- HOST: sequential ------------------------ */
  polybench_start_instruments;
  kernel_atax_seq(nx, ny,
                  POLYBENCH_ARRAY(A),
                  POLYBENCH_ARRAY(x),
                  POLYBENCH_ARRAY(y_seq),
                  POLYBENCH_ARRAY(tmp));
  polybench_stop_instruments;
  printf("[HOST   (CPU) sequential       ] time (s): ");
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
  printf("[HOST   (CPU) OpenMP           ] time (s): ");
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
  printf("[HOST   (CPU) OpenMP transp. total ] time (s): ");
  polybench_print_instruments;
  printf("[HOST   (CPU) OpenMP transp. only  ] time (s): %0.6f\n", t_omp_tr);
  check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_omp_t));
  printf("\n");

  /* ------------------------- DEVICE: common setup ----------------------- */

  /* Flat pointers to the host arrays (A is contiguous, row-major) */
  DATA_TYPE *h_A   = &POLYBENCH_ARRAY(A)[0][0];
  DATA_TYPE *h_x   = &POLYBENCH_ARRAY(x)[0];
  DATA_TYPE *h_y   = &POLYBENCH_ARRAY(y_gpu)[0];
  DATA_TYPE *h_y_t = &POLYBENCH_ARRAY(y_gpu_t)[0];

#ifdef USE_PINNED
  /* Register the host memory as pinned: faster DMA transfers */
  gpuErrchk(cudaHostRegister(h_A,   bytesA, cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_x,   bytesY, cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_y,   bytesY, cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_y_t, bytesY, cudaHostRegisterDefault));
#endif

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
  gpuErrchk(cudaMalloc((void **)&d_tmp, nx * sizeof(DATA_TYPE)));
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
       kernel1 -> one 32x8 block every TILE rows of A
       kernel2 -> one thread per column, blocks of BS2 threads */
    dim3 block1(TILE, ROWS);
    dim3 grid1((nx + TILE - 1) / TILE);
    dim3 block2(BS2);
    dim3 grid2((ny + BS2 - 1) / BS2);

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

    printf("[DEVICE (GPU) CUDA total         ] time (s): ");
    polybench_print_instruments;
    printf("[DEVICE (GPU) CUDA kernels       ] time (s): %0.6f\n", k_ms * 1.0e-3);
    check_reference(ATAX_REFERENCE_PATH, nx, ny, POLYBENCH_ARRAY(y_gpu));
    printf("\n");
  }

  /* -------------------- DEVICE: CUDA with transposition ----------------- */
  {
    /* Launch configuration:
       transpose -> one 32x8 block per 32x32 tile of A
       gemv_t    -> one thread per output element, blocks of BS2 threads */
    dim3 blockT(TILE, ROWS);
    dim3 gridT((ny + TILE - 1) / TILE, (nx + TILE - 1) / TILE);
    dim3 blockV(BS2);
    dim3 gridV1((nx + BS2 - 1) / BS2);  /* tmp has nx elements */
    dim3 gridV2((ny + BS2 - 1) / BS2);  /* y   has ny elements */

    /* Clear the output buffers, so this version cannot "pass" by reusing
       the results left by version 4 (d_tmp is always reused; d_y_t is the
       same buffer as d_y in default / pinned mode) */
    gpuErrchk(cudaMemset(d_tmp, 0, nx * sizeof(DATA_TYPE)));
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

    printf("[DEVICE (GPU) CUDA transp. total ] time (s): ");
    polybench_print_instruments;
    printf("[DEVICE (GPU) CUDA transp. kernels] time (s): %0.6f\n", (t_tr + t_mv) * 1.0e-3);
    printf("    of which transposition        time (s): %0.6f\n", t_tr * 1.0e-3);
    printf("    of which two products         time (s): %0.6f\n", t_mv * 1.0e-3);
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
#ifdef USE_PINNED
  gpuErrchk(cudaHostUnregister(h_A));
  gpuErrchk(cudaHostUnregister(h_x));
  gpuErrchk(cudaHostUnregister(h_y));
  gpuErrchk(cudaHostUnregister(h_y_t));
#endif
#ifdef USE_MANAGED
  managed_free(A);
  managed_free(x);
  managed_free(y_gpu);
  managed_free(y_gpu_t);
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