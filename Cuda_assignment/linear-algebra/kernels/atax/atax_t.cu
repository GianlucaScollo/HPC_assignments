#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <polybench.h>

#include "atax.h"

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true)
{
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) exit(code);
  }
}

#define TDIM  32
#define TROWS 8
#define BS    256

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

static void print_array(int ny, DATA_TYPE POLYBENCH_1D(y, NY, ny))
{
  int i;
  for (i = 0; i < ny; i++) {
    fprintf(stderr, DATA_PRINTF_MODIFIER, y[i]);
    if (i % 20 == 0) fprintf(stderr, "\n");
  }
  fprintf(stderr, "\n");
}

__global__ void transpose(int nx, int ny,
                          const DATA_TYPE *__restrict__ A,
                          DATA_TYPE *__restrict__ At)
{
  __shared__ DATA_TYPE tile[TDIM][TDIM + 1];

  int c = blockIdx.x * TDIM + threadIdx.x;
  int r = blockIdx.y * TDIM + threadIdx.y;
  for (int k = 0; k < TDIM; k += TROWS)
    if (c < ny && r + k < nx)
      tile[threadIdx.y + k][threadIdx.x] = A[(size_t)(r + k) * ny + c];

  __syncthreads();

  c = blockIdx.y * TDIM + threadIdx.x;
  r = blockIdx.x * TDIM + threadIdx.y;
  for (int k = 0; k < TDIM; k += TROWS)
    if (c < nx && r + k < ny)
      At[(size_t)(r + k) * nx + c] = tile[threadIdx.x][threadIdx.y + k];
}

__global__ void gemv_t(int rows, int cols,
                       const DATA_TYPE *__restrict__ M,
                       const DATA_TYPE *__restrict__ v,
                       DATA_TYPE *__restrict__ out)
{
  __shared__ DATA_TYPE vs[BS];

  int c = blockIdx.x * blockDim.x + threadIdx.x;
  DATA_TYPE sum = 0;

  for (int r0 = 0; r0 < rows; r0 += BS) {
    int r = r0 + threadIdx.x;
    vs[threadIdx.x] = (r < rows) ? v[r] : (DATA_TYPE)0;
    __syncthreads();

    int lim = min(BS, rows - r0);
    if (c < cols)
      for (int k = 0; k < lim; k++)
        sum += M[(size_t)(r0 + k) * cols + c] * vs[k];
    __syncthreads();
  }

  if (c < cols)
    out[c] = sum;
}

#ifdef CHECK
static void kernel_atax_cpu(int nx, int ny, const DATA_TYPE *A, const DATA_TYPE *x,
                            DATA_TYPE *y, DATA_TYPE *tmp)
{
  for (int i = 0; i < ny; i++) y[i] = 0;
  for (int i = 0; i < nx; i++) {
    tmp[i] = 0;
    for (int j = 0; j < ny; j++) tmp[i] += A[(size_t)i * ny + j] * x[j];
    for (int j = 0; j < ny; j++) y[j]   += A[(size_t)i * ny + j] * tmp[i];
  }
}
#endif

int main(int argc, char **argv)
{
  int nx = NX;
  int ny = NY;

  POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, NX, NY, nx, ny);
  POLYBENCH_1D_ARRAY_DECL(x, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(y, DATA_TYPE, NY, ny);

  init_array(nx, ny, POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(x));

  DATA_TYPE *h_A = &POLYBENCH_ARRAY(A)[0][0];
  DATA_TYPE *h_x = &POLYBENCH_ARRAY(x)[0];
  DATA_TYPE *h_y = &POLYBENCH_ARRAY(y)[0];

  size_t bytesA = (size_t)nx * ny * sizeof(DATA_TYPE);

#ifdef USE_PINNED
  gpuErrchk(cudaHostRegister(h_A, bytesA, cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_x, ny * sizeof(DATA_TYPE), cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_y, ny * sizeof(DATA_TYPE), cudaHostRegisterDefault));
#endif

  DATA_TYPE *d_A, *d_At, *d_x, *d_y, *d_tmp;
  gpuErrchk(cudaMalloc((void **)&d_A,   bytesA));
  gpuErrchk(cudaMalloc((void **)&d_At,  bytesA));
  gpuErrchk(cudaMalloc((void **)&d_x,   ny * sizeof(DATA_TYPE)));
  gpuErrchk(cudaMalloc((void **)&d_y,   ny * sizeof(DATA_TYPE)));
  gpuErrchk(cudaMalloc((void **)&d_tmp, nx * sizeof(DATA_TYPE)));

  dim3 blockT(TDIM, TROWS);
  dim3 gridT((ny + TDIM - 1) / TDIM, (nx + TDIM - 1) / TDIM);
  dim3 blockV(BS);
  dim3 grid1((nx + BS - 1) / BS);
  dim3 grid2((ny + BS - 1) / BS);

  cudaEvent_t e0, e1, e2;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventCreate(&e2);

  polybench_start_instruments;

  gpuErrchk(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
  gpuErrchk(cudaMemcpy(d_x, h_x, ny * sizeof(DATA_TYPE), cudaMemcpyHostToDevice));

  cudaEventRecord(e0);
  transpose<<<gridT, blockT>>>(nx, ny, d_A, d_At);
  gpuErrchk(cudaPeekAtLastError());
  cudaEventRecord(e1);
  gemv_t<<<grid1, blockV>>>(ny, nx, d_At, d_x, d_tmp);
  gpuErrchk(cudaPeekAtLastError());
  gemv_t<<<grid2, blockV>>>(nx, ny, d_A, d_tmp, d_y);
  gpuErrchk(cudaPeekAtLastError());
  cudaEventRecord(e2);

  gpuErrchk(cudaMemcpy(h_y, d_y, ny * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));

  polybench_stop_instruments;
  polybench_print_instruments;

  float t_tr, t_mv;
  cudaEventElapsedTime(&t_tr, e0, e1);
  cudaEventElapsedTime(&t_mv, e1, e2);
  fprintf(stderr, "Trasposizione: %.3f ms\n", t_tr);
  fprintf(stderr, "Due prodotti:  %.3f ms\n", t_mv);
  fprintf(stderr, "Totale kernel: %.3f ms\n", t_tr + t_mv);

#ifdef CHECK
  {
    DATA_TYPE *y_ref = (DATA_TYPE *)malloc(ny * sizeof(DATA_TYPE));
    DATA_TYPE *t_ref = (DATA_TYPE *)malloc(nx * sizeof(DATA_TYPE));
    kernel_atax_cpu(nx, ny, h_A, h_x, y_ref, t_ref);
    double maxrel = 0.0;
    for (int j = 0; j < ny; j++) {
      double den = fabs((double)y_ref[j]) > 1e-12 ? fabs((double)y_ref[j]) : 1.0;
      double rel = fabs((double)h_y[j] - (double)y_ref[j]) / den;
      if (rel > maxrel) maxrel = rel;
    }
    fprintf(stderr, "Errore relativo massimo GPU vs CPU: %e\n", maxrel);
    free(y_ref); free(t_ref);
  }
#endif

  polybench_prevent_dce(print_array(ny, POLYBENCH_ARRAY(y)));

  cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
  cudaFree(d_A); cudaFree(d_At); cudaFree(d_x); cudaFree(d_y); cudaFree(d_tmp);
#ifdef USE_PINNED
  cudaHostUnregister(h_A); cudaHostUnregister(h_x); cudaHostUnregister(h_y);
#endif
  POLYBENCH_FREE_ARRAY(A);
  POLYBENCH_FREE_ARRAY(x);
  POLYBENCH_FREE_ARRAY(y);

  return 0;
}