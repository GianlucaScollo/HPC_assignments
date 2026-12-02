/*
 * ATAX in CUDA:  y = A^T * (A * x)
 *
 * Il calcolo è diviso in due kernel eseguiti in sequenza sulla GPU, e il
 * vettore intermedio tmp resta in memoria device:
 *
 *  1) atax_kernel1: tmp = A * x
 *     Ogni blocco (TILE x ROWS = 32 x 8 thread) calcola TILE = 32 righe di tmp.
 *     La matrice viene percorsa a tile TILE x TILE caricati in shared memory con
 *     letture coalescenti (thread consecutivi leggono colonne consecutive della
 *     stessa riga). Nel prodotto ogni riga del tile è gestita da una colonna di
 *     thread (tx), e le ROWS righe di thread (ty) si dividono le colonne del
 *     tile. Il padding (TILE + 1) della shared memory evita i bank conflict
 *     nell'accesso "trasposto" As[tx][c]. Alla fine le ROWS somme parziali di
 *     ogni riga vengono ridotte in shared memory.
 *
 *  2) atax_kernel2: y = A^T * tmp
 *     Un thread per ogni elemento y[j] (cioè per ogni colonna di A). Thread
 *     consecutivi leggono A[i][j] con j consecutivi: gli accessi sono
 *     coalescenti senza dover trasporre A. Il vettore tmp viene caricato a
 *     blocchi di BS2 elementi in shared memory e riletto in broadcast da tutti
 *     i thread del blocco.
 *
 * Il tempo PolyBench include i trasferimenti host<->device; il tempo dei soli
 * kernel viene misurato a parte con i CUDA event. Con -DUSE_PINNED la memoria
 * host viene registrata come pinned per velocizzare i trasferimenti; con
 * -DCHECK il risultato viene confrontato con una versione sequenziale su CPU.
 */

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <math.h>

extern "C" {
#include <polybench.h>
}
#include "atax.h"

/* Controllo errori delle chiamate CUDA: stampa file/riga ed esce in caso di errore */
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true)
{
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) exit(code);
  }
}

#define TILE 32   /* lato del tile di A (kernel1) = righe di tmp per blocco = ampiezza di un warp */
#define ROWS 8    /* righe di thread per blocco nel kernel1 (blocco 32x8 = 256 thread) */
#define BS2  256  /* thread per blocco nel kernel2 e dimensione del chunk di tmp in shared */

/* Inizializzazione dei dati (identica alla versione PolyBench originale) */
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

/* Stampa del risultato (usata solo per evitare la dead code elimination) */
static void print_array(int ny, DATA_TYPE POLYBENCH_1D(y, NY, ny))
{
  int i;
  for (i = 0; i < ny; i++) {
    fprintf(stderr, DATA_PRINTF_MODIFIER, y[i]);
    if (i % 20 == 0) fprintf(stderr, "\n");
  }
  fprintf(stderr, "\n");
}

/*
 * Kernel 1: tmp = A * x
 * Blocco TILE x ROWS; il blocco blockIdx.x calcola le righe [row0, row0 + TILE).
 */
__global__ void atax_kernel1(int nx, int ny,
                             const DATA_TYPE *__restrict__ A,
                             const DATA_TYPE *__restrict__ x,
                             DATA_TYPE *__restrict__ tmp)
{
  __shared__ DATA_TYPE As[TILE][TILE + 1]; /* tile di A; +1 di padding contro i bank conflict */
  __shared__ DATA_TYPE xs[TILE];           /* porzione di x corrispondente alle colonne del tile */
  __shared__ DATA_TYPE part[ROWS][TILE];   /* somme parziali per la riduzione finale */

  int tx = threadIdx.x, ty = threadIdx.y;
  int row0 = blockIdx.x * TILE;            /* prima riga di A gestita dal blocco */
  DATA_TYPE sum = 0;                       /* somma parziale della riga row0 + tx */

  /* Scorre le colonne di A a passi di TILE */
  for (int j0 = 0; j0 < ny; j0 += TILE) {
    int col = j0 + tx;

    /* Caricamento coalescente del tile: ogni riga di thread (ty) carica
       TILE/ROWS righe; i bordi fuori matrice sono riempiti con 0 */
    for (int r = ty; r < TILE; r += ROWS) {
      int row = row0 + r;
      As[r][tx] = (row < nx && col < ny) ? A[(size_t)row * ny + col] : (DATA_TYPE)0;
    }
    /* La prima riga di thread carica il segmento di x */
    if (ty == 0)
      xs[tx] = (col < ny) ? x[col] : (DATA_TYPE)0;
    __syncthreads();  /* tile e xs completi prima del calcolo */

    /* Il thread (tx, ty) accumula, per la riga tx, le colonne ty, ty+ROWS, ...
       Accesso As[tx][c]: grazie al padding i 32 thread del warp colpiscono
       banchi diversi; xs[c] è letto in broadcast */
    for (int c = ty; c < TILE; c += ROWS)
      sum += As[tx][c] * xs[c];
    __syncthreads();  /* nessuno sovrascrive il tile finché tutti non hanno finito */
  }

  /* Riduzione: per ogni riga tx si sommano i ROWS contributi parziali */
  part[ty][tx] = sum;
  __syncthreads();
  if (ty == 0) {
    DATA_TYPE s = 0;
    for (int k = 0; k < ROWS; k++)
      s += part[k][tx];
    int row = row0 + tx;
    if (row < nx)
      tmp[row] = s;  /* scrittura coalescente del risultato */
  }
}

/*
 * Kernel 2: y = A^T * tmp
 * Un thread per colonna j di A: y[j] = sum_i A[i][j] * tmp[i].
 */
__global__ void atax_kernel2(int nx, int ny,
                             const DATA_TYPE *__restrict__ A,
                             const DATA_TYPE *__restrict__ tmp,
                             DATA_TYPE *__restrict__ y)
{
  __shared__ DATA_TYPE ts[BS2];  /* chunk di tmp condiviso dal blocco */

  int j = blockIdx.x * blockDim.x + threadIdx.x;  /* colonna gestita dal thread */
  DATA_TYPE sum = 0;

  /* Scorre le righe di A a chunk di BS2 */
  for (int i0 = 0; i0 < nx; i0 += BS2) {
    /* Caricamento cooperativo (coalescente) del chunk di tmp */
    int i = i0 + threadIdx.x;
    ts[threadIdx.x] = (i < nx) ? tmp[i] : (DATA_TYPE)0;
    __syncthreads();

    /* Accumulo: A[i0+k][j] è coalescente lungo j, ts[k] è un broadcast.
       Il controllo j < ny è dopo il caricamento così tutti i thread
       partecipano a __syncthreads() */
    int lim = min(BS2, nx - i0);
    if (j < ny)
      for (int k = 0; k < lim; k++)
        sum += A[(size_t)(i0 + k) * ny + j] * ts[k];
    __syncthreads();  /* ts può essere sovrascritto solo dopo l'uso */
  }

  if (j < ny)
    y[j] = sum;
}

#ifdef CHECK
/* Versione sequenziale di riferimento per la verifica della correttezza */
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

  /* Allocazione e inizializzazione dei dati host */
  POLYBENCH_2D_ARRAY_DECL(A, DATA_TYPE, NX, NY, nx, ny);
  POLYBENCH_1D_ARRAY_DECL(x, DATA_TYPE, NY, ny);
  POLYBENCH_1D_ARRAY_DECL(y, DATA_TYPE, NY, ny);

  init_array(nx, ny, POLYBENCH_ARRAY(A), POLYBENCH_ARRAY(x));

  /* Puntatori "piatti" agli array host (A è contigua, row-major) */
  DATA_TYPE *h_A = &POLYBENCH_ARRAY(A)[0][0];
  DATA_TYPE *h_x = &POLYBENCH_ARRAY(x)[0];
  DATA_TYPE *h_y = &POLYBENCH_ARRAY(y)[0];

  size_t bytesA = (size_t)nx * ny * sizeof(DATA_TYPE);

#ifdef USE_PINNED
  /* Registra la memoria host come pinned: trasferimenti DMA più veloci */
  gpuErrchk(cudaHostRegister(h_A, bytesA, cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_x, ny * sizeof(DATA_TYPE), cudaHostRegisterDefault));
  gpuErrchk(cudaHostRegister(h_y, ny * sizeof(DATA_TYPE), cudaHostRegisterDefault));
#endif

  /* Allocazione device; d_tmp è il vettore intermedio, non torna mai sull'host */
  DATA_TYPE *d_A, *d_x, *d_y, *d_tmp;
  gpuErrchk(cudaMalloc((void **)&d_A,   bytesA));
  gpuErrchk(cudaMalloc((void **)&d_x,   ny * sizeof(DATA_TYPE)));
  gpuErrchk(cudaMalloc((void **)&d_y,   ny * sizeof(DATA_TYPE)));
  gpuErrchk(cudaMalloc((void **)&d_tmp, nx * sizeof(DATA_TYPE)));

  /* Configurazione di lancio:
     kernel1 -> un blocco 32x8 ogni TILE righe di A
     kernel2 -> un thread per colonna, blocchi da BS2 thread */
  dim3 block1(TILE, ROWS);
  dim3 grid1((nx + TILE - 1) / TILE);
  dim3 block2(BS2);
  dim3 grid2((ny + BS2 - 1) / BS2);

  /* Eventi CUDA per misurare il tempo dei soli kernel */
  cudaEvent_t k_start, k_stop;
  cudaEventCreate(&k_start);
  cudaEventCreate(&k_stop);

  /* Il tempo PolyBench comprende trasferimenti + kernel */
  polybench_start_instruments;

  /* Host -> device */
  gpuErrchk(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
  gpuErrchk(cudaMemcpy(d_x, h_x, ny * sizeof(DATA_TYPE), cudaMemcpyHostToDevice));

  /* I due kernel sono sullo stesso stream (default): kernel2 parte solo
     dopo che kernel1 ha completato tmp, senza sincronizzazioni esplicite */
  cudaEventRecord(k_start);
  atax_kernel1<<<grid1, block1>>>(nx, ny, d_A, d_x, d_tmp);
  gpuErrchk(cudaPeekAtLastError());
  atax_kernel2<<<grid2, block2>>>(nx, ny, d_A, d_tmp, d_y);
  gpuErrchk(cudaPeekAtLastError());
  cudaEventRecord(k_stop);

  /* Device -> host (cudaMemcpy è bloccante: attende anche la fine dei kernel) */
  gpuErrchk(cudaMemcpy(h_y, d_y, ny * sizeof(DATA_TYPE), cudaMemcpyDeviceToHost));

  polybench_stop_instruments;
  polybench_print_instruments;

  float k_ms;
  cudaEventElapsedTime(&k_ms, k_start, k_stop);
  fprintf(stderr, "Tempo dei soli kernel: %.3f ms\n", k_ms);

#ifdef CHECK
  /* Verifica: errore relativo massimo tra risultato GPU e riferimento CPU */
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

  /* Rilascio delle risorse */
  cudaEventDestroy(k_start); cudaEventDestroy(k_stop);
  cudaFree(d_A); cudaFree(d_x); cudaFree(d_y); cudaFree(d_tmp);
#ifdef USE_PINNED
  cudaHostUnregister(h_A); cudaHostUnregister(h_x); cudaHostUnregister(h_y);
#endif
  POLYBENCH_FREE_ARRAY(A);
  POLYBENCH_FREE_ARRAY(x);
  POLYBENCH_FREE_ARRAY(y);

  return 0;
}
