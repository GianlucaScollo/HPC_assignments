# HPC Assignments

Repository containing the code developed for the High Performance Computing assignments.

## Assignments

### OpenMP assignment

Contains the CPU parallel implementations (OpenMP) and experiments for the ATAX kernel, based on the PolyBench benchmark suite.

See [`OpenMP_assignment/README.md`](OpenMP_assignment/README.md) for setup instructions and [`OpenMP_assignment/linear-algebra/kernels/atax/README.md`](OpenMP_assignment/linear-algebra/kernels/atax/README.md) for ATAX-specific instructions.

### Cuda assignment

Contains the GPU parallel implementations (CUDA) and comparative experiments across CPU sequential, CPU OpenMP, and GPU CUDA versions (with and without matrix transposition, and across pageable, pinned, and managed memory modes).

See [`Cuda_assignment/README.md`](Cuda_assignment/README.md) for setup instructions and [`Cuda_assignment/linear-algebra/kernels/atax/README.md`](Cuda_assignment/linear-algebra/kernels/atax/README.md) for ATAX-specific instructions.

## Reproducing results

Each assignment provides scripts and documented commands to reproduce its experiments:
- OpenMP benchmark script: [`OpenMP_assignment/scripts/run_benchmarks.sh`](OpenMP_assignment/scripts/run_benchmarks.sh)
- CUDA comparison benchmark script: [`Cuda_assignment/scripts/run_benchmarks.sh`](Cuda_assignment/scripts/run_benchmarks.sh)

Before running an experiment, check the README of the relevant assignment and make sure its prerequisites are installed.

## Authors

- **Name:** Gianluca Scollo - *UNIMORE ID:* 187575 - *Email:* 333517@studenti.unimore.it
- **Name:** Lorenzo Contri - *UNIMORE ID:* 222928 - *Email:* 394649@studenti.unimore.it
- **Name:** Tchinda Ngoune Samory - *UNIMORE ID:* 255111 - *Email:* 396047@studenti.unimore.it 

## Repository structure

```text
HPC_assignments/
│
├── Cuda_assignment/
│   ├── linear-algebra/
│   │   └── kernels/
│   │       └── atax/
│   │           ├── References/
│   │           ├── atax_comparison.cu
│   │           ├── atax_validation.c
│   │           ├── atax_validation.h
│   │           ├── atax.cu
│   │           ├── atax.h
│   │           ├── Makefile
│   │           └── README.md
│   ├── presentation/
│   │   └── ATAX_Cuda_presentation.pdf
│   ├── scripts/
│   │   └── run_benchmarks.sh
│   ├── utilities/
│   └── README.md
│
├── OpenMP_assignment/
│   ├── linear-algebra/
│   │   └── kernels/
│   │       └── atax/
│   │           ├── References/
│   │           ├── atax_A.c
│   │           ├── atax_partial.c
│   │           ├── atax_seq.c
│   │           ├── atax_tmp.c
│   │           ├── atax_validation.c
│   │           ├── atax_validation.h
│   │           ├── atax.c
│   │           ├── atax.h
│   │           ├── Makefile
│   │           └── README.md
│   ├── presentation/
│   │   └── ATAX_OpenMP_presentation.pdf
│   ├── scripts/
│   │   └── run_benchmarks.sh
│   ├── utilities/
│   └── README.md
│
├── .gitignore
└── README.md
```

The repository is organized by assignment. Each assignment has its own README with setup and execution instructions, while this file provides the general overview.
