INCPATHS = -I$(UTIL_DIR)

ifndef CUDA_HOME
CUDA_HOME := /usr/local/cuda
endif
NVCC = $(CUDA_HOME)/bin/nvcc
CC   = gcc

BENCHMARK = $(shell basename `pwd`)
EXE       = $(BENCHMARK)_acc
BUILD_DIR ?= ./build

CU_SRC  = $(if $(IMPL),$(IMPL),$(BENCHMARK).cu)
C_SRC   = $(EXTRA_SRC) $(UTIL_DIR)/polybench.c
HEADERS = $(BENCHMARK).h $(EXTRA_HEADERS) $(UTIL_DIR)/polybench.h

CU_OBJ = $(BUILD_DIR)/$(notdir $(CU_SRC:.cu=.o))
C_OBJS = $(addprefix $(BUILD_DIR)/,$(notdir $(C_SRC:.c=.o)))
OBJS   = $(CU_OBJ) $(C_OBJS)

vpath %.c $(UTIL_DIR)

OPT      = -O2 -g
CFLAGS   = $(OPT) -fopenmp -I. $(INCPATHS) $(EXT_CFLAGS)
NVOPT    = -Xcompiler -fopenmp -lineinfo -arch=sm_53 --ptxas-options=-v
NVCFLAGS = $(OPT) -I. $(INCPATHS) $(NVOPT) $(EXT_CFLAGS)
NVLDFLAGS = -lm -lcudart -lgomp $(EXT_LDFLAGS)

.PHONY: all exe clean veryclean run

all : exe
exe : $(EXE)

$(EXE) : $(OBJS)
	$(NVCC) $(NVCFLAGS) $^ -o $@ $(NVLDFLAGS)

$(BUILD_DIR)/%.o : %.cu $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o : %.c $(HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

run : $(EXE)
	./$(EXE)

clean :
	-rm -rf $(BUILD_DIR) $(EXE) *~

veryclean : clean