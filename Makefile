NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
CXXFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra,-fopenmp

all: nlloc_gpu

nlloc_gpu: nlloc_gpu.cu
	$(NVCC) $(CXXFLAGS) nlloc_gpu.cu -o nlloc_gpu

clean:
	rm -f nlloc_gpu *.bin
