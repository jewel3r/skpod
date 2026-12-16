ARCH ?= sm_60
HOST_COMP ?= mpicc

NVCC = nvcc
NVCCFLAGS = -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP)
LDFLAGS = -lstdc++ -lm

all: cuda

cuda: cuda.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f cuda