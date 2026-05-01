NVCC      ?= nvcc
HIPCC     ?= hipcc
CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
CUDA_ARCH ?= sm_86
HIP_ARCH  ?= gfx1030
CUDA_HOME ?= /usr/local/cuda
ROCM_PATH ?= /opt/rocm
LAUNCHER  ?=
KMEANS_ARGS ?= -r -n 6 -m 10 -l 8 -o -i ../data/kmeans/kdd_cup

program = kmeans-cuda_hip_manual

common_obj = getopt.o read_input.o rmse.o kmeans.o cluster.o
kernel_obj = cuda_kernels.o hip_kernels.o
obj = $(common_obj) $(kernel_obj)

CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -D__HIP_PLATFORM_AMD__ -I$(CUDA_HOME)/include -I$(ROCM_PATH)/include
NVCCFLAGS := $(EXTRA_CFLAGS) -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -Wall
HIPFLAGS := $(EXTRA_CFLAGS) -std=c++17 -D__HIP_PLATFORM_AMD__ --offload-arch=$(HIP_ARCH)
LDFLAGS := -no-pie -L$(CUDA_HOME)/targets/x86_64-linux/lib -L$(CUDA_HOME)/lib64 -L$(ROCM_PATH)/lib -L$(ROCM_PATH)/lib64 -Wl,-rpath,$(CUDA_HOME)/targets/x86_64-linux/lib -Wl,-rpath,$(ROCM_PATH)/lib -lcudart -lamdhip64 -ldl -lpthread

ifeq ($(OPTIMIZE),yes)
  CXXFLAGS += -O3
  NVCCFLAGS += -O3
  HIPFLAGS += -O3
endif

ifeq ($(DEBUG),yes)
  CXXFLAGS += -g
  NVCCFLAGS += -g
  HIPFLAGS += -g
endif

all: $(program)

$(program): $(obj)
	$(CXX) $(obj) -o $@ $(LDFLAGS)

cuda_kernels.o: cuda_kernels.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

hip_kernels.o: hip_kernels.cu
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

cluster.o: cluster.cpp kmeans.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

kmeans.o: kmeans.cpp kmeans.h getopt.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f *.o *~ $(program) *.linkinfo

run: $(program)
	$(LAUNCHER) ./$(program) $(KMEANS_ARGS)
