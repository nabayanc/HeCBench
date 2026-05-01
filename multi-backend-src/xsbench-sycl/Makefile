#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
SYCLCXX   ?= clang++
VENDOR    ?= DPCPP
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =
XSBENCH_ARGS ?= -s large -m event -r 10

GPU       = yes
CUDA      = no
CUDA_ARCH = sm_70
HIP       = no
HIP_ARCH  = gfx908
#GCC_TOOLCHAIN = "/auto/software/gcc/x86_64/gcc-9.1.0/"

#===============================================================================
# Program name & source code list
#===============================================================================

program = main
SYCL_TOOLCHAIN_LIB_DIR := $(abspath $(dir $(SYCLCXX))/../lib)

source = Main.cpp io.cpp Simulation.cpp GridInit.cpp XSutils.cpp Materials.cpp

obj = $(source:.cpp=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../xsbench-cuda
LDFLAGS =
ifeq ($(VENDOR),AdaptiveCpp)
else
  CFLAGS += -fsycl --gcc-toolchain=$(GCC_TOOLCHAIN)
  LDFLAGS += -L$(SYCL_TOOLCHAIN_LIB_DIR) -Wl,-rpath,$(SYCL_TOOLCHAIN_LIB_DIR) -lur_loader
endif

ifeq ($(CUDA), yes)
  ifeq ($(VENDOR),AdaptiveCpp)
    CFLAGS += --acpp-targets=generic
  else
    CFLAGS += -fsycl-targets=nvptx64-nvidia-cuda \
              -Xsycl-target-backend --cuda-gpu-arch=$(CUDA_ARCH)
  endif
endif

ifeq ($(HIP), yes)
  ifeq ($(VENDOR),AdaptiveCpp)
    CFLAGS += --acpp-targets=generic
  else
    CFLAGS += -fsycl-targets=amdgcn-amd-amdhsa \
              -Xsycl-target-backend --offload-arch=$(HIP_ARCH)
  endif
endif

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS  += -g -DDEBUG
  LDFLAGS += -g
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

ifeq ($(GPU),yes)
  CFLAGS +=-DUSE_GPU
endif
#===============================================================================
# Targets to Build
#===============================================================================

$(program): $(obj)
	$(SYCLCXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

Main.o: ../xsbench-cuda/Main.cu ../xsbench-cuda/XSbench_header.h
	$(SYCLCXX) -x c++ $(CFLAGS) -c $< -o $@

Simulation.o: Simulation.cpp ../xsbench-cuda/XSbench_header.h
	$(SYCLCXX) $(CFLAGS) -c $< -o $@

io.o: ../xsbench-cuda/io.cu ../xsbench-cuda/XSbench_header.h
	$(SYCLCXX) -x c++ $(CFLAGS) -c $< -o $@

GridInit.o: ../xsbench-cuda/GridInit.cu ../xsbench-cuda/XSbench_header.h
	$(SYCLCXX) -x c++ $(CFLAGS) -c $< -o $@

Materials.o: ../xsbench-cuda/Materials.cu ../xsbench-cuda/XSbench_header.h
	$(SYCLCXX) -x c++ $(CFLAGS) -c $< -o $@

XSutils.o: ../xsbench-cuda/XSutils.cu ../xsbench-cuda/XSbench_header.h
	$(SYCLCXX) -x c++ $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) $(XSBENCH_ARGS)
