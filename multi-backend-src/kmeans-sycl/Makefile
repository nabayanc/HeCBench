#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
SYCLCXX   ?= clang++
VENDOR    ?= DPCPP
LAUNCHER  ?=
KMEANS_ARGS ?= -r -n 5 -m 15 -l 50 -o -i ../data/kmeans/kdd_cup

OPTIMIZE  ?= yes
DEBUG     ?= no

GPU       ?= yes
CUDA      ?= no
CUDA_ARCH ?= sm_70
HIP       ?= no
HIP_ARCH  ?= gfx908
#GCC_TOOLCHAIN = "/auto/software/gcc/x86_64/gcc-9.1.0/"

#===============================================================================
# Program name & source code list
#===============================================================================

program = kmeans-sycl
SYCL_TOOLCHAIN_LIB_DIR := $(abspath $(dir $(SYCLCXX))/../lib)

source = cluster.c getopt.c read_input.c rmse.c kmeans.c

obj = $(source:.c=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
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

all: $(program)

$(program): $(obj)
	$(SYCLCXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.c
	$(SYCLCXX) -x c++ $(CFLAGS) -c $< -o $@

kmeans.o: kmeans.c kmeans.h

cluster.o: cluster.c kmeans.h

getopt.o: getopt.c getopt.h

read_input.o: read_input.c kmeans.h

rmse.o: rmse.c kmeans.h

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) $(KMEANS_ARGS)
