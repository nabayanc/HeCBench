#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
NVCC      ?= /usr/bin/nvcc
OPTIMIZE  ?= yes
DEBUG     ?= no
ARCH      ?= sm_70
LAUNCHER  ?=
NBODY_ARGS ?= 65536 10
GPUS ?= 1
TASKS_PER_DEV ?= 1

#===============================================================================
# Program name & source code list
#===============================================================================

program = nbody-cuda

source = main.cu GSimulation.cu

obj = $(source:.cu=.o)

#===============================================================================
# Sets Flags
#===============================================================================

# Standard Flags
CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Xcompiler -Wall -arch=$(ARCH)

# Linker Flags
LDFLAGS = 

# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS  += -g
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

#===============================================================================
# Targets to Build
#===============================================================================

all: $(program)

$(program): $(obj) Makefile
	$(NVCC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cu GSimulationKernels.hpp GSimulation.hpp Particle.hpp type.hpp Makefile
	$(NVCC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	NBODY_GPUS=$(GPUS) NBODY_TASKS_PER_DEV=$(TASKS_PER_DEV) $(LAUNCHER) ./$(program) $(NBODY_ARGS)
