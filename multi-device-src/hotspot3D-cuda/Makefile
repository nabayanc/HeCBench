#===============================================================================
# User Options
#===============================================================================

# Compiler can be set below, or via environment variable
NVCC      ?= /usr/bin/nvcc
OPTIMIZE  ?= yes
DEBUG     ?= no
ARCH      ?= sm_70
LAUNCHER  ?=
HOTSPOT3D_ARGS ?= 512 8 5000 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out
GPUS ?= 1
TASKS_PER_DEV ?= 1

#===============================================================================
# Program name & source code list
#===============================================================================

program = hotspot3D-cuda

source = 3D.cu 3D_helper.cu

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

%.o: %.cu Makefile
	$(NVCC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj) output.out

run: $(program)
	HOTSPOT3D_GPUS=$(GPUS) HOTSPOT3D_TASKS_PER_DEV=$(TASKS_PER_DEV) $(LAUNCHER) ./$(program) $(HOTSPOT3D_ARGS)
