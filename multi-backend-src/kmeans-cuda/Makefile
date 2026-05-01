NVCC      ?= /usr/bin/nvcc
OPTIMIZE  ?= yes
DEBUG     ?= no
ARCH      ?= sm_70
LAUNCHER  ?=
KMEANS_ARGS ?= -r -n 5 -m 15 -l 50 -o -i ../data/kmeans/kdd_cup

program = kmeans-cuda

source = cluster.cu getopt.cpp read_input.cpp rmse.cpp kmeans.cpp

obj = cluster.o getopt.o read_input.o rmse.o kmeans.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Xcompiler -Wall -arch=$(ARCH)
LDFLAGS =


# Debug Flags
ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif

# Optimization Flags
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

all: $(program)

$(program): $(obj)
	$(NVCC) $(KERNEL_DIM) $(CFLAGS) $^ -o $@ $(LDFLAGS)

%.o: %.cpp
	$(NVCC) $(CFLAGS) $< -c

cluster.o: cluster.cu kmeans.h
	$(NVCC) $(CFLAGS) cluster.cu -c

kmeans.o: kmeans.cpp kmeans.h getopt.h
	$(NVCC) $(CFLAGS) $< -c -o $@

getopt.o: getopt.cpp getopt.h

read_input.o: read_input.cpp kmeans.h

rmse.o: rmse.cpp kmeans.h

clean:
	rm -f *.o *~ $(program) *.linkinfo

run: $(program)
	$(LAUNCHER) ./$(program) $(KMEANS_ARGS)
