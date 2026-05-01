include ../makefile_defs.mk

XSBENCH_USY_DIR := ../xsbench-usy
XSBENCH_CUDA_DIR := ../xsbench-cuda
NVCC ?= $(shell which nvcc)
CUDA_ARCH ?= sm_70
LAUNCHER ?=
USY_RUN_ENV ?= CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda
XSBENCH_ARGS ?= -s large -m event -r 1
GPUS ?= 1
TASKS_PER_DEV ?= 4

XSBENCH_SRCS := \
  Main.cpp \
  io.cpp \
  GridInit.cpp \
  XSutils.cpp \
  Materials.cpp \
  Simulation.cpp

xsbench-usy-iris: $(XSBENCH_SRCS)
	$(UNISYCL) \
  --cudacxx=$(NVCC) \
  -arch $(CUDA_ARCH) \
  -DXSBENCH_USY_IRIS_FINE_TASKS=1 \
  $(CXXFLAGS) \
  $(LDFLAGS) \
  $(UNISYCL_LDFLAGS) \
  -I$(XSBENCH_USY_DIR) \
  -I$(XSBENCH_CUDA_DIR) \
  -I$(UNISYCL_INSTALL_ROOT)/include -O3 \
  -L$(UNISYCL_INSTALL_ROOT)/lib -o $@ $^

clean:
	rm -rf xsbench-usy-iris

run: xsbench-usy-iris
	XSBENCH_USY_IRIS_DEVICES=$(GPUS) XSBENCH_USY_IRIS_TASKS_PER_DEV=$(TASKS_PER_DEV) $(USY_RUN_ENV) $(LAUNCHER) ./xsbench-usy-iris $(XSBENCH_ARGS)
