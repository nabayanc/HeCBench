include ../makefile_defs.mk

LAUNCHER ?=
CHARM_SYCL_RTS ?= IRIS
IRIS_ARCHS ?= cuda
USY_RUN_ENV = CHARM_SYCL_RTS=$(CHARM_SYCL_RTS)
ifneq ($(filter IRIS iris,$(strip $(CHARM_SYCL_RTS))),)
USY_RUN_ENV += IRIS_ARCHS=$(IRIS_ARCHS)
endif
XSBENCH_ARGS ?= -s large -m event -r 10
GPUS ?= 1
TASKS_PER_DEV ?= 1

XSBENCH_CUDA_DIR := ../xsbench-cuda
XSBENCH_SYCL_DIR := ../xsbench-sycl

XSBENCH_SRCS := \
  Main.cpp \
  io.cpp \
  GridInit.cpp \
  XSutils.cpp \
  Materials.cpp \
  Simulation.cpp

xsbench-usy: $(XSBENCH_SRCS)
	$(UNISYCL) \
  $(CXXFLAGS) \
  $(LDFLAGS) \
  $(UNISYCL_LDFLAGS) \
  -I$(XSBENCH_CUDA_DIR) \
  -I$(UNISYCL_INSTALL_ROOT)/include -O3 \
  -L$(UNISYCL_INSTALL_ROOT)/lib -o $@ $^

clean:
	rm -rf xsbench-usy

run: xsbench-usy
	XSBENCH_USY_TASKS=$$(( $(GPUS) * $(TASKS_PER_DEV) )) $(USY_RUN_ENV) $(LAUNCHER) ./xsbench-usy $(XSBENCH_ARGS)
