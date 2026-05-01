include ../makefile_defs.mk

LAUNCHER ?=
USY_RUN_ENV ?= UNISYCL_IRIS_WRITEONLY_PTR_KERNELS=none UNISYCL_IRIS_KERNEL_POLICY_MODE=depend UNISYCL_IRIS_H2D_POLICY_MODE=depend UNISYCL_IRIS_D2H_POLICY_MODE=depend CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda
NBODY_ARGS ?= 65536 10
GPUS ?= 1
TASKS_PER_DEV ?= 1

NBODY_USY_IRIS_SRCS := \
  main.cpp \
  GSimulation.cpp

nbody-usy-iris: $(NBODY_USY_IRIS_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I../nbody-usy \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf nbody-usy-iris

run: nbody-usy-iris
	NBODY_GPUS=$${NBODY_GPUS:-$(GPUS)} NBODY_TASKS_PER_DEV=$${NBODY_TASKS_PER_DEV:-$(TASKS_PER_DEV)} $(USY_RUN_ENV) $(LAUNCHER) ./nbody-usy-iris $(NBODY_ARGS)
