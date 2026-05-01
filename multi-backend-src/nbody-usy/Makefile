include ../makefile_defs.mk

LAUNCHER ?=
CHARM_SYCL_RTS ?= IRIS
IRIS_ARCHS ?= cuda
USY_RUN_ENV = CHARM_SYCL_RTS=$(CHARM_SYCL_RTS)
ifneq ($(filter IRIS iris,$(strip $(CHARM_SYCL_RTS))),)
USY_RUN_ENV += IRIS_ARCHS=$(IRIS_ARCHS)
endif
NBODY_ARGS ?= 65536 10
GPUS ?= 1
TASKS_PER_DEV ?= 1

NBODY_USY_SRCS := \
  main.cpp \
  GSimulation.cpp

nbody-usy: $(NBODY_USY_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf nbody-usy

run: nbody-usy
	NBODY_GPUS=$${NBODY_GPUS:-$(GPUS)} NBODY_TASKS_PER_DEV=$${NBODY_TASKS_PER_DEV:-$(TASKS_PER_DEV)} $(USY_RUN_ENV) $(LAUNCHER) ./nbody-usy $(NBODY_ARGS)
