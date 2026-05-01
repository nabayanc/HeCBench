include ../makefile_defs.mk

LAUNCHER ?=
CHARM_SYCL_RTS ?= IRIS
IRIS_ARCHS ?= cuda
USY_RUN_ENV = CHARM_SYCL_RTS=$(CHARM_SYCL_RTS)
ifneq ($(filter IRIS iris,$(strip $(CHARM_SYCL_RTS))),)
USY_RUN_ENV += IRIS_ARCHS=$(IRIS_ARCHS)
endif
HOTSPOT3D_ARGS ?= 512 8 5000 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out
GPUS ?= 1
TASKS_PER_DEV ?= 1

HOTSPOT3D_USY_SRCS := \
  3D.cpp \
  3D_helper.cpp

hotspot3D-usy: $(HOTSPOT3D_USY_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf hotspot3D-usy output.out

run: hotspot3D-usy
	HOTSPOT3D_GPUS=$(GPUS) HOTSPOT3D_TASKS_PER_DEV=$(TASKS_PER_DEV) $(USY_RUN_ENV) $(LAUNCHER) ./hotspot3D-usy $(HOTSPOT3D_ARGS)
