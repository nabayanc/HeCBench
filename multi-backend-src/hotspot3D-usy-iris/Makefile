include ../makefile_defs.mk

LAUNCHER ?=
USY_RUN_ENV ?= CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda
HOTSPOT3D_ARGS ?= 512 8 5000 ../data/hotspot3D/power_512x8 ../data/hotspot3D/temp_512x8 output.out
GPUS ?= 1
TASKS_PER_DEV ?= 1

HOTSPOT3D_USY_IRIS_SRCS := \
  3D.cpp \
  ../hotspot3D-usy/3D_helper.cpp

hotspot3D-usy-iris: $(HOTSPOT3D_USY_IRIS_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(UNISYCL_CXXFLAGS) \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I../hotspot3D-usy \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf hotspot3D-usy-iris output.out

run: hotspot3D-usy-iris
	HOTSPOT3D_GPUS=$(GPUS) HOTSPOT3D_TASKS_PER_DEV=$(TASKS_PER_DEV) $(USY_RUN_ENV) $(LAUNCHER) ./hotspot3D-usy-iris $(HOTSPOT3D_ARGS)
