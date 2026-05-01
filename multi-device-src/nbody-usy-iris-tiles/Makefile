include ../makefile_defs.mk

LAUNCHER ?=
USY_RUN_ENV ?= CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda
NBODY_ARGS ?= 65536 10
GPUS ?= 1
TASKS_PER_DEV ?= 1
TILE_MULTIPLIER ?= 4

NBODY_USY_IRIS_TILES_SRCS := \
  main.cpp \
  GSimulation.cpp

nbody-usy-iris-tiles: $(NBODY_USY_IRIS_TILES_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I../nbody-usy \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf nbody-usy-iris-tiles

run: nbody-usy-iris-tiles
	NBODY_GPUS=$${NBODY_GPUS:-$(GPUS)} NBODY_TASKS_PER_DEV=$${NBODY_TASKS_PER_DEV:-$(TASKS_PER_DEV)} NBODY_TILE_MULTIPLIER=$${NBODY_TILE_MULTIPLIER:-$(TILE_MULTIPLIER)} $(USY_RUN_ENV) $(LAUNCHER) ./nbody-usy-iris-tiles $(NBODY_ARGS)
