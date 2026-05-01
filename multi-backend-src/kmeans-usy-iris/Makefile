include ../makefile_defs.mk

LAUNCHER ?=
USY_RUN_ENV ?= CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda
KMEANS_ARGS ?= -r -n 5 -m 15 -l 50 -o -i ../data/kmeans/kdd_cup
GPUS ?= 1
TASKS_PER_DEV ?= 1

KMEANS_USY_IRIS_SRCS := \
  kmeans-usy-iris.cpp

kmeans-usy-iris: $(KMEANS_USY_IRIS_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(UNISYCL_CXXFLAGS) \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I../kmeans-usy \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf kmeans-usy-iris

run: kmeans-usy-iris
	KMEANS_GPUS=$(GPUS) KMEANS_TASKS_PER_DEV=$(TASKS_PER_DEV) $(USY_RUN_ENV) $(LAUNCHER) ./kmeans-usy-iris $(KMEANS_ARGS)
