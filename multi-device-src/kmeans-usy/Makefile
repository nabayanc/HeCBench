include ../makefile_defs.mk

LAUNCHER ?=
USY_RUN_ENV ?= CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda
KMEANS_ARGS ?= -r -n 5 -m 15 -l 50 -o -i ../data/kmeans/kdd_cup
GPUS ?= 1
TASKS_PER_DEV ?= 1

KMEANS_USY_SRCS := \
  kmeans-usy.cpp

kmeans-usy: $(KMEANS_USY_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf kmeans-usy

run: kmeans-usy
	KMEANS_GPUS=$(GPUS) KMEANS_TASKS_PER_DEV=$(TASKS_PER_DEV) $(USY_RUN_ENV) $(LAUNCHER) ./kmeans-usy $(KMEANS_ARGS)
