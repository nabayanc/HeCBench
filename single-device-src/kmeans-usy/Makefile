include ../makefile_defs.mk

LAUNCHER ?=
CHARM_SYCL_RTS ?= IRIS
IRIS_ARCHS ?= cuda
USY_RUN_ENV = CHARM_SYCL_RTS=$(CHARM_SYCL_RTS)
ifneq ($(filter IRIS iris,$(strip $(CHARM_SYCL_RTS))),)
USY_RUN_ENV += IRIS_ARCHS=$(IRIS_ARCHS)
endif
KMEANS_ARGS ?= -r -n 5 -m 15 -l 50 -o -i ../data/kmeans/kdd_cup

KMEANS_USY_SRCS := \
  kmeans-usy.cpp

kmeans-usy: $(KMEANS_USY_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(UNISYCL_CXXFLAGS) \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf kmeans-usy

run: kmeans-usy
	$(USY_RUN_ENV) $(LAUNCHER) ./kmeans-usy $(KMEANS_ARGS)
