include ../makefile_defs.mk

LAUNCHER ?=
CHARM_SYCL_RTS ?= IRIS
IRIS_ARCHS ?= cuda
USY_RUN_ENV = CHARM_SYCL_RTS=$(CHARM_SYCL_RTS)
ifneq ($(filter IRIS iris,$(strip $(CHARM_SYCL_RTS))),)
USY_RUN_ENV += IRIS_ARCHS=$(IRIS_ARCHS)
endif
N ?= 8192
B ?= 1
GPUS ?= 1
SWEEP ?= 1
CSV ?= cwt_results.csv

CWT_USY_SRCS := \
  cwt.cpp

cwt-usy: $(CWT_USY_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(UNISYCL_CXXFLAGS) \
	-std=c++17 \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf cwt-usy cwt_results.csv

run: cwt-usy
	$(USY_RUN_ENV) CWT_BACKEND=CUDA CWT_IMPL="UniSYCL" $(LAUNCHER) ./cwt-usy --mode unisycl --N $(N) --B $(B) --gpus $(GPUS) --sweep $(SWEEP) --csv $(CSV)
