include ../makefile_defs.mk

LAUNCHER ?=
USY_RUN_ENV ?= CHARM_SYCL_RTS=IRIS IRIS_ARCHS=cuda
N ?= 4096
B ?= 1
GPUS ?= 1
SWEEP ?= 1
CSV ?= cwt_results.csv

CWT_USY_IRIS_SRCS := \
  cwt.cpp

cwt-usy-iris: $(CWT_USY_IRIS_SRCS)
	$(UNISYCL) \
	$(CXXFLAGS) \
	$(UNISYCL_CXXFLAGS) \
	-std=c++17 \
	$(LDFLAGS) \
	$(UNISYCL_LDFLAGS) \
	-I../cwt-usy \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 \
	-o $@ $^

clean:
	rm -rf cwt-usy-iris cwt_results.csv

run: cwt-usy-iris
	$(USY_RUN_ENV) CWT_BACKEND=CUDA CWT_IMPL="UniSYCL" $(LAUNCHER) ./cwt-usy-iris --mode unisycl --N $(N) --B $(B) --gpus $(GPUS) --sweep $(SWEEP) --csv $(CSV)
