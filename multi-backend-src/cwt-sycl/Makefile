SYCLCXX   ?= clang++
VENDOR    ?= DPCPP
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=
CUDA      ?= no
CUDA_ARCH ?= sm_70
N         ?= 8192
B         ?= 1
GPUS      ?= 1
SWEEP     ?= 1
CSV       ?= cwt_results.csv
RUN_ENV   ?=

program = cwt-sycl
SYCL_TOOLCHAIN_LIB_DIR := $(abspath $(dir $(SYCLCXX))/../lib)

source = cwt.cpp

obj = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -fsycl -ldl -fPIC
LDFLAGS =

ifeq ($(VENDOR),AdaptiveCpp)
  CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -ldl -fPIC
else
  LDFLAGS += -L$(SYCL_TOOLCHAIN_LIB_DIR) -Wl,-rpath,$(SYCL_TOOLCHAIN_LIB_DIR) -lur_loader
endif

ifeq ($(CUDA), yes)
  ifeq ($(VENDOR),AdaptiveCpp)
    CFLAGS += --acpp-targets=generic
  else
    CFLAGS += -fsycl-targets=nvptx64-nvidia-cuda \
              -Xsycl-target-backend --cuda-gpu-arch=$(CUDA_ARCH)
  endif
endif

ifeq ($(HIP), yes)
  ifeq ($(VENDOR),AdaptiveCpp)
    CFLAGS += --acpp-targets=generic
  else
    CFLAGS += -fsycl-targets=amdgcn-amd-amdhsa \
              -Xsycl-target-backend --offload-arch=$(HIP_ARCH)
  endif
endif

ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
  LDFLAGS += -g
endif

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

all: $(program)

$(program): $(obj)
	$(SYCLCXX) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp
	$(SYCLCXX) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj) cwt_results.csv

run: $(program)
	$(RUN_ENV) CWT_BACKEND=CUDA CWT_IMPL="$(VENDOR) (CUDA)" $(LAUNCHER) ./$(program) --mode conventional --N $(N) --B $(B) --gpus $(GPUS) --sweep $(SWEEP) --csv $(CSV)
