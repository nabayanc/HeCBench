NVCC      ?= /usr/bin/nvcc
OPTIMIZE  ?= yes
DEBUG     ?= no
ARCH      ?= sm_70
LAUNCHER  ?=
N         ?= 8192
B         ?= 1
GPUS      ?= 1
SWEEP     ?= 1
CSV       ?= cwt_results.csv
RUN_ENV   ?=

program = cwt-cuda

source = cwt.cu
obj = $(source:.cu=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Xcompiler -Wall -arch=$(ARCH)
LDFLAGS =

ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS += -g
endif

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

all: $(program)

$(program): $(obj)
	$(NVCC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cu
	$(NVCC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj) $(CSV)

run: $(program)
	$(RUN_ENV) CWT_BACKEND=CUDA CWT_IMPL="CUDA" $(LAUNCHER) ./$(program) --mode conventional --N $(N) --B $(B) --gpus $(GPUS) --sweep $(SWEEP) --csv $(CSV)
