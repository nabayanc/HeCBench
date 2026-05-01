CC        ?= hipcc
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=
N         ?= 8192
B         ?= 1
GPUS      ?= 1
SWEEP     ?= 1
CSV       ?= cwt_results.csv
RUN_ENV   ?=

program = cwt-hip

source = cwt.cu
obj = $(source:.cu=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++14 -Wall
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
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cu
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj) $(CSV)

run: $(program)
	$(RUN_ENV) CWT_BACKEND=HIP CWT_IMPL="HIP" $(LAUNCHER) ./$(program) --mode conventional --N $(N) --B $(B) --gpus $(GPUS) --sweep $(SWEEP) --csv $(CSV)
