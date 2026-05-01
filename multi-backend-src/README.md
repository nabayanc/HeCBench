# Multi-Backend Zenith Study

This tree is the Zenith-only study lane for heterogeneous execution across the
local NVIDIA RTX 3090 and AMD RX 6800. It must stay isolated from the frozen
Milan2 studies in `single-device-src/` and `multi-device-src/`.

## Isolation Rules

- Do not write results, logs, or plots outside this directory.
- Do not point setup scripts at Milan2 install prefixes.
- Do not reuse Milan2 result directories.
- Shared benchmark input data may be referenced read-only through `data/`.

## Expected Zenith Install Layout

The default install root for this study is:

`/home/nabayanc/COMPARISON_PAPER/SOURCES/zenith/sycl-implementations`

Expected child directories:

- `dpcpp/`
- `adaptivecpp/`
- `unisycl/`
- `iris/`
- `llvm-19.1.0/`

## Study Stages Encoded Here

- `compile_matrix.csv`: compile lanes for stage-1 and stage-2 bring-up.
- `runtime_matrix.csv`: smoke, small, and medium runtime lanes.
- `compile_baselines.sh`: compile harness for the matrix.
- `run_smoke_matrix.sh`: runtime wrapper that sources Zenith backends.
- `run_smoke_matrix.py`: runtime matrix executor.
- `bootstrap_zenith_layout.sh`: creates the expected external install layout.

## Benchmark Coverage

Benchmarks included:

- `xsbench`
- `kmeans`
- `hotspot3D`
- `nbody`
- `cwt`

Native HIP is available for the first four through the existing `src/*-hip`
benchmarks. `cwt` currently has no native HIP baseline in this repository, so
its AMD coverage starts with the UniSYCL lanes.
