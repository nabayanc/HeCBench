# 2026-04-26 Milan2 First UniSYCL Smoke Summary

Results directory:

- `/home/nabayanc/BENCHMARKS/HeCBench/multi-device-src/results/20260426_milan2_unisycl_smokes`

Compiler path used:

- `/home/nabayanc/COMPARISON_PAPER/SOURCES/sycl-implementations/sources/milan2/unisycl-src/build/src/cscc/cscc`

## Compile Smoke

- `xsbench-usy-iris`: pass
- `kmeans-usy-iris`: pass
- `hotspot3D-usy-iris`: pass
- `nbody-usy-iris`: pass
- `cwt-usy`: fail

Observed `cwt-usy` blocker:

- current lowering/compile failure in generated CUDA source:
  - `_s_idx_27` undefined in the emitted `.cu`
- this is a compiler/lowering regression guard, not a Milan2 smoke-harness issue

## Runtime Smoke

- `xsbench-usy-iris`
  - `weak_small_2g_t2 / ftf`: fail
  - `weak_small_4g_t4 / ftf`: pass
  - `strong_small_4g_t2 / ftf`: pass
- `kmeans-usy-iris`
  - `weak_small_2g_t2 / ftf`: pass
  - `weak_small_2g_t4 / ftf`: pass
  - `strong_small_2g_t2 / ftf`: pass
  - `weak_medium_2g_t2 / ftf`: pass
- `hotspot3D-usy-iris`
  - `weak_small_2g_t2 / ftf`: pass
  - `weak_small_4g_t4 / ftf`: pass
  - `strong_small_2g_t2 / ftf`: pass
  - `strong_small_4g_t2 / ftf`: pass
- `nbody-usy-iris`
  - `guard_medium_4g_depend`: pass
- `cwt-usy`
  - `guard_small_2g_ftf`: fail because compile failed

## Immediate Interpretation

- `kmeans-usy-iris` is the cleanest positive post-freeze direction so far.
- `hotspot3D-usy-iris` is also a strong candidate: all first smoke cases passed.
- `xsbench-usy-iris` is promising but not yet stable. The `2 GPU / 2 tasks_per_dev / ftf`
  case produced an invalid checksum, while the `4 GPU / 4 tasks_per_dev / ftf` and
  `4 GPU / 2 tasks_per_dev / ftf` cases passed.
- `nbody-usy-iris` remains suitable as a regression/control guard, not as the main
  improvement target in this phase.
- `cwt-usy` is currently blocked by a lowering/compiler issue and should remain a
  guard lane until that bug is resolved.

## Next Promotion Order

1. `kmeans-usy-iris`
2. `hotspot3D-usy-iris`
3. `xsbench-usy-iris` after checksum-stability investigation
4. Keep `nbody-usy-iris` and `cwt-usy` as guards
