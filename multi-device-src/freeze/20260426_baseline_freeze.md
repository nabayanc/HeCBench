# 2026-04-26 Milan2 / Paper-Facing Freeze

This freeze marks the last paper-facing state before the Milan2 UniSYCL
improvement campaign begins. The current coarse multi-device comparison remains
the immutable baseline. All new UniSYCL work after this point must land in new
dated result directories and, when paper-worthy, appear as an additional
`UniSYCL+IRIS task-graph` lane rather than silently replacing the frozen lane.

## Freeze Refs

- HeCBench branch ref: `paper-freeze-20260426`
- HeCBench working branch after freeze: `milan2-unisycl-improvements-20260426`
- Paper branch ref: `paper-freeze-20260426`
- UniSYCL source branch refs:
  - `paper-freeze-20260426`
  - `milan2-unisycl-improvements-20260426`

## Paper Artifact Hashes

- `main.pdf`
  - path: `/home/nabayanc/PAPERS/ICPP-SyclBench/main.pdf`
  - sha256: `3deb5ee2dc9be97392f677f1d7bf792fa6f9b45a8e00acaa4f78e2e587f70920`
- `main.tex`
  - path: `/home/nabayanc/PAPERS/ICPP-SyclBench/main.tex`
  - sha256: `2499cf52c5ff7fc290fe97af33b4f089040569fdcf9ca7242d88ad7e8d5862bc`
- `sections/evaluation.tex`
  - path: `/home/nabayanc/PAPERS/ICPP-SyclBench/sections/evaluation.tex`
  - sha256: `1ddfa2994646a72ed67ff14a9b6084c5868af06904914174620f6681a0481dc9`

## Frozen Paper-Facing Result Directories

- Milan2 strong multi-device refresh
  - path: `/home/nabayanc/BENCHMARKS/HeCBench/multi-device-src/results/20260425_multidevice_recovery_v3_strong_nbody_refresh`
  - `runtime_results.csv` sha256: `26e4496b69ff4cd039e8eb0e1c00f0e8a5d653d0b23caa1e4eb50e0150cf698d`
- Milan2 weak multi-device refresh
  - path: `/home/nabayanc/BENCHMARKS/HeCBench/multi-device-src/results/20260425_multidevice_recovery_v3_weak_nbody_refresh`
  - `runtime_results.csv` sha256: `408213118ab1d4a8fc02ffd6da7b65bbb64dcd9f8b98ca94f0b62e6a8ae2eece`
- Zenith mixed-backend small cleaned set
  - path: `/home/nabayanc/BENCHMARKS/HeCBench/multi-backend-src/results/20260424_zenith_multibackend_small_cleaned`
  - `runtime_results.csv` sha256: `e95eec6ae27ddf03709177117d6940b8df371fbb7e51ca8210e002e4ccb16336`
- Zenith mixed-backend medium cleaned set
  - path: `/home/nabayanc/BENCHMARKS/HeCBench/multi-backend-src/results/20260424_zenith_multibackend_medium_cleaned`
  - `runtime_results.csv` sha256: `4d6ea03931c3ab5d5fbb05277d4e2609feb60b77b030030e98dd028e72e9cd64`

## Dirty Working-State Snapshot

The freeze is not a clean-commit snapshot. The current paper-facing state
depends on dirty working trees and must be preserved exactly as-is.

### HeCBench

Current modified/untracked paths at freeze time:

```text
M .gitignore
M multi-device-src/nbody-usy-iris-tiles/Makefile
M multi-device-src/nbody-usy-iris/Makefile
M multi-device-src/nbody-usy/GSimulation.cpp
M multi-device-src/nbody-usy/Makefile
M multi-device-src/plot_multi_device.py
M multi-device-src/plot_weak_scaling_results.py
?? multi-backend-src/
?? multi-device-src/nbody-usy/nbody-usy-buildcscc
?? multi-device-src/plot_copy_excluded_exploratory.py
```

### UniSYCL Source

Current modified paths at freeze time:

```text
M lib/sycl/charm-sycl-runtime/src/iris/event.rs
M lib/sycl/charm-sycl-runtime/src/iris/iris_loader.rs
M lib/sycl/charm-sycl-runtime/src/iris/task.rs
```

## Freeze Rules

- Do not overwrite the frozen result directories above.
- Do not replace the current paper-facing coarse UniSYCL+IRIS lane in-place.
- New Milan2 work must emit into new dated result directories.
- New paper claims from Milan2 must be attributed either to:
  - bridge/runtime improvements, or
  - the new `UniSYCL+IRIS task-graph` lane.
