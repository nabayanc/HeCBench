# Milan2 UniSYCL Improvement Campaign

This campaign assumes the `20260426` freeze is immutable. The current coarse
multi-device lane remains the fair baseline. New UniSYCL gains should appear as
an additional `UniSYCL+IRIS task-graph` lane.

## Improvement Directions

### 1. Bridge/runtime overhead reduction

Target:
- reduce avoidable host waits and preserve device residency across IRIS-backed
  task graphs

Smoke tests:
- `xsbench-usy-iris`, small weak, `2 GPU`, `tasks_per_dev=2`, `policy=ftf`
- `kmeans-usy-iris`, small weak, `2 GPU`, `tasks_per_dev=2`, `policy=ftf`
- `hotspot3D-usy-iris`, small weak, `2 GPU`, `tasks_per_dev=2`, `policy=ftf`
- regression guards:
  - `cwt-usy`, small weak, `2 GPU`, `policy=ftf`
  - `nbody-usy-iris`, medium strong, `4 GPU`, `policy=depend`

### 2. XSBench fine-task lane

Target:
- exploit `XSBENCH_USY_IRIS_FINE_TASKS=1` with higher `tasks_per_dev` and stable
  policies

Smoke tests:
- small weak: `2 GPU` `tasks_per_dev=2`, `4 GPU` `tasks_per_dev=4`, `policy=ftf`
- small strong: `4 GPU`, `tasks_per_dev=2`, `policy=ftf`

### 3. Hotspot3D fine-task lane

Target:
- keep the slab-with-halo algorithm but expose more than one task per device

Smoke tests:
- small weak: `2 GPU` `tasks_per_dev=2`, `4 GPU` `tasks_per_dev=4`, `policy=ftf`
- small strong: `2 GPU` `tasks_per_dev=2`, `4 GPU` `tasks_per_dev=2`, `policy=ftf`

### 4. K-means fine-task lane

Target:
- keep the membership-copy algorithm while tuning shard granularity and policy

Smoke tests:
- small weak: `2 GPU` `tasks_per_dev=2`, `2 GPU` `tasks_per_dev=4`, `policy=ftf`
- small strong: `2 GPU`, `tasks_per_dev=2`, `policy=ftf`
- medium weak promotion gate: `2 GPU`, `tasks_per_dev=2`, `policy=ftf`

## Promotion Rules

- A candidate lane is promoted only if it matches or beats the frozen coarse
  UniSYCL+IRIS lane on the same benchmark/profile/GPU point.
- Validation failures or timeouts disqualify the configuration immediately.
- `N-body` and `CWT` stay as regression/control lanes in this phase and are not
  the primary paper-positive targets.

## Execution Entry Point

- Smoke harness: [run_milan2_unisycl_smokes.sh](/home/nabayanc/BENCHMARKS/HeCBench/multi-device-src/run_milan2_unisycl_smokes.sh)
