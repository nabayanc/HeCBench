# UniSYCL+IRIS Policy Inventory

This note records the scheduler policies relevant to the HeCBench multi-device
experiments. It is an experiment artifact, not a runtime source change.

## IRIS Runtime Policies

The IRIS runtime source includes these policy implementations:

- `default`
- `cpu`
- `gpu`
- `roundrobin`
- `depend`
- `data`
- `profile`
- `random`
- `sdq`
- `ftf`
- `block_cycle`
- `julia_policy`

The public constants are declared in
`include/iris/iris_runtime.h` under the IRIS source tree.

## Policies Exposed Through UniSYCL

The UniSYCL IRIS bridge currently maps `UNISYCL_IRIS_POLICY` in
`lib/sycl/charm-sycl-runtime/src/iris/platform.rs` to these values:

- `gpu`
- `roundrobin`
- `ftf`
- `depend`
- `data`
- `random`
- `sdq`
- `cpu`

If `UNISYCL_IRIS_POLICY` is unset, the bridge uses `gpu`.

## Experiment Scope

The main complete policy sweep is:

- `gpu`
- `roundrobin`
- `ftf`
- `depend`
- `data`
- `random`
- `sdq`

`cpu` is a control policy and is not part of the GPU scaling comparison.
`profile`, `block_cycle`, `julia_policy`, and custom IRIS policies are not
included until the UniSYCL bridge exposes a stable way to select them.
