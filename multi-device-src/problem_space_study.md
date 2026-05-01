# Multi-Device Problem-Space Study

This section frames the multi-device evaluation around a realistic programmer task: start from a single-device benchmark and scale it to multiple devices without rewriting the algorithm from scratch.

The central question is not whether UniSYCL+IRIS magically makes every benchmark faster. The useful question is where it reduces the amount of device-management code while preserving enough task structure for IRIS policies to make good scheduling choices.

## Evaluation Boundary

The manual baselines use explicit CUDA or SYCL device enumeration, queues or streams, partitioning, copies, and synchronization. These implementations represent direct hand-lifted ports, not heavily optimized distributed algorithms.

The UniSYCL CUDA path evaluates UniSYCL code generation and runtime behavior without IRIS scheduling. It should be treated as a control path.

The UniSYCL+IRIS path evaluates whether an abstract UniSYCL queue backed by IRIS can simplify dispatch and scheduling. The active installations are:

- UniSYCL: `/home/nabayanc/COMPARISON_PAPER/SOURCES/sycl-implementations/milan2/unisycl`
- IRIS: `/home/nabayanc/COMPARISON_PAPER/SOURCES/sycl-implementations/milan2/iris`

The corresponding source trees are:

- UniSYCL source: `/home/nabayanc/COMPARISON_PAPER/SOURCES/sycl-implementations/sources/milan2/unisycl-src`
- IRIS source: `/home/nabayanc/COMPARISON_PAPER/SOURCES/sycl-implementations/sources/milan2/build-iris/iris-src`

## Capability Boundary

UniSYCL+IRIS can centralize device selection and scheduling policy. The UniSYCL IRIS bridge selects policies through `UNISYCL_IRIS_POLICY`, with supported values including `gpu`, `roundrobin`, `ftf`, `depend`, `data`, `random`, `sdq`, and `cpu`.

The important limitation is that the runtime cannot infer a high-quality decomposition from a monolithic kernel. The programmer must still expose useful tasks, such as event chunks, scale chunks, point shards, row slabs, or particle shards. IRIS can schedule and orchestrate submitted tasks, but task graph construction remains a developer responsibility.

## Benchmark Classification

| Benchmark | Natural split axis | Expected UniSYCL+IRIS benefit | Main bottleneck |
| --- | --- | --- | --- |
| XSBench | Independent lookup/event chunks | High | Read-only data replication and random lookup locality |
| CWT | Scale ranges | High | Intermediate CWT materialization and inverse-phase data movement |
| N-body | Output particle shards | Moderate | All-to-all force dependency and full particle replication |
| Hotspot3D | Row slabs with halo exchange | Conditional | Per-iteration halo exchange and synchronization |
| K-means | Point shards | Low initial | Global centroid reduction and host aggregation |

## Best-Faith Implementation Rule

For each benchmark, the UniSYCL+IRIS implementation should preserve the core single-device kernels where possible and expose the smallest useful task graph:

- XSBench: one task per lookup chunk.
- CWT: one task per scale range, with forward and inverse phases separated.
- N-body: one task per output-particle shard per time step.
- Hotspot3D: one task per row slab/tile per iteration, with explicit halo dependencies.
- K-means: one assignment task per point shard plus a clear reduction phase.

This makes the comparison fair: manual baselines pay explicit programming cost for devices, queues, copies, and synchronization; UniSYCL+IRIS still requires task exposure, but should reduce explicit device mapping and policy wiring.

## Required Artifacts

The study should produce:

- `runtime_results.csv`: raw runtimes with `implementation_style`, `task_graph_shape`, device count, task count, policy, and problem size.
- `scaling_summary.csv`: speedup and scaling efficiency.
- `split_axis_summary.csv`: scaling behavior annotated with split axis and expected bottleneck.
- `split_axis_interpretation.csv`: best device count and interpretation per benchmark/compiler/profile.
- `programming_burden.csv`: static source-code indicators for explicit device, queue/stream, copy, synchronization, partition, and policy code.
- `benchmark_study_matrix.csv`: benchmark-level classification used to interpret the results.

These artifacts allow the manuscript to separate algorithmic split-axis limitations from manual programming burden, UniSYCL overhead, and IRIS scheduling effects.
