#!/usr/bin/env python3
import csv
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BENCHMARKS = ["xsbench", "kmeans", "hotspot3D", "nbody", "cwt"]
VARIANTS = {
    "cuda": "manual",
    "sycl": "manual",
    "usy": "unisycl",
}

PATTERNS = {
    "explicit_device_refs": re.compile(
        r"\b(cudaSetDevice|cudaGetDeviceCount|get_devices|sycl::device|IRIS_ARCHS|CHARM_SYCL_RTS)\b"
    ),
    "queue_or_stream_refs": re.compile(r"\b(cudaStream|sycl::queue|queues?|streams?)\b"),
    "explicit_copy_refs": re.compile(r"\b(cudaMemcpy|memcpy|copy_rows_|copy_boundary_|iris_task_[hd]2[dh]|q\.memcpy)\b"),
    "explicit_sync_refs": re.compile(r"\b(cudaDeviceSynchronize|cudaStreamSynchronize|\.wait\(|iris_synchronize)\b"),
    "partition_refs": re.compile(
        r"\b(make_shards|make_slabs|make_tasks|Shard|Slab|tasks_per_dev|TASKS_PER_DEV|_GPUS|--gpus|sweep)\b"
    ),
    "policy_refs": re.compile(r"\b(UNISYCL_IRIS_POLICY|roundrobin|ftf|depend|data|iris_[a-z]+)\b"),
}

CLASSIFICATION = {
    "xsbench": {
        "natural_split_axis": "events",
        "task_graph_shape": "independent_lookup_chunks",
        "expected_unisycl_iris_benefit": "high",
        "hard_bottleneck": "read-only data replication and random lookup locality",
        "best_faith_iris_policy_set": "gpu,roundrobin,ftf",
    },
    "kmeans": {
        "natural_split_axis": "points",
        "task_graph_shape": "point_assignment_shards_with_global_reduction",
        "expected_unisycl_iris_benefit": "low_initial",
        "hard_bottleneck": "global centroid reduction and host aggregation",
        "best_faith_iris_policy_set": "gpu,roundrobin,ftf,depend",
    },
    "hotspot3D": {
        "natural_split_axis": "rows_with_halo",
        "task_graph_shape": "row_slabs_with_halo_exchange",
        "expected_unisycl_iris_benefit": "conditional",
        "hard_bottleneck": "per-iteration halo exchange and synchronization",
        "best_faith_iris_policy_set": "gpu,roundrobin,depend,data",
    },
    "nbody": {
        "natural_split_axis": "particles",
        "task_graph_shape": "replicated_input_particle_shards",
        "expected_unisycl_iris_benefit": "moderate",
        "hard_bottleneck": "all-to-all dependency and full particle replication",
        "best_faith_iris_policy_set": "gpu,roundrobin,ftf",
    },
    "cwt": {
        "natural_split_axis": "scales",
        "task_graph_shape": "scale_range_chunks_with_forward_inverse_phases",
        "expected_unisycl_iris_benefit": "high",
        "hard_bottleneck": "intermediate CWT materialization and inverse-phase data movement",
        "best_faith_iris_policy_set": "gpu,roundrobin,ftf,data",
    },
}


def source_files(directory):
    if not directory.exists():
        return []
    exts = {".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".sycl"}
    return [path for path in directory.rglob("*") if path.suffix in exts and path.is_file()]


def count_lines(path):
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return 0, ""
    code = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("//"):
            code.append(line)
    return len(code), "\n".join(code)


def analyze_variant(benchmark, variant):
    directory = ROOT / f"{benchmark}-{variant}"
    files = source_files(directory)
    code_lines = 0
    text_parts = []
    for path in files:
        count, text = count_lines(path)
        code_lines += count
        text_parts.append(text)
    text = "\n".join(text_parts)
    row = {
        "benchmark": benchmark,
        "variant": variant,
        "implementation_style": VARIANTS[variant],
        "source_dir": str(directory),
        "source_files": len(files),
        "code_lines": code_lines,
    }
    for name, pattern in PATTERNS.items():
        row[name] = len(pattern.findall(text))
    row.update(CLASSIFICATION[benchmark])
    return row


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if len(sys.argv) > 2:
        print("usage: analyze_programming_burden.py [RESULTS_DIR]", file=sys.stderr)
        return 2
    results_dir = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / "results" / "problem_space_static"
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for benchmark in BENCHMARKS:
        for variant in VARIANTS:
            rows.append(analyze_variant(benchmark, variant))

    burden_fields = [
        "benchmark",
        "variant",
        "implementation_style",
        "source_dir",
        "source_files",
        "code_lines",
        "explicit_device_refs",
        "queue_or_stream_refs",
        "explicit_copy_refs",
        "explicit_sync_refs",
        "partition_refs",
        "policy_refs",
        "natural_split_axis",
        "task_graph_shape",
        "expected_unisycl_iris_benefit",
        "hard_bottleneck",
        "best_faith_iris_policy_set",
    ]
    write_csv(results_dir / "programming_burden.csv", rows, burden_fields)

    matrix_rows = []
    for benchmark in BENCHMARKS:
        row = {"benchmark": benchmark}
        row.update(CLASSIFICATION[benchmark])
        matrix_rows.append(row)

    matrix_fields = [
        "benchmark",
        "natural_split_axis",
        "task_graph_shape",
        "expected_unisycl_iris_benefit",
        "hard_bottleneck",
        "best_faith_iris_policy_set",
    ]
    write_csv(results_dir / "benchmark_study_matrix.csv", matrix_rows, matrix_fields)

    with (results_dir / "problem_space_summary.txt").open("w") as f:
        f.write("Multi-device problem-space static study\n")
        f.write(f"results_dir={results_dir}\n")
        f.write("interpretation=counts are heuristic source-code indicators, not exact manual effort measurements\n")
        f.write(f"programming_burden={results_dir / 'programming_burden.csv'}\n")
        f.write(f"benchmark_study_matrix={results_dir / 'benchmark_study_matrix.csv'}\n")

    print(results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
