#!/usr/bin/env python3
import csv
import sys
from collections import defaultdict
from pathlib import Path


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pressure_for(benchmark):
    return {
        "xsbench": "replicated read-only data; independent event histories",
        "kmeans": "per-iteration centroid/membership aggregation",
        "hotspot3D": "halo exchange across row slabs every iteration",
        "nbody": "replicated all-particle input for all-to-all force evaluation",
        "cwt": "scale-task balance plus output/reduction copies",
    }.get(benchmark, "-")


def implementation_style_for(row):
    existing = row.get("implementation_style")
    if existing:
        return existing
    if row.get("compiler") == "unisycl" and row.get("runtime") == "cuda":
        return "unisycl_cuda"
    if row.get("compiler") == "unisycl" and row.get("runtime") == "iris":
        return "unisycl_iris"
    return "manual"


def task_graph_shape_for(benchmark):
    return {
        "xsbench": "independent_lookup_chunks",
        "kmeans": "point_assignment_shards_with_global_reduction",
        "hotspot3D": "row_slabs_with_halo_exchange",
        "nbody": "replicated_input_particle_shards",
        "cwt": "scale_range_chunks_with_forward_inverse_phases",
    }.get(benchmark, "-")


def expected_unisycl_iris_benefit(benchmark):
    return {
        "xsbench": "high",
        "cwt": "high",
        "nbody": "moderate",
        "hotspot3D": "conditional",
        "kmeans": "low_initial",
    }.get(benchmark, "-")


def hard_bottleneck_for(benchmark):
    return {
        "xsbench": "read-only data replication and random lookup locality",
        "kmeans": "global centroid reduction and host aggregation",
        "hotspot3D": "per-iteration halo exchange and synchronization",
        "nbody": "all-to-all dependency and full particle replication",
        "cwt": "intermediate CWT materialization and inverse-phase data movement",
    }.get(benchmark, "-")


def observed_behavior(speedup, devices):
    if speedup is None:
        return "no valid metric"
    if devices <= 1:
        return "single-device baseline"
    efficiency = speedup / devices
    if speedup < 0.95:
        return "slower than one GPU"
    if efficiency >= 0.70:
        return "strong scaling"
    if efficiency >= 0.35:
        return "partial scaling"
    return "weak scaling"


def main():
    if len(sys.argv) != 2:
        print("usage: analyze_multi_device_results.py RESULTS_DIR", file=sys.stderr)
        return 2

    results_dir = Path(sys.argv[1])
    runtime_csv = results_dir / "runtime_results.csv"
    scaling_csv = results_dir / "scaling_summary.csv"
    split_csv = results_dir / "split_axis_summary.csv"
    interpretation_csv = results_dir / "split_axis_interpretation.csv"
    best_runtime_csv = results_dir / "multi_device_best_runtime.csv"

    if not runtime_csv.exists():
        print(f"missing runtime results: {runtime_csv}", file=sys.stderr)
        return 1

    with runtime_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))

    baseline = {}
    for row in rows:
        if row.get("status") != "pass":
            continue
        if row.get("devices") != "1":
            continue
        metric = as_float(row.get("metric_value"))
        if metric is None or metric <= 0:
            continue
        key = (
            row["benchmark"],
            row["compiler"],
            row["runtime"],
            row["profile"],
            row["tasks_per_dev"],
            row.get("iris_policy", "-"),
            row.get("repeat_index", "1"),
        )
        baseline[key] = metric

    summary_rows = []
    for row in rows:
        metric = as_float(row.get("metric_value"))
        devices = int(row["devices"])
        key = (
            row["benchmark"],
            row["compiler"],
            row["runtime"],
            row["profile"],
            row["tasks_per_dev"],
            row.get("iris_policy", "-"),
            row.get("repeat_index", "1"),
        )
        base = baseline.get(key)
        speedup = None
        efficiency = None
        if row.get("status") == "pass" and metric and base:
            speedup = base / metric
            efficiency = speedup / devices

        summary = {
            "benchmark": row["benchmark"],
            "compiler": row["compiler"],
            "runtime": row["runtime"],
            "implementation_style": implementation_style_for(row),
            "iris_policy": row.get("iris_policy", "-"),
            "policy_set": row.get("policy_set", "-"),
            "repeat_index": row.get("repeat_index", "1"),
            "warmup_count": row.get("warmup_count", "0"),
            "task_graph_shape": row.get("task_graph_shape") or task_graph_shape_for(row["benchmark"]),
            "profile": row["profile"],
            "devices": row["devices"],
            "tasks_per_dev": row["tasks_per_dev"],
            "tasks_total": row["tasks_total"],
            "status": row["status"],
            "metric_name": row["metric_name"],
            "metric_value_s": row["metric_value"],
            "baseline_1gpu_s": f"{base:.6f}" if base is not None else "-",
            "speedup_vs_1gpu": f"{speedup:.4f}" if speedup is not None else "-",
            "scaling_efficiency": f"{efficiency:.4f}" if efficiency is not None else "-",
            "split_axis": row["split_axis"],
            "work_items_total": row["work_items_total"],
            "work_items_per_task_min": row["work_items_per_task_min"],
            "work_items_per_task_max": row["work_items_per_task_max"],
            "problem_size": row["problem_size"],
            "likely_scaling_pressure": pressure_for(row["benchmark"]),
            "expected_unisycl_iris_benefit": expected_unisycl_iris_benefit(row["benchmark"]),
            "hard_bottleneck": hard_bottleneck_for(row["benchmark"]),
            "observed_behavior": observed_behavior(speedup, devices),
        }
        summary_rows.append(summary)

    scaling_fields = [
        "benchmark",
        "compiler",
        "runtime",
        "implementation_style",
        "iris_policy",
        "policy_set",
        "repeat_index",
        "warmup_count",
        "profile",
        "devices",
        "tasks_per_dev",
        "tasks_total",
        "status",
        "metric_name",
        "metric_value_s",
        "baseline_1gpu_s",
        "speedup_vs_1gpu",
        "scaling_efficiency",
    ]
    with scaling_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scaling_fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({field: row[field] for field in scaling_fields})

    split_fields = [
        "benchmark",
        "compiler",
        "runtime",
        "implementation_style",
        "iris_policy",
        "policy_set",
        "repeat_index",
        "warmup_count",
        "task_graph_shape",
        "profile",
        "devices",
        "tasks_per_dev",
        "tasks_total",
        "status",
        "split_axis",
        "work_items_total",
        "work_items_per_task_min",
        "work_items_per_task_max",
        "speedup_vs_1gpu",
        "scaling_efficiency",
        "likely_scaling_pressure",
        "expected_unisycl_iris_benefit",
        "hard_bottleneck",
        "observed_behavior",
        "problem_size",
    ]
    with split_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=split_fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({field: row[field] for field in split_fields})

    best = {}
    for row in summary_rows:
        speedup = as_float(row["speedup_vs_1gpu"])
        if speedup is None:
            continue
        key = (
            row["benchmark"],
            row["compiler"],
            row["runtime"],
            row["implementation_style"],
            row["profile"],
            row["tasks_per_dev"],
            row["iris_policy"],
            row["repeat_index"],
        )
        if key not in best or speedup > as_float(best[key]["speedup_vs_1gpu"]):
            best[key] = row

    interpretation_fields = [
        "benchmark",
        "compiler",
        "runtime",
        "implementation_style",
        "iris_policy",
        "policy_set",
        "repeat_index",
        "warmup_count",
        "profile",
        "tasks_per_dev",
        "split_axis",
        "task_graph_shape",
        "best_devices",
        "best_speedup_vs_1gpu",
        "best_scaling_efficiency",
        "likely_scaling_pressure",
        "expected_unisycl_iris_benefit",
        "hard_bottleneck",
        "observed_behavior",
        "problem_size",
    ]
    with interpretation_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=interpretation_fields)
        writer.writeheader()
        for key in sorted(best):
            row = best[key]
            writer.writerow(
                {
                    "benchmark": row["benchmark"],
                    "compiler": row["compiler"],
                    "runtime": row["runtime"],
                    "implementation_style": row["implementation_style"],
                    "iris_policy": row["iris_policy"],
                    "policy_set": row["policy_set"],
                    "repeat_index": row["repeat_index"],
                    "warmup_count": row["warmup_count"],
                    "profile": row["profile"],
                    "tasks_per_dev": row["tasks_per_dev"],
                    "split_axis": row["split_axis"],
                    "task_graph_shape": row["task_graph_shape"],
                    "best_devices": row["devices"],
                    "best_speedup_vs_1gpu": row["speedup_vs_1gpu"],
                    "best_scaling_efficiency": row["scaling_efficiency"],
                    "likely_scaling_pressure": row["likely_scaling_pressure"],
                    "expected_unisycl_iris_benefit": row["expected_unisycl_iris_benefit"],
                    "hard_bottleneck": row["hard_bottleneck"],
                    "observed_behavior": row["observed_behavior"],
                    "problem_size": row["problem_size"],
                }
            )

    best_runtime_fields = [
        "benchmark",
        "profile",
        "implementation_style",
        "compiler",
        "runtime",
        "iris_policy",
        "tasks_per_dev",
        "best_devices",
        "best_runtime_s",
        "speedup_vs_1gpu",
        "scaling_efficiency",
        "problem_size",
        "split_axis",
        "observed_behavior",
    ]
    with best_runtime_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=best_runtime_fields)
        writer.writeheader()
        for key in sorted(best):
            row = best[key]
            writer.writerow(
                {
                    "benchmark": row["benchmark"],
                    "profile": row["profile"],
                    "implementation_style": row["implementation_style"],
                    "compiler": row["compiler"],
                    "runtime": row["runtime"],
                    "iris_policy": row["iris_policy"],
                    "tasks_per_dev": row["tasks_per_dev"],
                    "best_devices": row["devices"],
                    "best_runtime_s": row["metric_value_s"],
                    "speedup_vs_1gpu": row["speedup_vs_1gpu"],
                    "scaling_efficiency": row["scaling_efficiency"],
                    "problem_size": row["problem_size"],
                    "split_axis": row["split_axis"],
                    "observed_behavior": row["observed_behavior"],
                }
            )

    by_status = defaultdict(int)
    for row in rows:
        by_status[row.get("status", "-")] += 1

    with (results_dir / "summary.txt").open("a") as f:
        f.write("\nMulti-device analysis summary\n")
        f.write(f"runtime_rows={len(rows)}\n")
        for status, count in sorted(by_status.items()):
            f.write(f"runtime_{status}={count}\n")
        f.write(f"scaling_summary={scaling_csv}\n")
        f.write(f"split_axis_summary={split_csv}\n")
        f.write(f"split_axis_interpretation={interpretation_csv}\n")
        f.write(f"multi_device_best_runtime={best_runtime_csv}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
