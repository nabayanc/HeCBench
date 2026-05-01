#!/usr/bin/env python3
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt(value, digits=6):
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def group_key(row):
    return (
        row["benchmark"],
        row["compiler"],
        row["runtime"],
        row["profile"],
        row["devices"],
        row["tasks_per_dev"],
        row.get("implementation_style", "-"),
        row.get("task_graph_shape", "-"),
        row.get("iris_policy", "-"),
        row.get("scaling_mode", "-"),
        row.get("weak_scale_factor", "-"),
        row.get("work_items_total", "-"),
        row.get("work_items_per_gpu_nominal", "-"),
        row.get("problem_size", "-"),
        row.get("split_axis", "-"),
    )


def main():
    if len(sys.argv) != 2:
        print("usage: analyze_weak_scaling_means.py RUNTIME_RESULTS_DIR", file=sys.stderr)
        return 2

    results_dir = Path(sys.argv[1])
    runtime_csv = results_dir / "runtime_results.csv"
    means_csv = results_dir / "weak_scaling_means.csv"
    summary_csv = results_dir / "weak_scaling_mean_summary.csv"
    if not runtime_csv.exists():
        print(f"missing runtime results: {runtime_csv}", file=sys.stderr)
        return 1

    with runtime_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"empty runtime results: {runtime_csv}", file=sys.stderr)
        return 1

    grouped = defaultdict(list)
    for row in rows:
        grouped[group_key(row)].append(row)

    out_rows = []
    baseline_wall = {}
    baseline_metric = {}
    for key, group in grouped.items():
        pass_rows = [r for r in group if r.get("status") == "pass"]
        wall_values = [as_float(r.get("wall_seconds")) for r in pass_rows]
        wall_values = [v for v in wall_values if v is not None]
        metric_values = [as_float(r.get("metric_value")) for r in pass_rows]
        metric_values = [v for v in metric_values if v is not None]

        mean_wall = statistics.mean(wall_values) if wall_values else None
        std_wall = statistics.stdev(wall_values) if len(wall_values) >= 2 else 0.0 if wall_values else None
        mean_metric = statistics.mean(metric_values) if metric_values else None
        std_metric = statistics.stdev(metric_values) if len(metric_values) >= 2 else 0.0 if metric_values else None

        rep = dict(group[0])
        rep["repeat_count_total"] = str(len(group))
        rep["repeat_count_pass"] = str(len(pass_rows))
        rep["wall_seconds_mean"] = fmt(mean_wall)
        rep["wall_seconds_stddev"] = fmt(std_wall)
        rep["metric_value_mean"] = fmt(mean_metric, digits=4)
        rep["metric_value_stddev"] = fmt(std_metric, digits=4)
        out_rows.append(rep)

        baseline_key = (
            rep["benchmark"],
            rep["compiler"],
            rep["runtime"],
            rep["profile"],
            rep["tasks_per_dev"],
            rep.get("implementation_style", "-"),
            rep.get("task_graph_shape", "-"),
            rep.get("iris_policy", "-"),
        )
        if rep["devices"] == "1":
            if mean_wall is not None:
                baseline_wall[baseline_key] = mean_wall
            if mean_metric is not None:
                baseline_metric[baseline_key] = mean_metric

    summary_rows = []
    for row in out_rows:
        baseline_key = (
            row["benchmark"],
            row["compiler"],
            row["runtime"],
            row["profile"],
            row["tasks_per_dev"],
            row.get("implementation_style", "-"),
            row.get("task_graph_shape", "-"),
            row.get("iris_policy", "-"),
        )
        mean_wall = as_float(row["wall_seconds_mean"])
        mean_metric = as_float(row["metric_value_mean"])
        weak_scale_factor = as_float(row.get("weak_scale_factor"))
        base_wall = baseline_wall.get(baseline_key)
        base_metric = baseline_metric.get(baseline_key)

        row["baseline_wall_1gpu_mean"] = fmt(base_wall)
        row["baseline_metric_1gpu_mean"] = fmt(base_metric, digits=4)
        row["wall_runtime_ratio_vs_1gpu"] = "-"
        row["wall_throughput_speedup"] = "-"
        row["wall_weak_efficiency"] = "-"
        row["metric_runtime_ratio_vs_1gpu"] = "-"
        row["metric_throughput_speedup"] = "-"
        row["metric_weak_efficiency"] = "-"

        if mean_wall and base_wall and weak_scale_factor:
            row["wall_runtime_ratio_vs_1gpu"] = fmt(mean_wall / base_wall, digits=4)
            row["wall_throughput_speedup"] = fmt((weak_scale_factor * base_wall) / mean_wall, digits=4)
            row["wall_weak_efficiency"] = fmt(base_wall / mean_wall, digits=4)
        if mean_metric and base_metric and weak_scale_factor:
            row["metric_runtime_ratio_vs_1gpu"] = fmt(mean_metric / base_metric, digits=4)
            row["metric_throughput_speedup"] = fmt((weak_scale_factor * base_metric) / mean_metric, digits=4)
            row["metric_weak_efficiency"] = fmt(base_metric / mean_metric, digits=4)

        summary_rows.append(row)

    means_fields = list(rows[0].keys()) + [
        "repeat_count_total",
        "repeat_count_pass",
        "wall_seconds_mean",
        "wall_seconds_stddev",
        "metric_value_mean",
        "metric_value_stddev",
    ]
    with means_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=means_fields)
        writer.writeheader()
        for row in sorted(
            out_rows,
            key=lambda r: (
                r["benchmark"],
                r["compiler"],
                r["runtime"],
                r["profile"],
                int(r["devices"]),
                int(r["tasks_per_dev"]),
                r.get("iris_policy", "-"),
            ),
        ):
            writer.writerow({field: row.get(field, "-") for field in means_fields})

    summary_fields = means_fields + [
        "baseline_wall_1gpu_mean",
        "baseline_metric_1gpu_mean",
        "wall_runtime_ratio_vs_1gpu",
        "wall_throughput_speedup",
        "wall_weak_efficiency",
        "metric_runtime_ratio_vs_1gpu",
        "metric_throughput_speedup",
        "metric_weak_efficiency",
    ]
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for row in sorted(
            summary_rows,
            key=lambda r: (
                r["benchmark"],
                r["compiler"],
                r["runtime"],
                r["profile"],
                int(r["devices"]),
                int(r["tasks_per_dev"]),
                r.get("iris_policy", "-"),
            ),
        ):
            writer.writerow({field: row.get(field, "-") for field in summary_fields})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
