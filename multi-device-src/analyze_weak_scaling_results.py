#!/usr/bin/env python3
import csv
import sys
from pathlib import Path


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def main():
    if len(sys.argv) != 2:
        print("usage: analyze_weak_scaling_results.py RESULTS_DIR", file=sys.stderr)
        return 2

    results_dir = Path(sys.argv[1])
    runtime_csv = results_dir / "runtime_results.csv"
    summary_csv = results_dir / "weak_scaling_summary.csv"
    best_csv = results_dir / "weak_scaling_best_runtime.csv"
    if not runtime_csv.exists():
        print(f"missing runtime results: {runtime_csv}", file=sys.stderr)
        return 1

    with runtime_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))

    baselines = {}
    for row in rows:
        if row.get("status") != "pass" or row.get("devices") != "1":
            continue
        metric = as_float(row.get("metric_value"))
        if not metric or metric <= 0:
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
        baselines[key] = metric

    out_rows = []
    for row in rows:
        metric = as_float(row.get("metric_value"))
        work_factor = as_float(row.get("weak_scale_factor"))
        key = (
            row["benchmark"],
            row["compiler"],
            row["runtime"],
            row["profile"],
            row["tasks_per_dev"],
            row.get("iris_policy", "-"),
            row.get("repeat_index", "1"),
        )
        base = baselines.get(key)
        runtime_ratio = None
        throughput_speedup = None
        weak_efficiency = None
        if row.get("status") == "pass" and metric and base and work_factor:
            runtime_ratio = metric / base
            throughput_speedup = work_factor * base / metric
            weak_efficiency = base / metric
        out = dict(row)
        out["baseline_1gpu_s"] = f"{base:.6f}" if base else "-"
        out["runtime_ratio_vs_1gpu"] = f"{runtime_ratio:.4f}" if runtime_ratio else "-"
        out["throughput_speedup"] = f"{throughput_speedup:.4f}" if throughput_speedup else "-"
        out["weak_efficiency"] = f"{weak_efficiency:.4f}" if weak_efficiency else "-"
        out_rows.append(out)

    fields = list(rows[0].keys()) + [
        "baseline_1gpu_s",
        "runtime_ratio_vs_1gpu",
        "throughput_speedup",
        "weak_efficiency",
    ]
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)

    best = {}
    for row in out_rows:
        metric = as_float(row.get("metric_value"))
        if row.get("status") != "pass" or metric is None:
            continue
        key = (
            row["benchmark"],
            row["compiler"],
            row["runtime"],
            row["profile"],
            row["devices"],
        )
        if key not in best or metric < as_float(best[key]["metric_value"]):
            best[key] = row

    best_fields = [
        "benchmark",
        "profile",
        "compiler",
        "runtime",
        "devices",
        "tasks_per_dev",
        "iris_policy",
        "metric_value",
        "metric_units",
        "weak_scale_factor",
        "runtime_ratio_vs_1gpu",
        "throughput_speedup",
        "weak_efficiency",
        "problem_size",
    ]
    with best_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=best_fields)
        writer.writeheader()
        for key in sorted(best):
            row = best[key]
            writer.writerow({field: row.get(field, "-") for field in best_fields})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
