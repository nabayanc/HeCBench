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


def load_rows(results_dir, style):
    runtime_csv = Path(results_dir) / "runtime_results.csv"
    with runtime_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        if row.get("benchmark") != "xsbench":
            continue
        if row.get("compiler") != "unisycl" or row.get("runtime") != "iris":
            continue
        if row.get("status") != "pass":
            continue
        metric = as_float(row.get("metric_value"))
        if metric is None or metric <= 0:
            continue
        row = dict(row)
        row["metric_float"] = metric
        row["comparison_style"] = style
        out.append(row)
    return out


def best_by_profile_device(rows):
    best = {}
    for row in rows:
        key = (row["profile"], row["devices"])
        if key not in best or row["metric_float"] < best[key]["metric_float"]:
            best[key] = row
    return best


def best_one_gpu_by_profile(rows):
    best = {}
    for row in rows:
        if row["devices"] != "1":
            continue
        key = row["profile"]
        if key not in best or row["metric_float"] < best[key]["metric_float"]:
            best[key] = row
    return best


def main():
    if len(sys.argv) != 4:
        print(
            "usage: compare_xsbench_iris_taskgraphs.py COARSE_RESULTS_DIR FINE_RESULTS_DIR OUT_CSV",
            file=sys.stderr,
        )
        return 2

    coarse_rows = load_rows(sys.argv[1], "coarse")
    fine_rows = load_rows(sys.argv[2], "fine")
    out_csv = Path(sys.argv[3])
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    coarse_best = best_by_profile_device(coarse_rows)
    fine_best = best_by_profile_device(fine_rows)
    coarse_base = best_one_gpu_by_profile(coarse_rows)
    fine_base = best_one_gpu_by_profile(fine_rows)

    fields = [
        "profile",
        "devices",
        "coarse_policy",
        "coarse_tasks_per_dev",
        "coarse_runtime_s",
        "coarse_speedup_vs_best_1gpu",
        "fine_policy",
        "fine_tasks_per_dev",
        "fine_runtime_s",
        "fine_speedup_vs_best_1gpu",
        "fine_vs_coarse_runtime_ratio",
        "fine_runtime_delta_pct",
    ]
    profiles = sorted({row["profile"] for row in coarse_rows + fine_rows})
    devices = sorted({row["devices"] for row in coarse_rows + fine_rows}, key=int)

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for profile in profiles:
            for dev in devices:
                coarse = coarse_best.get((profile, dev))
                fine = fine_best.get((profile, dev))
                coarse_1gpu = coarse_base.get(profile)
                fine_1gpu = fine_base.get(profile)
                coarse_speedup = (
                    coarse_1gpu["metric_float"] / coarse["metric_float"]
                    if coarse and coarse_1gpu
                    else None
                )
                fine_speedup = (
                    fine_1gpu["metric_float"] / fine["metric_float"]
                    if fine and fine_1gpu
                    else None
                )
                ratio = (
                    fine["metric_float"] / coarse["metric_float"]
                    if fine and coarse
                    else None
                )
                delta = ((ratio - 1.0) * 100.0) if ratio is not None else None
                writer.writerow(
                    {
                        "profile": profile,
                        "devices": dev,
                        "coarse_policy": coarse.get("iris_policy", "-") if coarse else "-",
                        "coarse_tasks_per_dev": coarse.get("tasks_per_dev", "-") if coarse else "-",
                        "coarse_runtime_s": f"{coarse['metric_float']:.6f}" if coarse else "-",
                        "coarse_speedup_vs_best_1gpu": f"{coarse_speedup:.4f}" if coarse_speedup else "-",
                        "fine_policy": fine.get("iris_policy", "-") if fine else "-",
                        "fine_tasks_per_dev": fine.get("tasks_per_dev", "-") if fine else "-",
                        "fine_runtime_s": f"{fine['metric_float']:.6f}" if fine else "-",
                        "fine_speedup_vs_best_1gpu": f"{fine_speedup:.4f}" if fine_speedup else "-",
                        "fine_vs_coarse_runtime_ratio": f"{ratio:.4f}" if ratio else "-",
                        "fine_runtime_delta_pct": f"{delta:.2f}" if delta is not None else "-",
                    }
                )

    print(out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
