#!/usr/bin/env python3
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path


DEFAULT_FIELDS = [
    "benchmark",
    "compiler",
    "runtime",
    "profile",
    "devices",
    "tasks_per_dev",
    "tasks_total",
    "implementation_style",
    "task_graph_shape",
    "iris_policy",
    "label",
    "status",
    "wall_seconds",
    "metric_name",
    "metric_value",
    "metric_units",
    "check_name",
    "check_value",
    "scaling_mode",
    "weak_scale_factor",
    "work_items_total",
    "work_items_per_gpu_nominal",
    "work_items_per_task_min",
    "work_items_per_task_max",
    "problem_size",
    "split_axis",
    "log_path",
    "binary_path",
    "repeat_index",
    "warmup_count",
    "measured_runs",
]


def merged_fieldnames(rows):
    seen = set(DEFAULT_FIELDS)
    fields = list(DEFAULT_FIELDS)
    for extra in ("source_results_dir", "failure_category"):
        if extra not in seen:
            fields.append(extra)
            seen.add(extra)
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    return fields


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_log(path):
    if not path:
        return ""
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def infer_timeout_seconds(result_dir, row):
    name = result_dir.name.lower()
    benchmark = row.get("benchmark", "").lower()
    if "kmeans" in name or benchmark == "kmeans":
        return 3600.0
    if "hotspot3d" in name or benchmark == "hotspot3d":
        return 1800.0
    return 900.0


def classify_failure(result_dir, row):
    status = row.get("status", "")
    if status == "pass":
        return "pass"

    if status == "fail_check":
        check = row.get("check_name", "")
        if check:
            return f"validation_fail_{check}"
        return "validation_fail"

    if status == "fail_metric":
        return "metric_parse_failure"

    if status == "fail":
        log_text = read_log(row.get("log_path", ""))
        lowered = log_text.lower()
        if "segmentation fault" in lowered:
            return "runtime_crash_sigsegv"
        if "dumped core" in lowered:
            return "runtime_crash_core"

        wall = as_float(row.get("wall_seconds"))
        timeout = infer_timeout_seconds(result_dir, row)
        if wall is not None and wall >= timeout * 0.95:
            return "timeout"
        if "timed out" in lowered or "timeout" in lowered:
            return "timeout"
        if "killed" in lowered:
            return "runtime_killed"
        return "runtime_failure"

    return status or "unknown"


def load_rows(result_dir):
    runtime_csv = result_dir / "runtime_results.csv"
    if not runtime_csv.exists():
        return []
    with runtime_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            row.pop(None, None)
            row["source_results_dir"] = str(result_dir)
            row["failure_category"] = classify_failure(result_dir, row)
            rows.append(row)
        return rows


def write_summary(rows, out_path):
    fields = [
        "source_results_dir",
        "benchmark",
        "compiler",
        "runtime",
        "profile",
        "devices",
        "iris_policy",
        "status",
        "failure_category",
        "count",
    ]
    counts = Counter(
        (
            row.get("source_results_dir", ""),
            row.get("benchmark", ""),
            row.get("compiler", ""),
            row.get("runtime", ""),
            row.get("profile", ""),
            row.get("devices", ""),
            row.get("iris_policy", ""),
            row.get("status", ""),
            row.get("failure_category", ""),
        )
        for row in rows
    )
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key, count in sorted(counts.items()):
            writer.writerow(dict(zip(fields[:-1], key)) | {"count": count})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("results_dirs", nargs="+", type=Path)
    args = parser.parse_args()

    all_rows = []
    for result_dir in args.results_dirs:
        all_rows.extend(load_rows(result_dir))

    if not all_rows:
        raise SystemExit("no runtime rows found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = merged_fieldnames(all_rows)
    runtime_out = args.output_dir / "runtime_results.csv"
    with runtime_out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    write_summary(all_rows, args.output_dir / "failure_summary.csv")

    compile_src = args.results_dirs[0] / "compile_results.csv"
    if compile_src.exists():
        shutil.copy2(compile_src, args.output_dir / "compile_results.csv")

    print(f"merged_rows={len(all_rows)}")
    print(f"runtime_results={runtime_out}")
    print(f"failure_summary={args.output_dir / 'failure_summary.csv'}")


if __name__ == "__main__":
    raise SystemExit(main())
