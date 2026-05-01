#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


TIMING_RE = re.compile(r"\[UNISYCL IRIS TIMING SUMMARY\] (.*)")
FIELD_RE = re.compile(r"([a-z0-9_]+)=([0-9.]+)")


def parse_timing(log_path: Path) -> dict[str, float]:
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return {}

    match = TIMING_RE.search(text)
    if not match:
        return {}
    return {key: float(value) for key, value in FIELD_RE.findall(match.group(1))}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize UniSYCL+IRIS bridge timing fields from a weak-scaling runtime_results.csv."
    )
    parser.add_argument("runtime_results", type=Path)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.runtime_results.open()))
    fields = [
        "benchmark",
        "profile",
        "devices",
        "tasks_per_dev",
        "iris_policy",
        "status",
        "metric_value",
        "wall_seconds",
        "h2d_tasks",
        "d2h_tasks",
        "kernel_tasks",
        "last_writer_dep_edges",
        "last_writer_dep_deduped",
        "deps_s",
        "submit_s",
        "wait_s",
    ]
    writer = csv.DictWriter(__import__("sys").stdout, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        timing = parse_timing(Path(row["log_path"]))
        out = {
            "benchmark": row["benchmark"],
            "profile": row["profile"],
            "devices": row["devices"],
            "tasks_per_dev": row["tasks_per_dev"],
            "iris_policy": row["iris_policy"],
            "status": row["status"],
            "metric_value": row["metric_value"],
            "wall_seconds": row["wall_seconds"],
        }
        for key in fields[8:]:
            value = timing.get(key, "")
            out[key] = "" if value == "" else value
        writer.writerow(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
