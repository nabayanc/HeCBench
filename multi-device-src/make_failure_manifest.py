#!/usr/bin/env python3
"""Create a compact manifest of runtime failures from a HeCBench result CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


FIELDS = [
    "benchmark",
    "compiler",
    "runtime",
    "profile",
    "devices",
    "tasks_per_dev",
    "iris_policy",
    "status",
    "failure_category",
    "check_name",
    "check_value",
    "metric_name",
    "metric_value",
    "wall_seconds",
    "log_path",
    "binary_path",
    "command",
]


def read_command(log_path: str) -> str:
    if not log_path:
        return ""
    try:
        with Path(log_path).open(errors="replace") as f:
            first = f.readline().strip()
    except OSError:
        return ""
    return first.removeprefix("[run] ").strip()


def read_log(log_path: str) -> str:
    if not log_path:
        return ""
    try:
        return Path(log_path).read_text(errors="replace")
    except OSError:
        return ""


def categorize(row: dict[str, str], log_text: str) -> str:
    existing = row.get("failure_category", "")
    if existing:
        return existing

    status = row.get("status", "")
    check_name = row.get("check_name", "")
    if status == "fail_check":
        if check_name and check_name != "-":
            return f"validation_fail_{check_name}"
        return "validation_fail"

    lowered = log_text.lower()
    if "segmentation fault" in lowered or "dumped core" in lowered:
        return "runtime_crash_sigsegv"
    if "timed out" in lowered or "timeout:" in lowered:
        return "timeout"
    if status == "fail":
        return "runtime_fail"
    return status or "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime_results", type=Path)
    parser.add_argument("--output", "-o", type=Path)
    args = parser.parse_args()

    with args.runtime_results.open(newline="") as f:
        rows = [row for row in csv.DictReader(f) if row.get("status") != "pass"]

    out_path = args.output or args.runtime_results.with_name("failure_manifest.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for row in rows:
            log_text = read_log(row.get("log_path", ""))
            writer.writerow(
                {
                    field: (
                        read_command(row.get("log_path", ""))
                        if field == "command"
                        else categorize(row, log_text)
                        if field == "failure_category"
                        else row.get(field, "")
                    )
                    for field in FIELDS
                }
            )

    print(f"failures={len(rows)}")
    print(f"manifest={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
