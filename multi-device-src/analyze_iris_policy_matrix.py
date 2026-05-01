#!/usr/bin/env python3
"""Summarize UniSYCL+IRIS policy behavior for multi-device runs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path


POLICY_ORDER = {
    "gpu": 0,
    "roundrobin": 1,
    "ftf": 2,
    "depend": 3,
    "data": 4,
    "random": 5,
    "sdq": 6,
}


def load_rows(results_dir: Path) -> list[dict[str, str]]:
    path = results_dir / "runtime_results.csv"
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def metric_value(row: dict[str, str]) -> float | None:
    try:
        value = float(row.get("metric_value", ""))
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def failure_kind(row: dict[str, str]) -> str:
    if row.get("status") == "pass":
        return "pass"
    category = row.get("failure_category", "")
    if category:
        return category
    log_path = row.get("log_path", "")
    if log_path:
        try:
            text = Path(log_path).read_text(errors="replace")
        except OSError:
            text = ""
        lowered = text.lower()
        if "segmentation fault" in lowered or "sigsegv" in lowered:
            return "segv"
        if "dumped core" in lowered:
            return "segv"
        if "timeout" in lowered or "timed out" in lowered:
            return "timeout"
        if "root-mean-square error" in lowered:
            return "validation"
    return row.get("status", "fail") or "fail"


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: defaultdict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("compiler") != "unisycl":
            continue
        key = (
            row["benchmark"],
            row["profile"],
            row["devices"],
            row["tasks_per_dev"],
            row["iris_policy"],
        )
        grouped[key].append(row)

    summary_rows: list[dict[str, str]] = []
    for (bench, profile, devices, tasks_per_dev, policy), group in grouped.items():
        pass_metrics = [metric_value(row) for row in group if row.get("status") == "pass"]
        pass_metrics = [value for value in pass_metrics if value is not None]
        failures = Counter(failure_kind(row) for row in group if row.get("status") != "pass")
        best = min(pass_metrics) if pass_metrics else None
        summary_rows.append(
            {
                "benchmark": bench,
                "profile": profile,
                "devices": devices,
                "tasks_per_dev": tasks_per_dev,
                "iris_policy": policy,
                "total_runs": str(len(group)),
                "pass_runs": str(len(pass_metrics)),
                "fail_runs": str(len(group) - len(pass_metrics)),
                "best_metric_s": f"{best:.6f}" if best is not None else "",
                "failure_kinds": ";".join(f"{name}:{count}" for name, count in sorted(failures.items())),
            }
        )

    return sorted(
        summary_rows,
        key=lambda row: (
            row["benchmark"],
            row["profile"],
            int(row["devices"]),
            int(row["tasks_per_dev"]),
            POLICY_ORDER.get(row["iris_policy"], 99),
            row["iris_policy"],
        ),
    )


def print_rollup(summary_rows: list[dict[str, str]]) -> None:
    by_policy: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for row in summary_rows:
        policy = row["iris_policy"]
        if int(row["pass_runs"]) > 0:
            by_policy[policy]["pass_cells"] += 1
        if int(row["fail_runs"]) > 0:
            by_policy[policy]["fail_cells"] += 1

    print("UniSYCL+IRIS policy cell rollup")
    for policy in sorted(by_policy, key=lambda p: (POLICY_ORDER.get(p, 99), p)):
        counts = by_policy[policy]
        print(
            f"{policy}: pass_cells={counts['pass_cells']} "
            f"fail_cells={counts['fail_cells']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()

    rows = load_rows(args.results_dir)
    summary_rows = summarize(rows)
    out = args.results_dir / "iris_policy_summary.csv"
    with out.open("w", newline="") as f:
        fieldnames = [
            "benchmark",
            "profile",
            "devices",
            "tasks_per_dev",
            "iris_policy",
            "total_runs",
            "pass_runs",
            "fail_runs",
            "best_metric_s",
            "failure_kinds",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"wrote {out}")
    print_rollup(summary_rows)


if __name__ == "__main__":
    main()
