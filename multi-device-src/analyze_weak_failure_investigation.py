#!/usr/bin/env python3
"""Inventory CWT and K-means weak-scaling failure modes."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


EXPECTED_KMEANS = {"small": "8", "medium": "15"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def log_kind(row: dict[str, str]) -> str:
    log_path = row.get("log_path", "")
    text = ""
    if log_path:
        try:
            text = Path(log_path).read_text(errors="replace").lower()
        except OSError:
            text = ""
    if "segmentation fault" in text or "sigsegv" in text or "dumped core" in text:
        return "segv"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if row.get("benchmark") == "cwt":
        if "finite(cwt)=0" in text:
            return "nonfinite_cwt"
        if "finite(out)=0" in text:
            return "nonfinite_out"
    if row.get("status") == "fail_check":
        return "validation"
    return row.get("status", "unknown") or "unknown"


def cwt_inventory(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        if row.get("benchmark") != "cwt" or row.get("status") == "pass":
            continue
        out.append(
            {
                "benchmark": row["benchmark"],
                "profile": row["profile"],
                "devices": row["devices"],
                "tasks_per_dev": row["tasks_per_dev"],
                "compiler": row["compiler"],
                "runtime": row["runtime"],
                "iris_policy": row["iris_policy"],
                "status": row["status"],
                "failure_kind": log_kind(row),
                "log_path": row["log_path"],
            }
        )
    return out


def kmeans_inventory(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        if row.get("benchmark") != "kmeans":
            continue
        expected = EXPECTED_KMEANS.get(row.get("profile", ""), "")
        observed = row.get("check_value", "")
        mismatch = bool(expected and observed and observed != "-" and observed != expected)
        nonpass = row.get("status") != "pass"
        if not mismatch and not nonpass:
            continue
        out.append(
            {
                "benchmark": row["benchmark"],
                "profile": row["profile"],
                "devices": row["devices"],
                "tasks_per_dev": row["tasks_per_dev"],
                "compiler": row["compiler"],
                "runtime": row["runtime"],
                "iris_policy": row["iris_policy"],
                "status": row["status"],
                "expected_best_k": expected,
                "observed_best_k": observed,
                "failure_kind": "best_k_mismatch" if mismatch else log_kind(row),
                "log_path": row["log_path"],
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_counter(title: str, rows: list[dict[str, str]], fields: tuple[str, ...]) -> None:
    print(f"\n{title}")
    if not rows:
        print("  none")
        return
    counter = Counter(tuple(row.get(field, "") for field in fields) for row in rows)
    for key, count in sorted(counter.items()):
        labels = ", ".join(f"{field}={value}" for field, value in zip(fields, key))
        print(f"  {count:3d}  {labels}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime_csv", type=Path)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()

    rows = read_rows(args.runtime_csv)
    cwt_rows = cwt_inventory(rows)
    kmeans_rows = kmeans_inventory(rows)

    print(f"read {len(rows)} rows from {args.runtime_csv}")
    print_counter(
        "CWT non-pass inventory",
        cwt_rows,
        ("compiler", "runtime", "iris_policy", "profile", "devices", "tasks_per_dev", "failure_kind"),
    )
    print_counter(
        "K-means non-pass or best_k mismatch inventory",
        kmeans_rows,
        ("compiler", "runtime", "iris_policy", "profile", "devices", "tasks_per_dev", "failure_kind", "observed_best_k"),
    )

    if args.outdir:
        args.outdir.mkdir(parents=True, exist_ok=True)
        write_csv(
            args.outdir / "cwt_failure_inventory.csv",
            cwt_rows,
            [
                "benchmark",
                "profile",
                "devices",
                "tasks_per_dev",
                "compiler",
                "runtime",
                "iris_policy",
                "status",
                "failure_kind",
                "log_path",
            ],
        )
        write_csv(
            args.outdir / "kmeans_failure_inventory.csv",
            kmeans_rows,
            [
                "benchmark",
                "profile",
                "devices",
                "tasks_per_dev",
                "compiler",
                "runtime",
                "iris_policy",
                "status",
                "expected_best_k",
                "observed_best_k",
                "failure_kind",
                "log_path",
            ],
        )
        print(f"\nwrote inventories to {args.outdir}")


if __name__ == "__main__":
    main()
