#!/usr/bin/env python3
"""Merge trusted and recovery runtime rows with binary freshness checks."""

from __future__ import annotations

import argparse
import csv
import os
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent
KEY_FIELDS = [
    "benchmark",
    "compiler",
    "runtime",
    "profile",
    "devices",
    "tasks_per_dev",
    "iris_policy",
]
SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".cu",
    ".h",
    ".hh",
    ".hpp",
    ".ipp",
    ".inl",
    ".mk",
}
SOURCE_NAMES = {"Makefile", "makefile", "GNUmakefile"}


def abs_path(path: str, base: Path = ROOT) -> Path:
    if not path or path == "-":
        return Path(path)
    p = Path(path)
    return p if p.is_absolute() else base / p


def row_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row.get(field, "") for field in KEY_FIELDS)


def is_unisycl(row: dict[str, str]) -> bool:
    return row.get("compiler", "").startswith("unisycl")


def policy_allowed(row: dict[str, str], allowed: set[str]) -> bool:
    policy = row.get("iris_policy", "-") or "-"
    if not is_unisycl(row):
        return policy in {"-", "default", ""}
    return policy in allowed or policy in {"-", "default", ""}


def is_source_file(path: Path) -> bool:
    return path.name in SOURCE_NAMES or path.suffix in SOURCE_SUFFIXES


def newest_source_mtime(source_dir: Path) -> tuple[float | None, str]:
    newest_time: float | None = None
    newest_file = "-"
    if not source_dir.is_dir():
        return None, newest_file
    for path in source_dir.rglob("*"):
        if not path.is_file() or not is_source_file(path):
            continue
        mtime = path.stat().st_mtime
        if newest_time is None or mtime > newest_time:
            newest_time = mtime
            newest_file = str(path)
    return newest_time, newest_file


def load_compile_sources(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {(r["benchmark"], r["compiler"]): r for r in rows if r.get("status") == "pass"}


def runtime_binary_status(
    row: dict[str, str], compile_sources: dict[tuple[str, str], dict[str, str]]
) -> tuple[str, str]:
    source_row = compile_sources.get((row.get("benchmark", ""), row.get("compiler", "")))
    if not source_row:
        return "missing_compile_source", "no pass compile row for benchmark/compiler"
    source_dir = abs_path(source_row.get("source_dir_abs") or source_row.get("source_dir", ""))
    binary_path = abs_path(row.get("binary_path", ""))
    if not source_dir.is_dir():
        return "missing_source_dir", str(source_dir)
    if not binary_path.is_file():
        return "missing_runtime_binary", str(binary_path)
    if not os.access(binary_path, os.X_OK):
        return "runtime_binary_not_executable", str(binary_path)
    newest_time, newest_file = newest_source_mtime(source_dir)
    if newest_time is None:
        return "no_source_files", str(source_dir)
    if binary_path.stat().st_mtime + 1e-6 < newest_time:
        return "stale_runtime_binary", f"binary older than {newest_file}"
    return "ok", "ok"


def read_runtime_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = []
        for row in reader:
            row = dict(row)
            row.setdefault("source_results_dir", str(path.parent))
            row["_source_csv"] = str(path)
            rows.append(row)
    return fields, rows


def median_pass(rows: list[dict[str, str]]) -> dict[str, str]:
    if len(rows) == 1:
        return rows[0]
    sorted_rows = sorted(rows, key=lambda r: float(r.get("wall_seconds") or "inf"))
    return sorted_rows[len(sorted_rows) // 2]


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["strong", "weak"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--compile-validation", type=Path, required=True)
    parser.add_argument(
        "--runtime-csv", type=Path, action="append", required=True, help="Trusted/recovery runtime CSV in priority order."
    )
    parser.add_argument("--allowed-iris-policies", nargs="+", default=["depend", "sdq", "ftf"])
    args = parser.parse_args()

    compile_sources = load_compile_sources(args.compile_validation)
    allowed = set(args.allowed_iris_policies)
    all_rows: list[dict[str, str]] = []
    runtime_fields: list[str] = []
    for path in args.runtime_csv:
        fields, rows = read_runtime_csv(path)
        if not runtime_fields:
            runtime_fields = fields
        for row in rows:
            if not policy_allowed(row, allowed):
                continue
            if args.mode == "weak" and row.get("scaling_mode") not in {"weak", ""}:
                continue
            if args.mode == "strong" and row.get("scaling_mode") == "weak":
                continue
            all_rows.append(row)

    expected: dict[tuple[str, ...], dict[str, str]] = {}
    candidates: dict[tuple[str, ...], list[dict[str, str]]] = {}
    rejected: list[dict[str, str]] = []

    for row in all_rows:
        key = row_key(row)
        expected.setdefault(key, row)
        status, reason = runtime_binary_status(row, compile_sources)
        row["binary_validation_status"] = status
        row["binary_validation_reason"] = reason
        if row.get("status") == "pass" and status == "ok":
            candidates.setdefault(key, []).append(row)
        else:
            rejected.append(row)

    merged: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []
    rejected_by_key: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rejected:
        rejected_by_key.setdefault(row_key(row), []).append(row)
    for key, template in sorted(expected.items()):
        pass_rows = candidates.get(key, [])
        if pass_rows:
            chosen = dict(median_pass(pass_rows))
            observed_failures = rejected_by_key.get(key, [])
            if observed_failures:
                chosen["row_origin"] = "transient_or_recovered"
            else:
                chosen["row_origin"] = "reused" if len(pass_rows) == 1 else "median_reused"
            chosen["pass_candidate_count"] = str(len(pass_rows))
            chosen["observed_failure_count"] = str(len(observed_failures))
            chosen["observed_failure_statuses"] = ";".join(
                sorted({r.get("status", "-") for r in observed_failures})
            ) or "-"
            if len(pass_rows) > 1:
                vals = [float(r["wall_seconds"]) for r in pass_rows if r.get("wall_seconds")]
                chosen["pass_wall_seconds_median"] = f"{statistics.median(vals):.6f}" if vals else "-"
            else:
                chosen["pass_wall_seconds_median"] = chosen.get("wall_seconds", "-")
            merged.append(chosen)
            continue

        related = [r for r in all_rows if row_key(r) == key]
        latest = related[-1] if related else template
        missing.append(
            {
                **{field: template.get(field, "") for field in KEY_FIELDS},
                "scaling_mode": args.mode,
                "reason": latest.get("binary_validation_status")
                if latest.get("binary_validation_status") != "ok"
                else latest.get("status", "missing"),
                "prior_status": latest.get("status", "missing"),
                "prior_log_path": latest.get("log_path", "-"),
                "prior_source_results_dir": latest.get("source_results_dir", "-"),
            }
        )

    output_fields = list(runtime_fields)
    for field in [
        "source_results_dir",
        "binary_validation_status",
        "binary_validation_reason",
        "row_origin",
        "pass_candidate_count",
        "observed_failure_count",
        "observed_failure_statuses",
        "pass_wall_seconds_median",
    ]:
        if field not in output_fields:
            output_fields.append(field)
    write_csv(args.output_dir / "runtime_results.csv", merged, output_fields)
    write_csv(
        args.output_dir / "missing_or_failed_rows.csv",
        missing,
        KEY_FIELDS
        + ["scaling_mode", "reason", "prior_status", "prior_log_path", "prior_source_results_dir"],
    )
    write_csv(args.output_dir / "rejected_rows.csv", rejected, output_fields)

    print(f"mode={args.mode} expected={len(expected)} merged_pass={len(merged)} recovery_needed={len(missing)}")
    print(f"runtime_results={args.output_dir / 'runtime_results.csv'}")
    print(f"missing_or_failed_rows={args.output_dir / 'missing_or_failed_rows.csv'}")
    print(f"rejected_rows={args.output_dir / 'rejected_rows.csv'}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
