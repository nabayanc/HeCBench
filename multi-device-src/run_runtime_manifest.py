#!/usr/bin/env python3
"""Run only runtime rows listed in a recovery manifest."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def row_id(row: dict[str, str], index: int) -> str:
    parts = [
        f"{index:04d}",
        row.get("scaling_mode", "runtime"),
        row.get("benchmark", "bench"),
        row.get("compiler", "compiler"),
        row.get("runtime", "runtime"),
        row.get("iris_policy", "default") or "default",
        row.get("profile", "profile"),
        f"g{row.get('devices', 'x')}",
        f"t{row.get('tasks_per_dev', 'x')}",
    ]
    return ".".join(p.replace("/", "_").replace("-", "_") for p in parts)


def read_rows(path: Path, max_rows: int | None) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[:max_rows] if max_rows is not None else rows


def harness_for(mode: str) -> Path:
    if mode == "weak":
        return ROOT / "run_weak_scaling.sh"
    if mode == "strong":
        return ROOT / "run_baselines.sh"
    raise ValueError(f"unknown scaling mode: {mode}")


def build_env(
    row: dict[str, str],
    row_dir: Path,
    compile_results: Path,
    warmups: int,
    measured: int,
    timeout: int | None,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "RESULTS_DIR": str(row_dir),
            "COMPILE_RESULTS_FILE": str(compile_results),
            "BENCHMARKS": row["benchmark"],
            "RUN_COMPILERS": row["compiler"],
            "RUN_PROFILES": row["profile"],
            "DEVICE_COUNTS": row["devices"],
            "TASKS_PER_DEV_VALUES": row["tasks_per_dev"],
            "IRIS_POLICY_SET": "final",
            "WARMUP_RUNS": str(warmups),
            "MEASURED_RUNS": str(measured),
        }
    )
    policy = row.get("iris_policy", "") or "default"
    compiler = row.get("compiler", "")
    runtime = row.get("runtime", "")
    mode = row.get("scaling_mode") or "strong"
    if mode == "strong" and compiler.startswith("unisycl"):
        env["USY_RUNTIMES"] = runtime or "iris"
    if compiler.startswith("unisycl") and (mode != "strong" or runtime != "cuda"):
        if policy not in {"-", ""}:
            env["IRIS_POLICIES"] = policy
        else:
            env["IRIS_POLICIES"] = "default"
    if timeout is not None:
        env["RUN_TIMEOUT"] = str(timeout)
    return env


def append_runtime_rows(source_csv: Path, merged_csv: Path, source_dir: Path) -> int:
    if not source_csv.exists():
        return 0
    with source_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        source_fields = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        return 0

    existing_rows: list[dict[str, str]] = []
    merged_fields: list[str] = []
    if merged_csv.exists():
        with merged_csv.open(newline="") as f:
            existing_reader = csv.DictReader(f)
            merged_fields = list(existing_reader.fieldnames or [])
            existing_rows = list(existing_reader)

    for field in source_fields:
        if field not in merged_fields:
            merged_fields.append(field)
    for field in ["source_results_dir", "row_origin"]:
        if field not in merged_fields:
            merged_fields.append(field)

    for row in rows:
        row["source_results_dir"] = str(source_dir)
        row["row_origin"] = "recovery"
    all_rows = existing_rows + rows

    with merged_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=merged_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--compile-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--measured", type=int, default=1)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.output_dir = args.output_dir.resolve()
    args.compile_results = args.compile_results.resolve()
    rows = read_rows(args.manifest, args.max_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged_csv = args.output_dir / "runtime_results.csv"
    if merged_csv.exists() and not args.dry_run:
        merged_csv.unlink()

    commands_path = args.output_dir / "planned_commands.txt"
    status_path = args.output_dir / "row_status.csv"
    planned: list[str] = []
    statuses: list[dict[str, str]] = []
    overall_status = 0

    for index, row in enumerate(rows, start=1):
        mode = row.get("scaling_mode") or "strong"
        harness = harness_for(mode)
        rdir = args.output_dir / "row_runs" / row_id(row, index)
        env = build_env(row, rdir, args.compile_results.resolve(), args.warmups, args.measured, args.timeout)
        command = f"{harness}"
        planned.append(
            " ".join(
                [
                    f"RESULTS_DIR={env['RESULTS_DIR']}",
                    f"COMPILE_RESULTS_FILE={env['COMPILE_RESULTS_FILE']}",
                    f"BENCHMARKS={env['BENCHMARKS']}",
                    f"RUN_COMPILERS={env['RUN_COMPILERS']}",
                    f"RUN_PROFILES={env['RUN_PROFILES']}",
                    f"DEVICE_COUNTS={env['DEVICE_COUNTS']}",
                    f"TASKS_PER_DEV_VALUES={env['TASKS_PER_DEV_VALUES']}",
                    f"USY_RUNTIMES={env.get('USY_RUNTIMES', '<unset>')}",
                    f"IRIS_POLICIES={env.get('IRIS_POLICIES', '<unset>')}",
                    command,
                ]
            )
        )
        if args.dry_run:
            continue
        rdir.mkdir(parents=True, exist_ok=True)
        print(f"== recovery {index}/{len(rows)} {row_id(row, index)} ==")
        rc = subprocess.run([str(harness)], cwd=ROOT, env=env).returncode
        appended = append_runtime_rows(rdir / "runtime_results.csv", merged_csv, rdir)
        statuses.append(
            {
                "row_index": str(index),
                "row_id": row_id(row, index),
                "scaling_mode": mode,
                "benchmark": row.get("benchmark", ""),
                "compiler": row.get("compiler", ""),
                "profile": row.get("profile", ""),
                "devices": row.get("devices", ""),
                "tasks_per_dev": row.get("tasks_per_dev", ""),
                "iris_policy": row.get("iris_policy", ""),
                "returncode": str(rc),
                "rows_appended": str(appended),
                "row_results_dir": str(rdir),
            }
        )
        if rc != 0:
            overall_status = 1

    commands_path.write_text("\n".join(planned) + ("\n" if planned else ""))
    if not args.dry_run:
        with status_path.open("w", newline="") as f:
            fields = [
                "row_index",
                "row_id",
                "scaling_mode",
                "benchmark",
                "compiler",
                "profile",
                "devices",
                "tasks_per_dev",
                "iris_policy",
                "returncode",
                "rows_appended",
                "row_results_dir",
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(statuses)
    print(f"planned_rows={len(rows)}")
    print(f"planned_commands={commands_path}")
    if not args.dry_run:
        print(f"runtime_results={merged_csv}")
        print(f"row_status={status_path}")
    return overall_status


if __name__ == "__main__":
    raise SystemExit(main())
