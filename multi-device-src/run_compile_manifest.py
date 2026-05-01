#!/usr/bin/env python3
"""Recompile only benchmark/toolchain pairs listed in a compile manifest."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_pairs(path: Path) -> list[tuple[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[str, str]] = []
    for row in rows:
        pair = (row.get("benchmark", ""), row.get("compiler", ""))
        if not all(pair) or pair in seen:
            continue
        seen.add(pair)
        pairs.append(pair)
    return pairs


def append_compile_rows(source_csv: Path, merged_csv: Path, source_dir: Path) -> int:
    if not source_csv.exists():
        return 0
    with source_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        return 0
    for field in ["source_results_dir", "row_origin"]:
        if field not in fields:
            fields.append(field)
    exists = merged_csv.exists()
    with merged_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for row in rows:
            row["source_results_dir"] = str(source_dir)
            row["row_origin"] = "compile_recovery"
            writer.writerow(row)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.output_dir = args.output_dir.resolve()
    pairs = read_pairs(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged_csv = args.output_dir / "compile_results.csv"
    if merged_csv.exists() and not args.dry_run:
        merged_csv.unlink()

    command_lines: list[str] = []
    statuses: list[dict[str, str]] = []
    overall_status = 0
    for index, (benchmark, compiler) in enumerate(pairs, start=1):
        row_dir = args.output_dir / "row_compiles" / f"{index:04d}.{benchmark}.{compiler}"
        env = os.environ.copy()
        env.update(
            {
                "RESULTS_DIR": str(row_dir),
                "BUILD_BENCHMARKS": benchmark,
                "BUILD_COMPILERS": compiler,
            }
        )
        command_lines.append(
            f"RESULTS_DIR={row_dir} BUILD_BENCHMARKS={benchmark} BUILD_COMPILERS={compiler} {ROOT / 'compile_baselines.sh'}"
        )
        if args.dry_run:
            continue
        row_dir.mkdir(parents=True, exist_ok=True)
        print(f"== compile recovery {index}/{len(pairs)} {benchmark}/{compiler} ==")
        rc = subprocess.run([str(ROOT / "compile_baselines.sh")], cwd=ROOT, env=env).returncode
        appended = append_compile_rows(row_dir / "compile_results.csv", merged_csv, row_dir)
        statuses.append(
            {
                "row_index": str(index),
                "benchmark": benchmark,
                "compiler": compiler,
                "returncode": str(rc),
                "rows_appended": str(appended),
                "row_results_dir": str(row_dir),
            }
        )
        if rc != 0:
            overall_status = 1

    (args.output_dir / "planned_compile_commands.txt").write_text(
        "\n".join(command_lines) + ("\n" if command_lines else "")
    )
    if not args.dry_run:
        with (args.output_dir / "row_status.csv").open("w", newline="") as f:
            fields = ["row_index", "benchmark", "compiler", "returncode", "rows_appended", "row_results_dir"]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(statuses)
    print(f"planned_compile_pairs={len(pairs)}")
    print(f"planned_compile_commands={args.output_dir / 'planned_compile_commands.txt'}")
    if not args.dry_run:
        print(f"compile_results={merged_csv}")
        print(f"row_status={args.output_dir / 'row_status.csv'}")
    return overall_status


if __name__ == "__main__":
    raise SystemExit(main())
