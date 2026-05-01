#!/usr/bin/env python3
"""Merge validated base compile rows with targeted compile recovery rows."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


KEY = ("benchmark", "compiler")


def read_rows(path: Path | None) -> tuple[list[str], list[dict[str, str]]]:
    if path is None or not path.exists():
        return [], []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def key(row: dict[str, str]) -> tuple[str, str]:
    return row.get("benchmark", ""), row.get("compiler", "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--recovery", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base_fields, base_rows = read_rows(args.base)
    recovery_fields, recovery_rows = read_rows(args.recovery)
    if not recovery_rows:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.base, args.output)
        print(f"compile_results={args.output}")
        print(f"base_rows={len(base_rows)} recovery_rows=0 merged_rows={len(base_rows)}")
        return 0

    fields = list(base_fields)
    for field in recovery_fields:
        if field not in fields:
            fields.append(field)
    for field in ["compile_row_origin"]:
        if field not in fields:
            fields.append(field)

    merged = {key(row): {**row, "compile_row_origin": "base_validated"} for row in base_rows}
    for row in recovery_rows:
        if row.get("status") == "pass":
            merged[key(row)] = {**row, "compile_row_origin": "recovery"}
        else:
            merged.setdefault(key(row), {**row, "compile_row_origin": "failed_recovery"})

    rows = [merged[k] for k in sorted(merged)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"compile_results={args.output}")
    print(f"base_rows={len(base_rows)} recovery_rows={len(recovery_rows)} merged_rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
