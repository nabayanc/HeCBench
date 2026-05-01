#!/usr/bin/env python3
"""Validate multi-device compile artifacts against the current source tree."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent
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


def is_source_file(path: Path) -> bool:
    return path.name in SOURCE_NAMES or path.suffix in SOURCE_SUFFIXES


def iter_source_files(source_dir: Path) -> Iterable[Path]:
    for path in sorted(source_dir.rglob("*")):
        if path.is_file() and is_source_file(path):
            yield path


def hash_sources(paths: list[Path], source_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        rel = path.relative_to(source_dir).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def validate_row(row: dict[str, str]) -> dict[str, str]:
    source_dir = abs_path(row.get("source_dir", ""))
    binary_path = abs_path(row.get("binary_path", ""))
    result = dict(row)
    result["source_dir_abs"] = str(source_dir) if source_dir else "-"
    result["binary_path_abs"] = str(binary_path) if binary_path else "-"
    result["source_file_count"] = "0"
    result["source_newest_mtime"] = "-"
    result["source_newest_file"] = "-"
    result["source_hash"] = "-"
    result["binary_mtime"] = "-"
    result["validation_status"] = "ok"
    result["validation_reason"] = "ok"

    if row.get("status") != "pass":
        result["validation_status"] = "compile_not_pass"
        result["validation_reason"] = row.get("status", "unknown")
        return result
    if not source_dir.is_dir():
        result["validation_status"] = "missing_source_dir"
        result["validation_reason"] = str(source_dir)
        return result
    if not binary_path.is_file():
        result["validation_status"] = "missing_binary"
        result["validation_reason"] = str(binary_path)
        return result
    if not os.access(binary_path, os.X_OK):
        result["validation_status"] = "binary_not_executable"
        result["validation_reason"] = str(binary_path)
        return result

    source_files = list(iter_source_files(source_dir))
    result["source_file_count"] = str(len(source_files))
    if not source_files:
        result["validation_status"] = "no_source_files"
        result["validation_reason"] = str(source_dir)
        return result

    newest = max(source_files, key=lambda p: p.stat().st_mtime)
    newest_mtime = newest.stat().st_mtime
    binary_mtime = binary_path.stat().st_mtime
    result["source_newest_mtime"] = f"{newest_mtime:.6f}"
    result["source_newest_file"] = str(newest)
    result["source_hash"] = hash_sources(source_files, source_dir)
    result["binary_mtime"] = f"{binary_mtime:.6f}"

    if binary_mtime + 1e-6 < newest_mtime:
        result["validation_status"] = "stale"
        result["validation_reason"] = f"binary older than {newest}"
    return result


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compile_results", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    with args.compile_results.open(newline="") as f:
        reader = csv.DictReader(f)
        input_fields = reader.fieldnames or []
        rows = [validate_row(row) for row in reader]

    extra_fields = [
        "source_dir_abs",
        "binary_path_abs",
        "source_file_count",
        "source_newest_mtime",
        "source_newest_file",
        "source_hash",
        "binary_mtime",
        "validation_status",
        "validation_reason",
    ]
    fields = input_fields + [f for f in extra_fields if f not in input_fields]
    write_csv(args.outdir / "binary_validation.csv", rows, fields)

    recompile_rows = [
        {
            "benchmark": row.get("benchmark", ""),
            "compiler": row.get("compiler", ""),
            "reason": row["validation_status"],
            "detail": row["validation_reason"],
            "source_dir": row.get("source_dir_abs", row.get("source_dir", "")),
            "binary_path": row.get("binary_path_abs", row.get("binary_path", "")),
        }
        for row in rows
        if row["validation_status"] != "ok"
    ]
    write_csv(
        args.outdir / "recompile_manifest.csv",
        recompile_rows,
        ["benchmark", "compiler", "reason", "detail", "source_dir", "binary_path"],
    )

    valid_rows = [row for row in rows if row["validation_status"] == "ok"]
    write_csv(args.outdir / "validated_compile_results.csv", valid_rows, input_fields)

    total = len(rows)
    invalid = len(recompile_rows)
    print(f"validated={total} ok={total - invalid} recompile={invalid}")
    print(f"binary_validation={args.outdir / 'binary_validation.csv'}")
    print(f"recompile_manifest={args.outdir / 'recompile_manifest.csv'}")
    print(f"validated_compile_results={args.outdir / 'validated_compile_results.csv'}")
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
