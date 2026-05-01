#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def load_rows(path: Path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
        return rows, list(rows[0].keys()) if rows else []


def main() -> int:
    parser = argparse.ArgumentParser(description="Replace benchmark rows in a runtime_results.csv with rows from another CSV.")
    parser.add_argument("base_csv", type=Path)
    parser.add_argument("replacement_csv", type=Path)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output", "-o", type=Path, required=True)
    args = parser.parse_args()

    base_rows, base_fields = load_rows(args.base_csv)
    repl_rows, repl_fields = load_rows(args.replacement_csv)
    if not base_rows or not repl_rows:
        raise SystemExit("base or replacement CSV is empty")
    if base_fields != repl_fields:
        raise SystemExit("base and replacement schemas differ")

    kept = [r for r in base_rows if r.get("benchmark") != args.benchmark]
    injected = [r for r in repl_rows if r.get("benchmark") == args.benchmark]
    merged = kept + injected
    merged.sort(
        key=lambda r: (
            r.get("benchmark", ""),
            r.get("compiler", ""),
            r.get("runtime", ""),
            r.get("profile", ""),
            int(r.get("devices", "0")),
            int(r.get("tasks_per_dev", "0")),
            r.get("iris_policy", ""),
            int(r.get("repeat_index", "0")),
        )
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=base_fields)
        writer.writeheader()
        writer.writerows(merged)
    print(f"merged_rows={len(merged)}")
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
