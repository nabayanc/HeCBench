#!/usr/bin/env python3
"""Summarize whether Phase 1 mixed-backend rows are ready for final runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


CLAIM_BLOCKERS = {
    ("kmeans", "unisycl_iris"): "K-means UniSYCL+IRIS remains diagnostic until RMSE/checksum match single-backend UniSYCL.",
}


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def first_text(path_value: str) -> str:
    if not path_value or path_value == "-":
        return ""
    try:
        return Path(path_value.split()[0]).read_text(errors="replace")
    except OSError:
        return ""


def has_manual_backend_evidence(row: dict[str, str]) -> bool:
    if row["variant"] != "cuda_hip_manual" or row["status"] != "pass":
        return False
    text = first_text(row.get("stdout_log", ""))
    return (
        "manual mixed backend: cuda begin" in text
        and "manual mixed backend: hip begin" in text
        and "Manual mixed backend validation: both backend executions completed" in text
    ) or "Manual CUDA+HIP source split:" in text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-results", type=Path, required=True)
    parser.add_argument("--runtime-results", type=Path, required=True)
    parser.add_argument("--equivalence-ledger", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    compile_rows = load_csv(args.compile_results)
    runtime_rows = load_csv(args.runtime_results)
    ledger_rows = load_csv(args.equivalence_ledger) if args.equivalence_ledger else []
    ledger_by_key = {
        (row["benchmark"], row["variant"], row["profile"], row["device_set"], row["runtime_backend"]): row
        for row in ledger_rows
    }

    out_rows: list[dict[str, str]] = []
    compile_status = {(row["benchmark"], row["variant"]): row["status"] for row in compile_rows}
    for row in runtime_rows:
        key = (row["benchmark"], row["variant"], row["profile"], row["device_set"], row["runtime_backend"])
        ledger = ledger_by_key.get(key, {})
        blocker = CLAIM_BLOCKERS.get((row["benchmark"], row["variant"]), "")
        evidence = "pass" if has_manual_backend_evidence(row) else ""
        if row["variant"] != "cuda_hip_manual":
            evidence = "not_required"
        eligible = (
            row["status"] == "pass"
            and compile_status.get((row["benchmark"], row["variant"])) == "pass"
            and ledger.get("equivalence_status", "validated") in {"validated", ""}
            and not blocker
            and evidence in {"pass", "not_required"}
        )
        out_rows.append(
            {
                "benchmark": row["benchmark"],
                "variant": row["variant"],
                "profile": row["profile"],
                "compile_status": compile_status.get((row["benchmark"], row["variant"]), "missing"),
                "runtime_status": row["status"],
                "equivalence_status": ledger.get("equivalence_status", "unchecked"),
                "backend_evidence": evidence or "missing",
                "final_run_eligible": "yes" if eligible else "no",
                "blocker": blocker,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        fieldnames = [
            "benchmark",
            "variant",
            "profile",
            "compile_status",
            "runtime_status",
            "equivalence_status",
            "backend_evidence",
            "final_run_eligible",
            "blocker",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    return 0 if all(row["final_run_eligible"] == "yes" for row in out_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
