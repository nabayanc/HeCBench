#!/usr/bin/env python3
"""Build an equivalence ledger for Zenith multi-backend runtime results."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


CONTROL_VARIANTS = {"cuda", "hip", "dpcpp", "adaptivecpp", "unisycl"}
MIXED_VARIANTS = {"unisycl_iris", "cuda_hip_manual", "dpcpp_manual", "adaptivecpp_manual"}


def parse_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.MULTILINE)
    return float(match.group(1)) if match else None


def parse_int(pattern: str, text: str) -> int | None:
    match = re.search(pattern, text, re.MULTILINE)
    return int(match.group(1)) if match else None


def read_text(path: str) -> str:
    if not path or path == "-":
        return ""
    first = path.split()[0]
    try:
        return Path(first).read_text(errors="replace")
    except OSError:
        return ""


def read_last_csv(path: str) -> dict[str, str] | None:
    if not path or path == "-":
        return None
    first = path.split()[0]
    try:
        with Path(first).open(newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return None
    return rows[-1] if rows else None


def approx(value: float | None, digits: int = 6) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.{digits}g}"


def parse_result_values(signature: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in signature.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        result[key] = value
    return result


def close_float(a: str, b: str, rel_tol: float = 1.0e-3, abs_tol: float = 1.0e-8) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    except ValueError:
        return False


def equivalent_result(benchmark: str, candidate: str, reference: str) -> bool:
    if candidate == reference:
        return True
    cand = parse_result_values(candidate)
    ref = parse_result_values(reference)
    if benchmark == "hotspot3D":
        return bool(cand.get("rmse") and ref.get("rmse") and close_float(cand["rmse"], ref["rmse"]))
    if benchmark == "nbody":
        return bool(cand.get("energy") and ref.get("energy") and close_float(cand["energy"], ref["energy"]))
    if benchmark == "cwt":
        return (
            cand.get("finite_cwt") == "1"
            and cand.get("finite_out") == "1"
            and ref.get("finite_cwt") == "1"
            and ref.get("finite_out") == "1"
            and bool(cand.get("rel_err") and ref.get("rel_err") and close_float(cand["rel_err"], ref["rel_err"], rel_tol=5.0e-3))
        )
    return False


def problem_signature(row: dict[str, str]) -> str:
    benchmark = row["benchmark"]
    profile = row["profile"]
    if benchmark == "xsbench" and profile == "aligned":
        return "size=large;mode=event;lookups=17000000"
    if benchmark == "kmeans" and profile == "aligned":
        return "input=kdd_cup;k=[6,10];loops=8"
    if benchmark == "hotspot3D" and profile == "aligned":
        return "grid=512x512x8;iterations=10"
    if benchmark == "nbody" and profile == "aligned":
        return "particles=524288;steps=20"
    if benchmark == "cwt" and profile == "aligned":
        return "N=12288;B=1;sweep=1"
    return f"profile={profile}"


def parse_signatures(row: dict[str, str]) -> dict[str, str]:
    text = read_text(row.get("stdout_log", ""))
    csv_row = read_last_csv(row.get("run_log", ""))
    benchmark = row["benchmark"]
    work = ""
    result = ""
    validation = "validation_missing"
    detail = ""

    if row["status"] != "pass":
        return {
            "problem_signature": problem_signature(row),
            "work_signature": "",
            "result_signature": "",
            "validation_status": row["status"],
            "validation_detail": "runtime row did not pass",
        }

    if benchmark == "xsbench":
        checksum = parse_int(r"Verification checksum:\s*([0-9]+)\s*\(Valid\)", text)
        lookups = parse_int(r"Total XS Lookups:\s*([0-9,]+)", text.replace(",", ""))
        work = f"lookups={lookups}" if lookups is not None else ""
        result = f"checksum={checksum}" if checksum is not None else ""
        validation = "pass" if checksum is not None else "validation_missing"

    elif benchmark == "kmeans":
        objects = parse_int(r"Number of objects:\s*([0-9]+)", text)
        features = parse_int(r"Number of features:\s*([0-9]+)", text)
        iterations = parse_int(r"Number of Iteration:\s*([0-9]+)", text)
        best_clusters = parse_int(r"Best number of clusters is\s*([0-9]+)", text)
        launches = parse_int(r"Kmeans count membership_kernel_launches:\s*([0-9]+)", text)
        rmse = parse_float(r"Kmeans final rmse:\s*([0-9.eE+-]+)", text)
        checksum = parse_float(r"Kmeans centroid checksum:\s*([0-9.eE+-]+)", text)
        work = f"objects={objects};features={features};iterations={iterations};membership_launches={launches or ''}"
        if best_clusters is not None and rmse is not None and checksum is not None:
            result = f"best_k={best_clusters};rmse={approx(rmse)};centroid_checksum={approx(checksum)}"
            validation = "pass"
        elif best_clusters is not None:
            result = f"best_k={best_clusters}"
            validation = "validation_incomplete"
            detail = "missing RMSE/checksum; rerun with KMEANS_VALIDATE=1 or KMEANS_PROFILE=1"

    elif benchmark == "hotspot3D":
        rmse = parse_float(r"Root-mean-square error:\s*([0-9.eE+-]+)", text)
        result = f"rmse={approx(rmse)}" if rmse is not None else ""
        validation = "pass" if rmse is not None else "validation_missing"

    elif benchmark == "nbody":
        energy = parse_float(r"# Total Energy\s*:\s*([0-9.eE+-]+)", text)
        result = f"energy={approx(energy)}" if energy is not None else ""
        validation = "pass" if energy is not None else "validation_missing"

    elif benchmark == "cwt":
        rel_err = None
        finite_cwt = finite_out = None
        if csv_row:
            try:
                rel_err = float(csv_row.get("rel_err", "nan"))
                finite_cwt = csv_row.get("finite_cwt")
                finite_out = csv_row.get("finite_out")
            except ValueError:
                pass
        finite_match = re.search(r"finite\(cwt\)=([01])\s+finite\(out\)=([01])", text)
        if finite_match and (finite_cwt is None or finite_out is None):
            finite_cwt, finite_out = finite_match.groups()
        if rel_err is None:
            rel_err = parse_float(r"rel_err=([0-9.eE+-]+)", text)
        result = f"rel_err={approx(rel_err)};finite_cwt={finite_cwt};finite_out={finite_out}" if rel_err is not None else ""
        validation = "pass" if rel_err is not None and finite_cwt == "1" and finite_out == "1" else "validation_missing"

    return {
        "problem_signature": problem_signature(row),
        "work_signature": work,
        "result_signature": result,
        "validation_status": validation,
        "validation_detail": detail,
    }


def variant_key(row: dict[str, str]) -> str:
    if row["variant"] == "unisycl":
        return f"unisycl_{row['runtime_backend']}"
    return row["variant"]


def build_ledger(runtime_results: Path) -> list[dict[str, str]]:
    with runtime_results.open(newline="") as f:
        rows = list(csv.DictReader(f))

    ledger: list[dict[str, str]] = []
    for row in rows:
        sig = parse_signatures(row)
        ledger.append(
            {
                "benchmark": row["benchmark"],
                "profile": row["profile"],
                "variant_key": variant_key(row),
                "variant": row["variant"],
                "device_set": row["device_set"],
                "runtime_backend": row["runtime_backend"],
                "status": row["status"],
                **sig,
                "equivalence_status": "unchecked",
                "equivalence_reference": "",
                "notes": row.get("notes", ""),
            }
        )

    for bench_profile in sorted({(r["benchmark"], r["profile"]) for r in ledger}):
        scoped = [r for r in ledger if (r["benchmark"], r["profile"]) == bench_profile]
        references = [
            r for r in scoped
            if r["variant"] in CONTROL_VARIANTS and r["validation_status"] == "pass" and r["result_signature"]
        ]
        reference_signature = references[0]["result_signature"] if references else ""
        for row in scoped:
            row["equivalence_reference"] = reference_signature
            if row["status"] in {"compile_missing", "capability_unsupported"}:
                row["equivalence_status"] = "unsupported"
            elif row["validation_status"] != "pass":
                row["equivalence_status"] = "diagnostic_missing_validation"
            elif not reference_signature:
                row["equivalence_status"] = "diagnostic_no_stable_reference"
            elif equivalent_result(row["benchmark"], row["result_signature"], reference_signature):
                row["equivalence_status"] = "validated"
            else:
                row["equivalence_status"] = "diagnostic_result_mismatch"
    return ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ledger = build_ledger(args.runtime_results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ledger[0].keys()))
        writer.writeheader()
        writer.writerows(ledger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
