#!/usr/bin/env python3
"""Run the Zenith K-means mixed-backend deep-dive profile."""

from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

import run_smoke_matrix


ROOT = Path(__file__).resolve().parent
KMEANS_ARGS = ["-r", "-n", "6", "-m", "10", "-l", "8", "-o", "-i", "../data/kmeans/kdd_cup"]
PHASES = [
    "initial_feature_copy_s",
    "feature_transpose_s",
    "cluster_copy_s",
    "membership_kernel_s",
    "membership_copy_s",
    "host_update_s",
    "rmse_s",
]
VARIANT_ORDER = [
    "cuda_native",
    "hip_native",
    "dpcpp_nvidia",
    "adaptivecpp_nvidia",
    "unisycl_cuda",
    "unisycl_hip",
    "unisycl_iris",
]
COUNTS = [
    "feature_transpose_launches",
    "membership_kernel_launches",
    "cluster_copies",
    "membership_copies",
]


def row_variant_key(row: dict[str, str]) -> str:
    variant = row["variant"]
    runtime_backend = row["runtime_backend"]
    device_set = row["device_set"]
    if variant == "cuda":
        return "cuda_native"
    if variant == "hip":
        return "hip_native"
    if variant == "dpcpp":
        return "dpcpp_nvidia"
    if variant == "adaptivecpp":
        return "adaptivecpp_nvidia"
    if variant == "unisycl" and runtime_backend == "cuda" and device_set == "nvidia":
        return "unisycl_cuda"
    if variant == "unisycl" and runtime_backend == "hip" and device_set == "amd":
        return "unisycl_hip"
    if variant == "unisycl_iris":
        return "unisycl_iris"
    raise ValueError(f"unrecognized K-means row: {row}")


def load_compile_results(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="") as f:
        return {(row["benchmark"], row["variant"]): row for row in csv.DictReader(f)}


def load_kmeans_rows(matrix_file: Path) -> list[dict[str, str]]:
    with matrix_file.open(newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            if row["benchmark"] == "kmeans" and row["profile"] == "aligned" and row["enabled"] == "yes":
                rows.append(row)
        return rows


def parse_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.MULTILINE)
    return float(match.group(1)) if match else None


def parse_profile(stdout_log: Path) -> dict[str, float | int | str]:
    text = stdout_log.read_text(errors="replace")
    out: dict[str, float | int | str] = {
        "objects": int(parse_float(r"Number of objects:\s*([0-9]+)", text) or 0),
        "features": int(parse_float(r"Number of features:\s*([0-9]+)", text) or 0),
        "iterations": int(parse_float(r"Number of Iteration:\s*([0-9]+)", text) or 0),
        "best_clusters": int(parse_float(r"Best number of clusters is\s*([0-9]+)", text) or 0),
        "core_s": (parse_float(r"Kmeans core timing:\s*([0-9.eE+-]+)\s*ms", text) or 0.0) / 1000.0,
        "explicit_copy_s": (parse_float(r"Kmeans explicit copy timing:\s*([0-9.eE+-]+)\s*ms", text) or 0.0) / 1000.0,
        "compute_only_s": (parse_float(r"Kmeans compute-only timing:\s*([0-9.eE+-]+)\s*ms", text) or 0.0) / 1000.0,
        "final_rmse": parse_float(r"Kmeans final rmse:\s*([0-9.eE+-]+)", text) or 0.0,
        "centroid_checksum": parse_float(r"Kmeans centroid checksum:\s*([0-9.eE+-]+)", text) or 0.0,
    }
    for phase in PHASES:
        out[phase] = parse_float(rf"Kmeans phase {phase}:\s*([0-9.eE+-]+)", text) or 0.0
    for count in COUNTS:
        out[count] = int(parse_float(rf"Kmeans count {count}:\s*([0-9]+)", text) or 0)
    return out


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def cv(values: list[float]) -> float:
    m = mean(values)
    return stdev(values) / m if m else 0.0


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_one(row: dict[str, str], compile_row: dict[str, str], results_dir: Path, logs_dir: Path, sample_index: int) -> dict[str, object]:
    artifact = Path(compile_row["artifact_path"]).resolve()
    source_dir = Path(compile_row["source_dir"]).resolve()
    variant_key = row_variant_key(row)
    sample_id = f"kmeans.{variant_key}.profile{sample_index}"
    stdout_log = logs_dir / f"{sample_id}.stdout.log"
    stderr_log = logs_dir / f"{sample_id}.stderr.log"
    env = run_smoke_matrix.env_for_row(row, logs_dir)
    env["KMEANS_PROFILE"] = "1"
    env["MULTI_BACKEND_LOG_DIR"] = str(logs_dir)
    cmd = [str(artifact), *KMEANS_ARGS]

    start = time.perf_counter()
    status = "pass"
    try:
        with stdout_log.open("w") as out, stderr_log.open("w") as err:
            rc = subprocess.run(cmd, cwd=source_dir, env=env, stdout=out, stderr=err, timeout=900).returncode
        if rc != 0:
            status = "runtime_fail"
    except subprocess.TimeoutExpired:
        status = "timeout"
    elapsed_s = time.perf_counter() - start

    parsed = parse_profile(stdout_log) if status == "pass" else {}
    return {
        "benchmark": "kmeans",
        "variant_key": variant_key,
        "variant": row["variant"],
        "device_set": row["device_set"],
        "runtime_backend": row["runtime_backend"],
        "iris_archs": row.get("iris_archs", ""),
        "iris_policy": row.get("iris_policy", ""),
        "sample_index": sample_index,
        "status": status,
        "elapsed_s": f"{elapsed_s:.6f}",
        **{key: parsed.get(key, "") for key in ["objects", "features", "iterations", "best_clusters", "core_s", "explicit_copy_s", "compute_only_s", *PHASES, *COUNTS]},
        "final_rmse": parsed.get("final_rmse", ""),
        "centroid_checksum": parsed.get("centroid_checksum", ""),
        "artifact_path": str(artifact),
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "command": " ".join(cmd),
    }


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        if row["status"] == "pass":
            grouped.setdefault(str(row["variant_key"]), []).append(row)

    summary: list[dict[str, object]] = []
    for variant_key, samples in grouped.items():
        elapsed = [float(row["elapsed_s"]) for row in samples]
        out: dict[str, object] = {
            "variant_key": variant_key,
            "samples": len(samples),
            "elapsed_s_mean": f"{mean(elapsed):.6f}",
            "elapsed_s_stdev": f"{stdev(elapsed):.6f}",
            "elapsed_s_cv": f"{cv(elapsed):.6f}",
            "objects": samples[0]["objects"],
            "features": samples[0]["features"],
            "iterations": samples[0]["iterations"],
            "best_clusters": samples[0]["best_clusters"],
            "final_rmse": samples[0]["final_rmse"],
            "centroid_checksum": samples[0]["centroid_checksum"],
        }
        for key in ["core_s", "explicit_copy_s", "compute_only_s", *PHASES]:
            values = [float(row[key]) for row in samples if row[key] != ""]
            out[f"{key}_mean"] = f"{mean(values):.6f}"
        for key in COUNTS:
            values = [float(row[key]) for row in samples if row[key] != ""]
            out[f"{key}_mean"] = f"{mean(values):.1f}"
        summary.append(out)
    order = {key: i for i, key in enumerate(VARIANT_ORDER)}
    return sorted(summary, key=lambda row: order.get(str(row["variant_key"]), 99))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-results", type=Path, default=ROOT / "results" / "latest" / "compile_results.csv")
    parser.add_argument("--matrix-file", type=Path, default=ROOT / "runtime_matrix.csv")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id", default=time.strftime("%Y%m%d_%H%M%S_kmeans_deep_dive"))
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    results_dir = args.results_root / args.run_id
    logs_dir = results_dir / "runtime_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    compile_rows = load_compile_results(args.compile_results)
    sample_rows: list[dict[str, object]] = []
    for row in load_kmeans_rows(args.matrix_file):
        compile_row = compile_rows.get(("kmeans", row["variant"]))
        if not compile_row or compile_row.get("status") != "pass":
            continue
        for sample_index in range(args.samples):
            sample_rows.append(run_one(row, compile_row, results_dir, logs_dir, sample_index))

    write_csv(results_dir / "kmeans_deep_dive_samples.csv", sample_rows)
    write_csv(results_dir / "kmeans_deep_dive_summary.csv", summarize(sample_rows))
    latest = args.results_root / "latest-kmeans-deep-dive"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(results_dir, target_is_directory=True)
    return 0 if all(row["status"] == "pass" for row in sample_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
