#!/usr/bin/env python3
"""Run the Zenith multi-backend runtime matrix."""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TOP_LEVEL = Path.home()
COMPARISON_PAPER_ROOT = Path(os.environ.get("COMPARISON_PAPER_ROOT", str(TOP_LEVEL / "COMPARISON_PAPER")))
ZENITH_IMPL_ROOT = Path(os.environ.get("ZENITH_IMPL_ROOT", str(COMPARISON_PAPER_ROOT / "SOURCES" / "zenith" / "sycl-implementations")))
DPCPP_DEFAULT_ROOT = ZENITH_IMPL_ROOT / "dpcpp"
ADAPTIVECPP_DEFAULT_ROOT = ZENITH_IMPL_ROOT / "adaptivecpp"
NVHPC_LIB_DIRS = [
    str(ADAPTIVECPP_DEFAULT_ROOT / "lib"),
    str(ADAPTIVECPP_DEFAULT_ROOT / "lib" / "hipSYCL"),
    "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/compilers/lib",
    "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/REDIST/compilers/lib",
    "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/12.9/lib64",
    "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/13.1/lib64",
    "/opt/rocm-7.2.2/lib",
    "/opt/rocm-7.2.2/lib64",
]
MILAN2_FINAL_SIZES = ROOT.parent / "multi-device-src" / "final_weak_problem_sizes.env"


def selected(value: str, raw: str) -> bool:
    return value in raw.split()


def merge_notes(*parts: str) -> str:
    return " | ".join(part for part in parts if part)


def load_compile_results(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    result: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        result[(row["benchmark"], row["variant"])] = row
    return result


def problem_args(benchmark: str, profile: str, variant: str, device_set: str, csv_file: Path) -> list[str]:
    gpu_count = {"nvidia": 1, "amd": 1, "heterogeneous": 2}.get(device_set, 1)
    if benchmark == "xsbench":
        if profile == "aligned":
            return ["-s", "large", "-m", "event", "-r", "1"]
        if profile == "medium":
            return ["-s", "large", "-m", "event", "-r", "1"]
        return ["-s", "small", "-m", "event", "-r", "1"]
    if benchmark == "kmeans":
        if profile == "smoke":
            return ["-r", "-n", "5", "-m", "8", "-l", "1", "-o", "-i", "../data/kmeans/kdd_cup"]
        if profile == "aligned":
            return ["-r", "-n", "6", "-m", "10", "-l", "8", "-o", "-i", "../data/kmeans/kdd_cup"]
        if profile == "medium":
            return ["-r", "-n", "5", "-m", "15", "-l", "50", "-o", "-i", "../data/kmeans/kdd_cup"]
        return ["-r", "-n", "5", "-m", "8", "-l", "2", "-o", "-i", "../data/kmeans/kdd_cup"]
    if benchmark == "hotspot3D":
        if profile == "smoke":
            size, iters = "64", "2"
        elif profile == "aligned":
            size, iters = "512", "10"
        elif profile == "medium":
            size, iters = "512", "5000"
        else:
            size, iters = "128", "10"
        return [
            size,
            "8",
            iters,
            "../data/hotspot3D/power_512x8",
            "../data/hotspot3D/temp_512x8",
            "output.out",
        ]
    if benchmark == "nbody":
        if profile == "smoke":
            return ["1024", "1"]
        if profile == "aligned":
            return ["524288", "20"]
        if profile == "medium":
            return ["65536", "10"]
        return ["4096", "2"]
    if benchmark == "cwt":
        if profile == "smoke":
            n_value = "512"
        elif profile == "aligned":
            n_value = "12288"
        elif profile == "medium":
            n_value = "4096"
        else:
            n_value = "1024"
        mode = "unisycl" if variant in {"unisycl", "unisycl_iris"} else "conventional"
        return [
            "--mode",
            mode,
            "--N",
            n_value,
            "--B",
            "1",
            "--gpus",
            str(gpu_count),
            "--sweep",
            "1",
            "--csv",
            str(csv_file),
        ]
    raise ValueError(f"unsupported benchmark: {benchmark}")


def hotspot_iterations(profile: str) -> int:
    if profile == "smoke":
        return 2
    if profile == "medium":
        return 5000
    return 10


def sample_plan(profile: str) -> list[tuple[str, int]]:
    if profile == "smoke":
        return [("measured", 0)]
    return [("warmup", 0), ("measured", 0), ("measured", 1), ("measured", 2)]


def mean_or_blank(values: list[float]) -> str:
    if not values:
        return ""
    return f"{(sum(values) / len(values)):.6f}"


def append_env_path(env: dict[str, str], key: str, paths: list[str]) -> None:
    existing = env.get(key, "")
    parts = [p for p in existing.split(":") if p]
    for path in paths:
        if path and os.path.isdir(path) and path not in parts:
            parts.insert(0, path)
    if parts:
        env[key] = ":".join(parts)


def env_for_row(row: dict[str, str], log_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    device_set = row["device_set"]
    runtime_backend = row["runtime_backend"]
    variant = row["variant"]
    if device_set == "nvidia":
        env["CUDA_VISIBLE_DEVICES"] = "0"
    elif device_set == "amd":
        env["HIP_VISIBLE_DEVICES"] = "0"
        env["ROCR_VISIBLE_DEVICES"] = "0"

    if variant in {"unisycl", "unisycl_iris"}:
        if runtime_backend == "cuda":
            env["CHARM_SYCL_RTS"] = "cuda"
        elif runtime_backend == "hip":
            env["CHARM_SYCL_RTS"] = "hip"
        elif runtime_backend == "iris":
            env["CHARM_SYCL_RTS"] = "IRIS"
            iris_archs = row.get("iris_archs", "").strip()
            if iris_archs:
                env["IRIS_ARCHS"] = iris_archs
            iris_policy = row.get("iris_policy", "").strip()
            if iris_policy:
                env["UNISYCL_IRIS_POLICY"] = iris_policy
        else:
            raise ValueError(f"unsupported UniSYCL runtime backend: {runtime_backend}")

    if variant in {"dpcpp", "dpcpp_manual"}:
        dpcpp_root = env.get("DPCPP_ROOT", "") or str(DPCPP_DEFAULT_ROOT)
        if dpcpp_root:
            append_env_path(env, "LD_LIBRARY_PATH", [os.path.join(dpcpp_root, "lib")])

    if variant in {"adaptivecpp", "adaptivecpp_manual"}:
        env.setdefault("ACPP_CUDA_PATH", "/opt/nvidia/hpc_sdk/Linux_x86_64/26.1/cuda/12.9")
        env.setdefault("ROCM_PATH", "/opt/rocm-7.2.2")
        env.setdefault("ACPP_ROCM_PATH", env["ROCM_PATH"])
        if device_set == "nvidia":
            env["ACPP_VISIBILITY_MASK"] = "omp;cuda"
        elif device_set == "amd":
            env["ACPP_VISIBILITY_MASK"] = "omp;hip"

    if row["benchmark"] == "kmeans":
        env["KMEANS_VALIDATE"] = "1"

    append_env_path(env, "LD_LIBRARY_PATH", NVHPC_LIB_DIRS)
    env["MULTI_BACKEND_LOG_DIR"] = str(log_dir)
    return env


def amd_runtime_preflight_issue(row: dict[str, str]) -> str | None:
    needs_rocm_access = row["variant"] in {"hip", "cuda_hip_manual", "dpcpp_manual", "adaptivecpp_manual"} or (
        row["variant"] == "unisycl" and row["runtime_backend"] == "hip"
    )
    if not needs_rocm_access:
        return None
    if os.access("/dev/kfd", os.R_OK | os.W_OK):
        return None
    return "/dev/kfd is not readable and writable for the current user; ROCm runtime access is blocked on this host"


def blank_metrics(parse_status: str = "not_available", source: str = "") -> dict[str, str]:
    return {
        "compute_only_s": "",
        "compute_metric_source": source,
        "compute_parse_status": parse_status,
        "fwd_compute_s": "",
        "inv_compute_s": "",
        "total_compute_s": "",
    }


def parse_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        return None
    return float(match.group(1))


def parse_last_csv_row(path: Path) -> dict[str, str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return rows[-1]


def parse_compute_metrics(row: dict[str, str], stdout_log: Path, run_log: Path) -> dict[str, str]:
    if not stdout_log.exists():
        return blank_metrics("stdout_missing")
    text = stdout_log.read_text(errors="replace")
    benchmark = row["benchmark"]

    if benchmark == "xsbench":
        value = parse_float(r"Average kernel execution time:\s*([0-9.eE+-]+)\s*seconds", text)
        if value is None:
            return blank_metrics("parse_fail", "xsbench_average_kernel_s")
        return {
            **blank_metrics("pass", "xsbench_average_kernel_s"),
            "compute_only_s": f"{value:.6f}",
        }

    if benchmark == "hotspot3D":
        avg_us = parse_float(r"Average kernel execution time\s+([0-9.eE+-]+)\s+\(us\)", text)
        if avg_us is None:
            return blank_metrics("parse_fail", "hotspot_avg_kernel_us_times_iterations")
        value = avg_us * hotspot_iterations(row["profile"]) * 1.0e-6
        return {
            **blank_metrics("pass", "hotspot_avg_kernel_us_times_iterations"),
            "compute_only_s": f"{value:.6f}",
        }

    if benchmark == "kmeans":
        value_ms = parse_float(r"Kmeans compute-only timing:\s*([0-9.eE+-]+)\s*ms", text)
        if value_ms is None:
            return blank_metrics("parse_fail", "kmeans_compute_only_ms")
        return {
            **blank_metrics("pass", "kmeans_compute_only_ms"),
            "compute_only_s": f"{(value_ms / 1000.0):.6f}",
        }

    if benchmark == "nbody":
        value = parse_float(r"# Compute Time \(s\)\s*:\s*([0-9.eE+-]+)", text)
        if value is None:
            return blank_metrics("parse_fail", "nbody_compute_time_s")
        return {
            **blank_metrics("pass", "nbody_compute_time_s"),
            "compute_only_s": f"{value:.6f}",
        }

    if benchmark == "cwt":
        last_row = parse_last_csv_row(run_log)
        if last_row is None:
            return blank_metrics("parse_fail", "cwt_csv_total_compute_s")
        try:
            total_compute = float(last_row["total_compute_s"])
            fwd_compute = float(last_row["fwd_compute_s"])
            inv_compute = float(last_row["inv_compute_s"])
        except (KeyError, ValueError):
            return blank_metrics("parse_fail", "cwt_csv_total_compute_s")
        return {
            **blank_metrics("pass", "cwt_csv_total_compute_s"),
            "compute_only_s": f"{total_compute:.6f}",
            "fwd_compute_s": f"{fwd_compute:.6f}",
            "inv_compute_s": f"{inv_compute:.6f}",
            "total_compute_s": f"{total_compute:.6f}",
        }

    return blank_metrics("unsupported_benchmark")


def base_record(row: dict[str, str]) -> dict[str, str]:
    return {
        "benchmark": row["benchmark"],
        "variant": row["variant"],
        "profile": row["profile"],
        "device_set": row["device_set"],
        "runtime_backend": row["runtime_backend"],
        "iris_archs": row.get("iris_archs", ""),
        "iris_policy": row.get("iris_policy", ""),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-file", type=Path, default=ROOT / "runtime_matrix.csv")
    parser.add_argument(
        "--compile-results",
        type=Path,
        default=ROOT / "results" / "latest" / "compile_results.csv",
    )
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id", default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--benchmarks", default="xsbench kmeans hotspot3D nbody cwt")
    parser.add_argument("--variants", default="cuda hip dpcpp adaptivecpp unisycl unisycl_iris cuda_hip_manual dpcpp_manual adaptivecpp_manual")
    parser.add_argument("--profiles", default="smoke aligned")
    parser.add_argument("--device-sets", default="nvidia amd heterogeneous")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    compile_rows = load_compile_results(args.compile_results)
    results_dir = args.results_root / args.run_id
    logs_dir = results_dir / "runtime_logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "runtime_results.csv"
    samples_path = results_dir / "runtime_samples.csv"
    with args.matrix_file.open(newline="") as f:
        rows = list(csv.DictReader(f))

    summary_fields = [
        "benchmark",
        "variant",
        "profile",
        "device_set",
        "runtime_backend",
        "iris_archs",
        "iris_policy",
        "status",
        "elapsed_s",
        "compute_only_s",
        "compute_metric_source",
        "compute_parse_status",
        "fwd_compute_s",
        "inv_compute_s",
        "total_compute_s",
        "artifact_path",
        "run_log",
        "stdout_log",
        "stderr_log",
        "command",
        "notes",
    ]
    sample_fields = [
        "benchmark",
        "variant",
        "profile",
        "device_set",
        "runtime_backend",
        "iris_archs",
        "iris_policy",
        "phase",
        "sample_index",
        "status",
        "elapsed_s",
        "compute_only_s",
        "compute_metric_source",
        "compute_parse_status",
        "fwd_compute_s",
        "inv_compute_s",
        "total_compute_s",
        "artifact_path",
        "run_log",
        "stdout_log",
        "stderr_log",
        "command",
        "notes",
    ]

    overall_status = 0
    with summary_path.open("w", newline="") as summary_f, samples_path.open("w", newline="") as samples_f:
        summary_writer = csv.DictWriter(summary_f, fieldnames=summary_fields)
        samples_writer = csv.DictWriter(samples_f, fieldnames=sample_fields)
        summary_writer.writeheader()
        samples_writer.writeheader()

        for row in rows:
            if row.get("enabled") != "yes":
                continue
            if not selected(row["benchmark"], args.benchmarks):
                continue
            if not selected(row["variant"], args.variants):
                continue
            if not selected(row["profile"], args.profiles):
                continue
            if not selected(row["device_set"], args.device_sets):
                continue

            record_base = base_record(row)
            compile_row = compile_rows.get((row["benchmark"], row["variant"]))
            if not compile_row or compile_row.get("status") != "pass":
                missing_status = "compile_missing"
                if compile_row and compile_row.get("status") in {"capability_unsupported", "unsupported"}:
                    missing_status = "capability_unsupported"
                summary_writer.writerow(
                    {
                        **record_base,
                        **blank_metrics(missing_status),
                        "status": missing_status,
                        "elapsed_s": "0.000000",
                        "artifact_path": compile_row.get("artifact_path", "-") if compile_row else "-",
                        "run_log": "-",
                        "stdout_log": "-",
                        "stderr_log": "-",
                        "command": "-",
                        "notes": merge_notes(row.get("notes", ""), compile_row.get("notes", "") if compile_row else "", "compile result missing or failing"),
                    }
                )
                overall_status = 1
                continue

            preflight_issue = amd_runtime_preflight_issue(row)
            if preflight_issue is not None:
                summary_writer.writerow(
                    {
                        **record_base,
                        **blank_metrics("host_access_fail"),
                        "status": "host_access_fail",
                        "elapsed_s": "0.000000",
                        "artifact_path": compile_row.get("artifact_path", "-"),
                        "run_log": "-",
                        "stdout_log": "-",
                        "stderr_log": "-",
                        "command": "-",
                        "notes": merge_notes(row.get("notes", ""), preflight_issue),
                    }
                )
                overall_status = 1
                continue

            artifact_path = Path(compile_row["artifact_path"]).resolve()
            source_dir = Path(compile_row["source_dir"]).resolve()
            row_id = ".".join(
                [
                    row["benchmark"],
                    row["variant"],
                    row["profile"],
                    row["device_set"],
                    row["runtime_backend"],
                    (row.get("iris_policy") or "default"),
                ]
            ).replace("/", "_")
            env = env_for_row(row, logs_dir)

            final_summary: dict[str, str] | None = None
            failed = False
            measured_elapsed: list[float] = []
            measured_compute: list[float] = []
            measured_fwd: list[float] = []
            measured_inv: list[float] = []
            measured_total: list[float] = []
            metric_source = ""
            metric_parse_status = ""
            measured_logs: list[str] = []
            measured_stdout: list[str] = []
            measured_stderr: list[str] = []
            for phase, sample_index in sample_plan(row["profile"]):
                sample_id = f"{row_id}.{phase}{sample_index}"
                stdout_log = logs_dir / f"{sample_id}.stdout.log"
                stderr_log = logs_dir / f"{sample_id}.stderr.log"
                run_log = logs_dir / f"{sample_id}.csv"
                cmd = [str(artifact_path), *problem_args(row["benchmark"], row["profile"], row["variant"], row["device_set"], run_log)]
                started = time.perf_counter()
                status = "pass"
                try:
                    with stdout_log.open("w") as out, stderr_log.open("w") as err:
                        rc = subprocess.run(
                            cmd,
                            cwd=source_dir if source_dir.is_dir() else artifact_path.parent,
                            env=env,
                            stdout=out,
                            stderr=err,
                            timeout=args.timeout,
                        ).returncode
                    if rc != 0:
                        status = "runtime_fail"
                except subprocess.TimeoutExpired:
                    status = "timeout"
                elapsed = time.perf_counter() - started

                metrics = parse_compute_metrics(row, stdout_log, run_log) if status == "pass" else blank_metrics(status)
                sample_record = {
                    **record_base,
                    **metrics,
                    "phase": phase,
                    "sample_index": str(sample_index),
                    "status": status,
                    "elapsed_s": f"{elapsed:.6f}",
                    "artifact_path": str(artifact_path),
                    "run_log": str(run_log),
                    "stdout_log": str(stdout_log),
                    "stderr_log": str(stderr_log),
                    "command": " ".join(cmd),
                    "notes": row.get("notes", ""),
                }
                samples_writer.writerow(sample_record)
                samples_f.flush()

                summary_status = status
                if phase == "warmup" and status != "pass":
                    summary_status = "warmup_fail"
                if summary_status != "pass":
                    final_summary = {
                        **record_base,
                        **metrics,
                        "status": summary_status,
                        "elapsed_s": f"{elapsed:.6f}",
                        "artifact_path": str(artifact_path),
                        "run_log": str(run_log),
                        "stdout_log": str(stdout_log),
                        "stderr_log": str(stderr_log),
                        "command": " ".join(cmd),
                        "notes": row.get("notes", ""),
                    }
                    overall_status = 1
                    failed = True
                    break

                if phase == "measured":
                    measured_elapsed.append(elapsed)
                    if metrics.get("compute_only_s"):
                        measured_compute.append(float(metrics["compute_only_s"]))
                    if metrics.get("fwd_compute_s"):
                        measured_fwd.append(float(metrics["fwd_compute_s"]))
                    if metrics.get("inv_compute_s"):
                        measured_inv.append(float(metrics["inv_compute_s"]))
                    if metrics.get("total_compute_s"):
                        measured_total.append(float(metrics["total_compute_s"]))
                    metric_source = metrics.get("compute_metric_source", metric_source)
                    metric_parse_status = metrics.get("compute_parse_status", metric_parse_status)
                    measured_logs.append(str(run_log))
                    measured_stdout.append(str(stdout_log))
                    measured_stderr.append(str(stderr_log))

            if final_summary is None:
                if measured_elapsed:
                    final_summary = {
                        **record_base,
                        **blank_metrics(metric_parse_status or "pass", metric_source),
                        "status": "pass",
                        "elapsed_s": mean_or_blank(measured_elapsed),
                        "compute_only_s": mean_or_blank(measured_compute),
                        "fwd_compute_s": mean_or_blank(measured_fwd),
                        "inv_compute_s": mean_or_blank(measured_inv),
                        "total_compute_s": mean_or_blank(measured_total),
                        "artifact_path": str(artifact_path),
                        "run_log": " ".join(measured_logs),
                        "stdout_log": " ".join(measured_stdout),
                        "stderr_log": " ".join(measured_stderr),
                        "command": " ".join(cmd),
                        "notes": merge_notes(row.get("notes", ""), f"measured_runs={len(measured_elapsed)}"),
                    }
                else:
                    final_summary = {
                        **record_base,
                        **blank_metrics("missing_measured_sample"),
                        "status": "runtime_fail",
                        "elapsed_s": "0.000000",
                        "artifact_path": str(artifact_path),
                        "run_log": "-",
                        "stdout_log": "-",
                        "stderr_log": "-",
                        "command": "-",
                        "notes": merge_notes(row.get("notes", ""), "no measured sample recorded"),
                    }
                    overall_status = 1
            if failed:
                final_summary["notes"] = merge_notes(final_summary["notes"], "run halted after first failing sample")

            summary_writer.writerow(final_summary)
            summary_f.flush()

    latest = args.results_root / "latest-runtime"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(results_dir.name)
    return overall_status


if __name__ == "__main__":
    raise SystemExit(main())
