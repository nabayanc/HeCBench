#!/usr/bin/env python3
"""Harness-level launcher for awkward manual mixed-backend baselines.

This intentionally keeps orchestration outside the benchmark source: the goal is
to capture the burden of driving two backend-specific implementations explicitly
before the source-level mixed implementations are promoted to final runs.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def split_args(argv: list[str]) -> tuple[list[str], str | None]:
    if "--csv" not in argv:
        return argv, None
    idx = argv.index("--csv")
    if idx + 1 >= len(argv):
        return argv, None
    args = list(argv)
    csv_path = args[idx + 1]
    return args, csv_path


def apply_env_overrides(env: dict[str, str], overrides: list[str]) -> None:
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"environment override must be KEY=VALUE, got {override!r}")
        key, value = override.split("=", 1)
        env[key] = value


def backend_env(base: dict[str, str], backend: str, overrides: list[str]) -> dict[str, str]:
    env = dict(base)
    if backend == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    elif backend == "hip":
        env["HIP_VISIBLE_DEVICES"] = env.get("HIP_VISIBLE_DEVICES", "0")
        env["ROCR_VISIBLE_DEVICES"] = env.get("ROCR_VISIBLE_DEVICES", "0")
    apply_env_overrides(env, overrides)
    return env


def run_child(label: str, exe: Path, args: list[str], cwd: Path, env_overrides: list[str]) -> tuple[int, float, str, str]:
    started = time.perf_counter()
    proc = subprocess.run(
        [str(exe), *args],
        cwd=cwd,
        env=backend_env(os.environ, label, env_overrides),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    elapsed = time.perf_counter() - started
    print(f"===== manual mixed backend: {label} begin =====")
    print(proc.stdout, end="")
    print(f"===== manual mixed backend: {label} end rc={proc.returncode} elapsed_s={elapsed:.6f} =====")
    if proc.stderr:
        print(f"===== manual mixed backend: {label} stderr begin =====", file=sys.stderr)
        print(proc.stderr, end="", file=sys.stderr)
        print(f"===== manual mixed backend: {label} stderr end =====", file=sys.stderr)
    return proc.returncode, elapsed, proc.stdout, proc.stderr


def parse_first(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, re.MULTILINE)
    return float(match.group(1)) if match else None


def parse_last_csv(path: Path) -> dict[str, str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def emit_combined_metric(benchmark: str, outputs: list[str], csv_paths: list[Path], aggregate_csv: str | None) -> None:
    text = "\n".join(outputs)
    if benchmark == "xsbench":
        values = [v for v in (parse_first(r"Average kernel execution time:\s*([0-9.eE+-]+)\s*seconds", o) for o in outputs) if v is not None]
        if values:
            print(f"Average kernel execution time: {sum(values):.6f} seconds")
    elif benchmark == "hotspot3D":
        values = [v for v in (parse_first(r"Average kernel execution time\s+([0-9.eE+-]+)\s+\(us\)", o) for o in outputs) if v is not None]
        if values:
            print(f"Average kernel execution time {sum(values):.6f} (us)")
    elif benchmark == "kmeans":
        values = [v for v in (parse_first(r"Kmeans compute-only timing:\s*([0-9.eE+-]+)\s*ms", o) for o in outputs) if v is not None]
        if values:
            print(f"Kmeans compute-only timing: {sum(values):.6f} ms")
    elif benchmark == "nbody":
        values = [v for v in (parse_first(r"# Compute Time \(s\)\s*:\s*([0-9.eE+-]+)", o) for o in outputs) if v is not None]
        if values:
            print(f"# Compute Time (s) : {sum(values):.6f}")
    elif benchmark == "cwt" and aggregate_csv:
        rows = [row for row in (parse_last_csv(p) for p in csv_paths) if row]
        if rows:
            keys = list(rows[0].keys())
            merged = dict(rows[0])
            for key in ("fwd_compute_s", "inv_compute_s", "total_compute_s", "elapsed_s"):
                if key in merged:
                    try:
                        merged[key] = f"{sum(float(row.get(key, 0.0)) for row in rows):.9f}"
                    except ValueError:
                        pass
            Path(aggregate_csv).parent.mkdir(parents=True, exist_ok=True)
            with Path(aggregate_csv).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerow(merged)
    print("Manual mixed backend validation: both backend executions completed")
    if "Verification checksum:" in text:
        print("Manual mixed backend validation: XSBench checksum observed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--cuda-exe", type=Path, required=True)
    parser.add_argument("--hip-exe", type=Path, required=True)
    parser.add_argument("--cuda-cwd", type=Path, required=True)
    parser.add_argument("--hip-cwd", type=Path, required=True)
    parser.add_argument("--cuda-env", action="append", default=[])
    parser.add_argument("--hip-env", action="append", default=[])
    parser.add_argument("benchmark_args", nargs=argparse.REMAINDER)
    ns = parser.parse_args()

    raw_args = list(ns.benchmark_args)
    if raw_args and raw_args[0] == "--":
        raw_args = raw_args[1:]
    args, aggregate_csv = split_args(raw_args)
    cuda_args = list(args)
    hip_args = list(args)
    csv_paths: list[Path] = []
    if aggregate_csv:
        for label, target in (("cuda", cuda_args), ("hip", hip_args)):
            idx = target.index("--csv")
            child_csv = Path(aggregate_csv).with_suffix(f".{label}.csv")
            target[idx + 1] = str(child_csv)
            csv_paths.append(child_csv)

    rc_cuda, _, out_cuda, _ = run_child("cuda", ns.cuda_exe, cuda_args, ns.cuda_cwd, ns.cuda_env)
    rc_hip, _, out_hip, _ = run_child("hip", ns.hip_exe, hip_args, ns.hip_cwd, ns.hip_env)
    emit_combined_metric(ns.benchmark, [out_cuda, out_hip], csv_paths, aggregate_csv)
    return 0 if rc_cuda == 0 and rc_hip == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
