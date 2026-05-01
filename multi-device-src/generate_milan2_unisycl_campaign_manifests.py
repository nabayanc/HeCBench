#!/usr/bin/env python3
"""Generate and promote manifest files for the Milan2 UniSYCL improvement campaign."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_BENCHMARKS = ("kmeans", "hotspot3D", "xsbench", "nbody", "cwt")
DEFAULT_COMPILER = "unisycl_iris_taskgraph"
DEFAULT_RUNTIME = "iris"
DEFAULT_POLICIES = ("ftf", "depend", "sdq")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compile_rows() -> list[dict[str, str]]:
    return [{"benchmark": bench, "compiler": DEFAULT_COMPILER} for bench in DEFAULT_BENCHMARKS]


def runtime_row(
    *,
    scaling_mode: str,
    benchmark: str,
    profile: str,
    devices: int,
    tasks_per_dev: int,
    iris_policy: str,
    compiler: str = DEFAULT_COMPILER,
    runtime: str = DEFAULT_RUNTIME,
) -> dict[str, str]:
    return {
        "scaling_mode": scaling_mode,
        "benchmark": benchmark,
        "compiler": compiler,
        "runtime": runtime,
        "iris_policy": iris_policy,
        "profile": profile,
        "devices": str(devices),
        "tasks_per_dev": str(tasks_per_dev),
    }


def grid_rows(
    *,
    benchmark: str,
    profile: str,
    scaling_modes: tuple[str, ...],
    devices: tuple[int, ...],
    tasks_per_dev_values: tuple[int, ...],
    policies: tuple[str, ...] = DEFAULT_POLICIES,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for scaling_mode in scaling_modes:
        for device_count in devices:
            for tasks_per_dev in tasks_per_dev_values:
                for policy in policies:
                    rows.append(
                        runtime_row(
                            scaling_mode=scaling_mode,
                            benchmark=benchmark,
                            profile=profile,
                            devices=device_count,
                            tasks_per_dev=tasks_per_dev,
                            iris_policy=policy,
                        )
                    )
    return rows


def generate_initial_manifests(output_dir: Path) -> None:
    compile_manifest = output_dir / "compile_manifest.csv"
    write_csv(compile_manifest, ["benchmark", "compiler"], compile_rows())

    write_csv(
        output_dir / "kmeans_small.csv",
        ["scaling_mode", "benchmark", "compiler", "runtime", "iris_policy", "profile", "devices", "tasks_per_dev"],
        grid_rows(
            benchmark="kmeans",
            profile="small",
            scaling_modes=("strong", "weak"),
            devices=(1, 2, 4, 6),
            tasks_per_dev_values=(1, 2, 4, 8),
        ),
    )

    write_csv(
        output_dir / "hotspot3D_small.csv",
        ["scaling_mode", "benchmark", "compiler", "runtime", "iris_policy", "profile", "devices", "tasks_per_dev"],
        grid_rows(
            benchmark="hotspot3D",
            profile="small",
            scaling_modes=("strong", "weak"),
            devices=(1, 2, 4, 6),
            tasks_per_dev_values=(1, 2, 4),
        ),
    )

    write_csv(
        output_dir / "xsbench_stability.csv",
        ["scaling_mode", "benchmark", "compiler", "runtime", "iris_policy", "profile", "devices", "tasks_per_dev"],
        grid_rows(
            benchmark="xsbench",
            profile="small",
            scaling_modes=("strong", "weak"),
            devices=(2, 4),
            tasks_per_dev_values=(1, 2, 4, 8),
        ),
    )

    write_csv(
        output_dir / "nbody_focus.csv",
        ["scaling_mode", "benchmark", "compiler", "runtime", "iris_policy", "profile", "devices", "tasks_per_dev"],
        grid_rows(
            benchmark="nbody",
            profile="medium",
            scaling_modes=("strong", "weak"),
            devices=(2, 4, 6),
            tasks_per_dev_values=(1,),
        ),
    )

    write_csv(
        output_dir / "cwt_compile_manifest.csv",
        ["benchmark", "compiler"],
        [
            {"benchmark": "cwt", "compiler": "unisycl"},
            {"benchmark": "cwt", "compiler": "unisycl_iris_taskgraph"},
        ],
    )


def load_runtime_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def group_candidate_rows(rows: list[dict[str, str]], benchmark: str) -> dict[tuple[str, str], list[dict[str, str]]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("benchmark") != benchmark:
            continue
        if row.get("compiler") != DEFAULT_COMPILER:
            continue
        if row.get("profile") != "small":
            continue
        key = (row.get("tasks_per_dev", ""), row.get("iris_policy", ""))
        groups[key].append(row)
    return groups


def rows_cover_expected_space(rows: list[dict[str, str]], devices: tuple[int, ...]) -> bool:
    expected = {
        ("strong", str(device_count))
        for device_count in devices
    } | {
        ("weak", str(device_count))
        for device_count in devices
    }
    observed = {
        ((row.get("scaling_mode", "") or "strong"), row.get("devices", ""))
        for row in rows
        if row.get("status") == "pass"
    }
    return expected.issubset(observed)


def median_wall(row: dict[str, str]) -> float:
    value = row.get("pass_wall_seconds_median") or row.get("wall_seconds") or "inf"
    try:
        return float(value)
    except ValueError:
        return float("inf")


def select_promotions(rows: list[dict[str, str]], benchmark: str, limit: int) -> list[tuple[str, str]]:
    device_space = (1, 2, 4, 6)
    candidates: list[tuple[float, float, tuple[str, str]]] = []
    for key, grouped_rows in group_candidate_rows(rows, benchmark).items():
        if not rows_cover_expected_space(grouped_rows, device_space):
            continue
        weak4 = min(
            (
                median_wall(row)
                for row in grouped_rows
                if row.get("scaling_mode") == "weak" and row.get("devices") == "4" and row.get("status") == "pass"
            ),
            default=float("inf"),
        )
        weak2 = min(
            (
                median_wall(row)
                for row in grouped_rows
                if row.get("scaling_mode") == "weak" and row.get("devices") == "2" and row.get("status") == "pass"
            ),
            default=float("inf"),
        )
        candidates.append((weak4, weak2, key))
    candidates.sort()
    return [key for _, _, key in candidates[:limit]]


def write_promoted_manifest(
    output_path: Path,
    benchmark: str,
    promotions: list[tuple[str, str]],
    profile: str,
    devices: tuple[int, ...],
) -> None:
    rows: list[dict[str, str]] = []
    for tasks_per_dev, iris_policy in promotions:
        for scaling_mode in ("strong", "weak"):
            for device_count in devices:
                rows.append(
                    runtime_row(
                        scaling_mode=scaling_mode,
                        benchmark=benchmark,
                        profile=profile,
                        devices=device_count,
                        tasks_per_dev=int(tasks_per_dev),
                        iris_policy=iris_policy,
                    )
                )
    write_csv(
        output_path,
        ["scaling_mode", "benchmark", "compiler", "runtime", "iris_policy", "profile", "devices", "tasks_per_dev"],
        rows,
    )


def write_repeat_manifest(
    output_path: Path,
    benchmark: str,
    tasks_per_dev: str,
    iris_policy: str,
    points: list[tuple[str, str, int]],
) -> None:
    rows = [
        runtime_row(
            scaling_mode=scaling_mode,
            benchmark=benchmark,
            profile=profile,
            devices=device_count,
            tasks_per_dev=int(tasks_per_dev),
            iris_policy=iris_policy,
        )
        for scaling_mode, profile, device_count in points
    ]
    write_csv(
        output_path,
        ["scaling_mode", "benchmark", "compiler", "runtime", "iris_policy", "profile", "devices", "tasks_per_dev"],
        rows,
    )


def promote(output_dir: Path, runtime_csv: Path, benchmark: str, limit: int) -> None:
    rows = load_runtime_rows(runtime_csv)
    promotions = select_promotions(rows, benchmark, limit)
    if not promotions:
        raise SystemExit(f"no promotable small-profile configurations found for {benchmark}")

    write_promoted_manifest(output_dir / f"{benchmark}_medium.csv", benchmark, promotions, "medium", (1, 2, 4, 6))

    best_tasks_per_dev, best_policy = promotions[0]
    if benchmark == "kmeans":
        points = [("weak", "small", 4), ("weak", "medium", 2), ("strong", "medium", 2)]
    elif benchmark == "hotspot3D":
        points = [("weak", "small", 2), ("strong", "small", 4), ("weak", "medium", 2)]
    else:
        points = [("weak", "small", 2)]
    write_repeat_manifest(output_dir / f"{benchmark}_repeats.csv", benchmark, best_tasks_per_dev, best_policy, points)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    gen = subparsers.add_parser("generate")
    gen.add_argument("--output-dir", type=Path, required=True)

    promote_parser = subparsers.add_parser("promote")
    promote_parser.add_argument("--output-dir", type=Path, required=True)
    promote_parser.add_argument("--runtime-csv", type=Path, required=True)
    promote_parser.add_argument("--benchmark", choices=("kmeans", "hotspot3D"), required=True)
    promote_parser.add_argument("--limit", type=int, default=2)

    args = parser.parse_args()

    if args.cmd == "generate":
        generate_initial_manifests(args.output_dir)
        return 0
    if args.cmd == "promote":
        promote(args.output_dir, args.runtime_csv, args.benchmark, args.limit)
        return 0
    raise SystemExit(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
