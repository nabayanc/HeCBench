#!/usr/bin/env python3
"""Generate targeted Zenith mixed-backend retuning manifests."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "results" / "20260427_zenith_multibackend_retune"

BENCHMARKS = ["kmeans", "hotspot3D", "xsbench"]
PROFILES = ["small", "medium"]
POLICIES = ["depend", "ftf", "sdq"]

FIELDS = [
    "benchmark",
    "variant",
    "profile",
    "enabled",
    "device_set",
    "runtime_backend",
    "iris_archs",
    "iris_policy",
    "notes",
]


def row(benchmark: str, profile: str, policy: str) -> dict[str, str]:
    return {
        "benchmark": benchmark,
        "variant": "unisycl_iris",
        "profile": profile,
        "enabled": "yes",
        "device_set": "heterogeneous",
        "runtime_backend": "iris",
        "iris_archs": "cuda,hip",
        "iris_policy": policy,
        "notes": f"Zenith heterogeneous retune: {benchmark} {profile} {policy}",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = [row(benchmark, profile, policy) for benchmark in BENCHMARKS for profile in PROFILES for policy in POLICIES]
    write_csv(OUTDIR / "zenith_multibackend_retune_matrix.csv", rows)

    kmeans_only = [r for r in rows if r["benchmark"] == "kmeans"]
    write_csv(OUTDIR / "zenith_multibackend_retune_kmeans.csv", kmeans_only)

    hotspot_only = [r for r in rows if r["benchmark"] == "hotspot3D"]
    write_csv(OUTDIR / "zenith_multibackend_retune_hotspot3D.csv", hotspot_only)

    xsbench_only = [r for r in rows if r["benchmark"] == "xsbench"]
    write_csv(OUTDIR / "zenith_multibackend_retune_xsbench.csv", xsbench_only)


if __name__ == "__main__":
    main()
