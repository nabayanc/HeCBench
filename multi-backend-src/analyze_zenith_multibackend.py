#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 9.6,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

BENCHMARKS = ["xsbench", "kmeans", "hotspot3D", "nbody", "cwt"]
BENCH_LABELS = {
    "xsbench": "XSBench",
    "kmeans": "K-means",
    "hotspot3D": "Hotspot3D",
    "nbody": "N-body",
    "cwt": "CWT",
}
PROFILES = ["aligned"]
TEXT_EXTS = {".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".sycl", ".ipp", ".tpp", ".inl"}

VARIANT_ORDER = [
    "cuda_native",
    "hip_native",
    "dpcpp_nvidia",
    "adaptivecpp_nvidia",
    "unisycl_cuda",
    "unisycl_hip",
    "unisycl_iris",
    "cuda_hip_manual",
    "dpcpp_manual",
    "adaptivecpp_manual",
]

VARIANT_LABELS = {
    "cuda_native": "CUDA",
    "hip_native": "HIP",
    "dpcpp_nvidia": "DPC++",
    "adaptivecpp_nvidia": "AdaptiveCpp",
    "unisycl_cuda": "UniSYCL CUDA",
    "unisycl_hip": "UniSYCL HIP",
    "unisycl_iris": "UniSYCL+IRIS",
    "cuda_hip_manual": "CUDA+HIP manual",
    "dpcpp_manual": "DPC++ manual",
    "adaptivecpp_manual": "AdaptiveCpp manual",
}

DIRECTORY_MAP = {
    "xsbench": {
        "native_split": ["xsbench-cuda", "xsbench-hip"],
        "dpcpp": ["xsbench-sycl"],
        "adaptivecpp": ["xsbench-sycl"],
        "unisycl": ["xsbench-usy"],
        "unisycl_iris_delta": ["xsbench-usy-iris"],
    },
    "kmeans": {
        "native_split": ["kmeans-cuda", "kmeans-hip"],
        "dpcpp": ["kmeans-sycl"],
        "adaptivecpp": ["kmeans-sycl"],
        "unisycl": ["kmeans-usy"],
        "unisycl_iris_delta": ["kmeans-usy-iris"],
    },
    "hotspot3D": {
        "native_split": ["hotspot3D-cuda", "hotspot3D-hip"],
        "dpcpp": ["hotspot3D-sycl"],
        "adaptivecpp": ["hotspot3D-sycl"],
        "unisycl": ["hotspot3D-usy"],
        "unisycl_iris_delta": ["hotspot3D-usy-iris"],
    },
    "nbody": {
        "native_split": ["nbody-cuda", "nbody-hip"],
        "dpcpp": ["nbody-sycl"],
        "adaptivecpp": ["nbody-sycl"],
        "unisycl": ["nbody-usy"],
        "unisycl_iris_delta": ["nbody-usy-iris"],
    },
    "cwt": {
        "native_split": ["cwt-cuda", "cwt-hip"],
        "dpcpp": ["cwt-sycl"],
        "adaptivecpp": ["cwt-sycl"],
        "unisycl": ["cwt-usy"],
        "unisycl_iris_delta": ["cwt-usy-iris"],
    },
}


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
    if variant == "cuda_hip_manual":
        return "cuda_hip_manual"
    if variant == "dpcpp_manual":
        return "dpcpp_manual"
    if variant == "adaptivecpp_manual":
        return "adaptivecpp_manual"
    raise ValueError(f"unrecognized row shape: {row}")


def load_equivalence_status(path: Path | None) -> dict[tuple[str, str, str], str]:
    if path is None or not path.exists():
        return {}
    result: dict[tuple[str, str, str], str] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            result[(row["profile"], row["benchmark"], row["variant_key"])] = row["equivalence_status"]
    return result


def load_runtime_results(path: Path, equivalence: dict[tuple[str, str, str], str] | None = None) -> dict[tuple[str, str], dict[str, dict[str, float | str]]]:
    result: dict[tuple[str, str], dict[str, dict[str, float | str]]] = defaultdict(dict)
    equivalence = equivalence or {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] != "pass":
                continue
            key = row_variant_key(row)
            eq_status = equivalence.get((row["profile"], row["benchmark"], key), "validated")
            if eq_status not in {"validated", "unchecked"}:
                continue
            compute_s = float(row["compute_only_s"]) if row.get("compute_only_s") else math.nan
            result[(row["profile"], row["benchmark"])][key] = {
                "wall_s": float(row["elapsed_s"]),
                "compute_s": compute_s,
                "notes": row.get("notes", ""),
            }
    return result


def _logical_makefile_lines(path: Path) -> list[str]:
    logical: list[str] = []
    current = ""
    for line in path.read_text(errors="ignore").splitlines():
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            current += stripped[:-1] + " "
            continue
        logical.append((current + stripped).strip())
        current = ""
    if current.strip():
        logical.append(current.strip())
    return logical


def _makefile_entry_sources(directory: Path) -> list[Path]:
    makefile = directory / "Makefile"
    if not makefile.exists():
        return []
    entries: list[str] = []
    for line in _logical_makefile_lines(makefile):
        match = re.match(r"([A-Za-z0-9_]+)\s*[:?+]?=\s*(.*)", line)
        if not match:
            continue
        var, value = match.groups()
        if var == "source" or var.endswith("_SRCS"):
            entries.extend(tok for tok in value.split() if Path(tok).suffix in TEXT_EXTS)
    if entries:
        return [directory / entry for entry in entries if (directory / entry).exists()]

    # Some native HIP/CUDA makefiles enumerate implementation files only through
    # explicit object rules rather than source variables. Fall back to those rule
    # prerequisites so build-closure counting still reflects the implemented code.
    inferred: set[Path] = set()
    for line in _logical_makefile_lines(makefile):
        if ":" not in line:
            continue
        target_part, dep_part = line.split(":", 1)
        targets = target_part.split()
        if not targets or any("%" in target for target in targets):
            continue
        for tok in dep_part.split():
            if Path(tok).suffix not in TEXT_EXTS:
                continue
            candidate = directory / tok
            if candidate.exists():
                inferred.add(candidate)
    return sorted(inferred)


def _included_local_paths(path: Path) -> list[Path]:
    include_re = re.compile(r'^\s*#include\s+"([^"]+)"')
    included: list[Path] = []
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return included
    for line in lines:
        match = include_re.match(line)
        if not match:
            continue
        candidate = (path.parent / match.group(1)).resolve()
        if candidate.exists() and ROOT in candidate.parents:
            included.append(candidate)
    return included


def build_closure_paths(directory: Path) -> list[Path]:
    entries = _makefile_entry_sources(directory)
    if not entries:
        return []
    seen: set[Path] = set()
    stack = list(entries)
    while stack:
        path = stack.pop()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        for inc in _included_local_paths(path):
            if inc not in seen:
                stack.append(inc)
    return sorted(seen)


def implementation_lines(path: Path) -> list[str]:
    text = path.read_text(errors="replace")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return [
        line
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("//") and not line.strip().startswith("#!")
    ]


def count_text_lines(directory: Path) -> tuple[int, int]:
    files = build_closure_paths(directory)
    return len(files), sum(len(implementation_lines(path)) for path in files)


def count_file_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return len(implementation_lines(path))


def mixed_driver_lines() -> int:
    return count_file_lines(ROOT / "manual_mixed_launcher.py")


def makefile_lines(directory: Path) -> int:
    return count_file_lines(directory / "Makefile")


def development_rows() -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for bench in BENCHMARKS:
        entry = DIRECTORY_MAP[bench]
        native_files = native_lines = 0
        native_detail: list[tuple[int, int]] = []
        for dirname in entry["native_split"]:
            if (ROOT / dirname).exists():
                fcount, lcount = count_text_lines(ROOT / dirname)
                native_files += fcount
                native_lines += lcount
                native_detail.append((fcount, lcount))

        dpcpp_files, dpcpp_lines = (0, 0)
        for dirname in entry["dpcpp"]:
            if (ROOT / dirname).exists():
                fcount, lcount = count_text_lines(ROOT / dirname)
                dpcpp_files += fcount
                dpcpp_lines += lcount

        adaptivecpp_files, adaptivecpp_lines = (0, 0)
        for dirname in entry["adaptivecpp"]:
            if (ROOT / dirname).exists():
                fcount, lcount = count_text_lines(ROOT / dirname)
                adaptivecpp_files += fcount
                adaptivecpp_lines += lcount

        usy_files, usy_lines = (0, 0)
        for dirname in entry["unisycl"]:
            if (ROOT / dirname).exists():
                fcount, lcount = count_text_lines(ROOT / dirname)
                usy_files += fcount
                usy_lines += lcount

        iris_files, iris_lines = (0, 0)
        for dirname in entry["unisycl_iris_delta"]:
            if (ROOT / dirname).exists():
                fcount, lcount = count_text_lines(ROOT / dirname)
                iris_files += fcount
                iris_lines += lcount
        iris_delta_files = max(0, iris_files - usy_files)
        iris_delta_lines = iris_lines - usy_lines
        native_added_files = native_detail[1][0] if len(native_detail) > 1 else 0
        native_added_lines = native_detail[1][1] if len(native_detail) > 1 else 0
        driver_lines = mixed_driver_lines()
        dpcpp_build_lines = sum(makefile_lines(ROOT / dirname) for dirname in entry["dpcpp"])
        adaptivecpp_build_lines = sum(makefile_lines(ROOT / dirname) for dirname in entry["adaptivecpp"])

        rows.append(
            {
                "benchmark": bench,
                "native_split_files": native_files,
                "native_split_lines": native_lines,
                "native_added_files": native_added_files + 1,
                "native_added_lines": native_added_lines + driver_lines,
                "dpcpp_files": dpcpp_files,
                "dpcpp_lines": dpcpp_lines,
                "dpcpp_added_files": 2,
                "dpcpp_added_lines": dpcpp_build_lines + driver_lines,
                "adaptivecpp_files": adaptivecpp_files,
                "adaptivecpp_lines": adaptivecpp_lines,
                "adaptivecpp_added_files": 2,
                "adaptivecpp_added_lines": adaptivecpp_build_lines + driver_lines,
                "unisycl_files": usy_files,
                "unisycl_lines": usy_lines,
                "unisycl_iris_files": iris_files,
                "unisycl_iris_lines": iris_lines,
                "unisycl_iris_delta_files": iris_delta_files,
                "unisycl_iris_delta_lines": iris_delta_lines,
                "unisycl_iris_added_files": iris_delta_files,
                "unisycl_iris_added_lines": iris_delta_lines,
                "native_cuda_hip_complete": "yes",
                "dpcpp_available": "yes",
                "unisycl_cuda_hip_available": "yes",
                "unisycl_iris_heterogeneous": "yes",
            }
        )
    return rows


def geometric_mean(values: list[float]) -> float:
    vals = [v for v in values if v > 0]
    if not vals:
        return math.nan
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def comparison_rows(runtime: dict[tuple[str, str], dict[str, dict[str, float | str]]]) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    for profile in PROFILES:
        for bench in BENCHMARKS:
            data = runtime[(profile, bench)]
            native_candidates = [k for k in ("cuda_native", "hip_native") if k in data]
            best_native_wall = min((data[k]["wall_s"] for k in native_candidates), default=math.nan)
            best_native_compute = min((data[k]["compute_s"] for k in native_candidates), default=math.nan)
            best_unisycl_single_wall = min(
                (data[k]["wall_s"] for k in ("unisycl_cuda", "unisycl_hip") if k in data),
                default=math.nan,
            )
            best_unisycl_single_compute = min(
                (data[k]["compute_s"] for k in ("unisycl_cuda", "unisycl_hip") if k in data),
                default=math.nan,
            )
            iris = data.get("unisycl_iris")
            rows.append(
                {
                    "profile": profile,
                    "benchmark": bench,
                    "best_native_wall_s": best_native_wall,
                    "best_native_compute_s": best_native_compute,
                    "best_unisycl_single_wall_s": best_unisycl_single_wall,
                    "best_unisycl_single_compute_s": best_unisycl_single_compute,
                    "unisycl_iris_wall_s": iris["wall_s"] if iris else math.nan,
                    "unisycl_iris_compute_s": iris["compute_s"] if iris else math.nan,
                    "iris_vs_best_native_wall_ratio": (iris["wall_s"] / best_native_wall) if iris and best_native_wall > 0 else math.nan,
                    "iris_vs_best_native_compute_ratio": (iris["compute_s"] / best_native_compute) if iris and best_native_compute > 0 else math.nan,
                    "iris_vs_best_unisycl_single_wall_ratio": (iris["wall_s"] / best_unisycl_single_wall) if iris and best_unisycl_single_wall > 0 else math.nan,
                    "iris_vs_best_unisycl_single_compute_ratio": (iris["compute_s"] / best_unisycl_single_compute) if iris and best_unisycl_single_compute > 0 else math.nan,
                }
            )
    return rows


def construction_rows() -> list[dict[str, str]]:
    return [
        {
            "implementation_class": "CUDA+HIP manual",
            "source_model": "two native source families",
            "kernel_model": "duplicate CUDA and HIP kernels",
            "build_model": "separate backend builds",
            "queue_model": "manual CUDA/HIP handles",
            "scheduling_model": "manual host orchestration",
            "paper_status": "required apples-to-apples baseline; pending implementation",
        },
        {
            "implementation_class": "DPC++ manual",
            "source_model": "one SYCL source family",
            "kernel_model": "same source compiled for each target",
            "build_model": "CUDA and AMD targets if supported",
            "queue_model": "multiple SYCL device queues",
            "scheduling_model": "manual host orchestration",
            "paper_status": "capability-dependent on installed DPC++",
        },
        {
            "implementation_class": "AdaptiveCpp manual",
            "source_model": "one SYCL source family",
            "kernel_model": "same source compiled for each target",
            "build_model": "CUDA and AMD targets if supported",
            "queue_model": "multiple SYCL device queues",
            "scheduling_model": "manual host orchestration",
            "paper_status": "capability-dependent on installed AdaptiveCpp",
        },
        {
            "implementation_class": "UniSYCL+IRIS",
            "source_model": "one UniSYCL source family",
            "kernel_model": "one task-graph source over an abstract device",
            "build_model": "single UniSYCL build reused across backends",
            "queue_model": "one abstract device queue",
            "scheduling_model": "IRIS-managed cuda,hip scheduling",
            "paper_status": "implemented primary toolchain",
        },
    ]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def runtime_table_rows(runtime: dict[tuple[str, str], dict[str, dict[str, float | str]]], metric: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for profile in PROFILES:
        for bench in BENCHMARKS:
            out: dict[str, object] = {"profile": profile, "benchmark": bench}
            data = runtime[(profile, bench)]
            for key in VARIANT_ORDER:
                out[VARIANT_LABELS[key]] = data.get(key, {}).get(metric, "")
            rows.append(out)
    return rows


def plot_profile(runtime: dict[tuple[str, str], dict[str, dict[str, float | str]]], profile: str, metric: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.15), constrained_layout=False, sharey=True)
    colors = {
        "cuda_native": "#1f5c99",
        "hip_native": "#6a4c93",
        "dpcpp_nvidia": "#c46a00",
        "adaptivecpp_nvidia": "#2e8b57",
        "unisycl_cuda": "#d66a6f",
        "unisycl_hip": "#c44e52",
        "unisycl_iris": "#8f1d2c",
        "cuda_hip_manual": "#34495e",
        "dpcpp_manual": "#c46a00",
        "adaptivecpp_manual": "#2e8b57",
    }
    hatches = {
        "cuda_native": "",
        "hip_native": "",
        "dpcpp_nvidia": "///",
        "adaptivecpp_nvidia": "\\\\\\",
        "unisycl_cuda": "",
        "unisycl_hip": "",
        "unisycl_iris": "..",
        "cuda_hip_manual": "xx",
        "dpcpp_manual": "///",
        "adaptivecpp_manual": "\\\\\\",
    }
    edges = {
        "cuda_native": "#163f6b",
        "hip_native": "#4d376e",
        "dpcpp_nvidia": "#7f4700",
        "adaptivecpp_nvidia": "#1f5e3b",
        "unisycl_cuda": "#8f4348",
        "unisycl_hip": "#8f4348",
        "unisycl_iris": "#661520",
        "cuda_hip_manual": "#1f2d3a",
        "dpcpp_manual": "#7f4700",
        "adaptivecpp_manual": "#1f5e3b",
    }
    groups = [
        ("NVIDIA backend", ["cuda_native", "dpcpp_nvidia", "adaptivecpp_nvidia", "unisycl_cuda"]),
        ("AMD backend", ["hip_native", "unisycl_hip"]),
        ("Mixed CUDA+HIP", ["cuda_hip_manual", "dpcpp_manual", "adaptivecpp_manual", "unisycl_iris"]),
    ]
    x = np.arange(len(BENCHMARKS))
    benchmark_fastest: dict[str, float] = {}
    for bench in BENCHMARKS:
        values = []
        for variant in VARIANT_ORDER:
            value = runtime[(profile, bench)].get(variant, {}).get(metric, math.nan)
            if not math.isnan(float(value)):
                values.append(float(value))
        benchmark_fastest[bench] = min(values) if values else math.nan
    for ax, (title, keys) in zip(axes, groups):
        width = 0.18 if len(keys) >= 4 else 0.25 if len(keys) == 3 else 0.32
        offsets = np.linspace(-(len(keys) - 1) / 2, (len(keys) - 1) / 2, len(keys)) * width
        for off, key in zip(offsets, keys):
            vals = []
            for bench in BENCHMARKS:
                value = runtime[(profile, bench)].get(key, {}).get(metric, math.nan)
                fastest = benchmark_fastest.get(bench, math.nan)
                if math.isnan(float(value)) or math.isnan(fastest) or fastest <= 0.0:
                    vals.append(math.nan)
                else:
                    vals.append(float(value) / fastest)
            ax.bar(
                x + off,
                vals,
                width=width * 0.96,
                color=colors[key],
                edgecolor=edges[key],
                linewidth=0.65,
                hatch=hatches[key],
                label=VARIANT_LABELS[key],
            )
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([BENCH_LABELS[bench] for bench in BENCHMARKS], rotation=20, ha="right")
        ax.tick_params(axis="y")
        ax.grid(axis="y", linestyle=":", alpha=0.35)
        ax.axhline(1.0, color="#777777", linestyle="--", linewidth=0.9)
    ylabel = "runtime / fastest" if metric == "wall_s" else "compute time / fastest"
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    handles2, labels2 = axes[1].get_legend_handles_labels()
    handles3, labels3 = axes[2].get_legend_handles_labels()
    all_handles = handles + handles2 + handles3
    all_labels = labels + labels2 + labels3
    dedup_handles: list[object] = []
    dedup_labels: list[str] = []
    seen_labels: set[str] = set()
    for handle, label in zip(all_handles, all_labels):
        if label in seen_labels:
            continue
        seen_labels.add(label)
        dedup_handles.append(handle)
        dedup_labels.append(label)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.18, top=0.80, wspace=0.14)
    fig.legend(
        dedup_handles,
        dedup_labels,
        ncol=4,
        loc="upper center",
        frameon=False,
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.985),
        columnspacing=1.0,
        handlelength=1.4,
    )
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def plot_development(dev_rows: list[dict[str, str | int]], out_path: Path) -> None:
    labels = BENCHMARKS
    native = [int(r["native_added_lines"]) for r in dev_rows]
    dpcpp = [int(r["dpcpp_added_lines"]) for r in dev_rows]
    adaptivecpp = [int(r["adaptivecpp_added_lines"]) for r in dev_rows]
    iris = [int(r["unisycl_iris_added_lines"]) for r in dev_rows]

    x = np.arange(len(labels))
    w = 0.18
    offsets = [-1.5, -0.5, 0.5, 1.5]
    fig, ax = plt.subplots(figsize=(3.45, 2.95), constrained_layout=True)

    ax.bar(x + offsets[0] * w, native, w, color="#1f5c99", edgecolor="#163f6b", linewidth=0.55, label="CUDA+HIP")
    ax.bar(
        x + offsets[1] * w,
        dpcpp,
        w,
        color="#c46a00",
        edgecolor="#7f4700",
        linewidth=0.65,
        hatch="///",
        label="DPC++",
    )
    ax.bar(
        x + offsets[2] * w,
        adaptivecpp,
        w,
        color="#2e8b57",
        edgecolor="#1f5e3b",
        linewidth=0.65,
        hatch="\\\\\\",
        label="AdaptiveCpp",
    )
    ax.bar(
        x + offsets[3] * w,
        iris,
        w,
        color="#b12a34",
        edgecolor="#661520",
        linewidth=0.65,
        hatch="..",
        label="UniSYCL+IRIS",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([BENCH_LABELS.get(label, label) if "BENCH_LABELS" in globals() else label for label in labels], rotation=18, ha="right")
    ax.set_ylabel("Added mixed-backend lines")
    ax.tick_params(axis="y")
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.26))
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def summarize_markdown(
    out_path: Path,
    runtime: dict[tuple[str, str], dict[str, dict[str, float | str]]],
    dev_rows: list[dict[str, str | int]],
    comp_rows: list[dict[str, str | float]],
) -> None:
    lines: list[str] = []
    lines.append("# Zenith Multi-Backend Analysis")
    lines.append("")
    lines.append("## Development Model")
    lines.append("")
    lines.append("| Benchmark | CUDA+HIP LOC | DPC++ LOC | AdaptiveCpp LOC | UniSYCL LOC | UniSYCL+IRIS Delta LOC | Native CUDA+HIP Complete? | UniSYCL Heterogeneous? |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for row in dev_rows:
        lines.append(
            f"| {row['benchmark']} | {row['native_split_lines']} | {row['dpcpp_lines']} | {row['adaptivecpp_lines']} | {row['unisycl_lines']} | {row['unisycl_iris_delta_lines']} | {row['native_cuda_hip_complete']} | {row['unisycl_iris_heterogeneous']} |"
        )
    lines.append("")
    lines.append("Interpretation:")
    lines.append("- `CUDA+HIP` counts the implemented build closure across separate native CUDA and HIP benchmark variants.")
    lines.append("- `DPC++` and `AdaptiveCpp` currently count the same implemented SYCL source family on Zenith.")
    lines.append("- `UniSYCL` counts the single portable implementation closure used for both CUDA and HIP backends.")
    lines.append("- `UniSYCL+IRIS delta` counts the extra wrapper/launch-side build closure needed to enable heterogeneous `cuda,hip` execution.")
    lines.append("- `Compute-only` values mix explicit instrumentation (K-means, N-body, CWT) with benchmark-reported kernel-time proxies (XSBench, Hotspot3D), so wall-time remains the primary end-to-end comparison metric.")
    lines.append("")
    lines.append("## Multi-Backend Construction Classes")
    lines.append("")
    lines.append("| Class | Source model | Queue model | Scheduling | Status |")
    lines.append("| --- | --- | --- | --- | --- |")
    for row in construction_rows():
        lines.append(
            f"| {row['implementation_class']} | {row['source_model']} | {row['queue_model']} | {row['scheduling_model']} | {row['paper_status']} |"
        )
    lines.append("")

    for profile in PROFILES:
        lines.append(f"## {profile.title()} Runtime Summary")
        lines.append("")
        variant_headers = [VARIANT_LABELS[key] for key in VARIANT_ORDER]
        lines.append("| Benchmark | " + " | ".join(variant_headers) + " |")
        lines.append("| --- |" + " ---: |" * len(variant_headers))
        for bench in BENCHMARKS:
            data = runtime[(profile, bench)]
            values = []
            for key in VARIANT_ORDER:
                val = data.get(key, {}).get("wall_s", math.nan)
                values.append("-" if not isinstance(val, float) or math.isnan(val) else f"{val:.3f}")
            lines.append(f"| {bench} | {' | '.join(values)} |")
        lines.append("")
        compute_headers = [f"{VARIANT_LABELS[key]} compute" for key in VARIANT_ORDER]
        lines.append("| Benchmark | " + " | ".join(compute_headers) + " |")
        lines.append("| --- |" + " ---: |" * len(compute_headers))
        for bench in BENCHMARKS:
            data = runtime[(profile, bench)]
            values = []
            for key in VARIANT_ORDER:
                val = data.get(key, {}).get("compute_s", math.nan)
                values.append("-" if not isinstance(val, float) or math.isnan(val) else f"{val:.3f}")
            lines.append(f"| {bench} | {' | '.join(values)} |")
        lines.append("")

        scoped = [r for r in comp_rows if r["profile"] == profile]
        ratios_native_wall = [float(r["iris_vs_best_native_wall_ratio"]) for r in scoped if not math.isnan(float(r["iris_vs_best_native_wall_ratio"]))]
        ratios_native_compute = [float(r["iris_vs_best_native_compute_ratio"]) for r in scoped if not math.isnan(float(r["iris_vs_best_native_compute_ratio"]))]
        ratios_usy_wall = [float(r["iris_vs_best_unisycl_single_wall_ratio"]) for r in scoped if not math.isnan(float(r["iris_vs_best_unisycl_single_wall_ratio"]))]
        ratios_usy_compute = [float(r["iris_vs_best_unisycl_single_compute_ratio"]) for r in scoped if not math.isnan(float(r["iris_vs_best_unisycl_single_compute_ratio"]))]
        lines.append("Aggregate heterogeneity ratios:")
        lines.append(f"- UniSYCL+IRIS vs best native CUDA/HIP wall-time geometric mean: {geometric_mean(ratios_native_wall):.3f}x")
        lines.append(f"- UniSYCL+IRIS vs best native CUDA/HIP compute-time geometric mean: {geometric_mean(ratios_native_compute):.3f}x")
        lines.append(f"- UniSYCL+IRIS vs best single-backend UniSYCL wall-time geometric mean: {geometric_mean(ratios_usy_wall):.3f}x")
        lines.append(f"- UniSYCL+IRIS vs best single-backend UniSYCL compute-time geometric mean: {geometric_mean(ratios_usy_compute):.3f}x")
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--equivalence-ledger", type=Path)
    args = parser.parse_args()

    equivalence = load_equivalence_status(args.equivalence_ledger)
    runtime = load_runtime_results(args.results, equivalence)

    out_dir = args.out_dir
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    dev_rows = development_rows()
    comp_rows = comparison_rows(runtime)
    write_csv(out_dir / "development_summary.csv", dev_rows)
    write_csv(out_dir / "runtime_wall_summary.csv", runtime_table_rows(runtime, "wall_s"))
    write_csv(out_dir / "runtime_compute_summary.csv", runtime_table_rows(runtime, "compute_s"))
    write_csv(out_dir / "heterogeneous_comparison.csv", comp_rows)
    write_csv(out_dir / "construction_summary.csv", construction_rows())

    plot_profile(runtime, "aligned", "wall_s", plots_dir / "zenith_multibackend_wall_aligned.pdf")
    plot_profile(runtime, "aligned", "compute_s", plots_dir / "zenith_multibackend_compute_aligned.pdf")
    plot_development(dev_rows, plots_dir / "zenith_multibackend_development.pdf")

    summarize_markdown(out_dir / "zenith_multibackend_summary.md", runtime, dev_rows, comp_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
