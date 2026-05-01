#!/usr/bin/env python3
"""Refresh the multi-device code-lift table and companion plot."""

from __future__ import annotations

import csv
import difflib
import re
import subprocess
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
SCRIPT_ROOT = Path(__file__).resolve().parent
OUTDIR = SCRIPT_ROOT / "results" / "20260427_multidevice_overhead_refresh"
PLOTDIR = SCRIPT_ROOT / "plots"

BENCHMARKS = ["xsbench", "kmeans", "hotspot3D", "nbody", "cwt"]
BENCH_LABELS = {
    "xsbench": "XSBench",
    "kmeans": "K-means",
    "hotspot3D": "Hotspot3D",
    "nbody": "N-body",
    "cwt": "CWT",
}
SOURCE_EXTS = {".c", ".cc", ".cpp", ".cu", ".h", ".hpp", ".sycl", ".ipp", ".tpp", ".inl"}
TEXT_FILENAMES = {"Makefile"}
SPLIT_AXIS = {
    "xsbench": "event / lookup ranges",
    "kmeans": "point shards",
    "hotspot3D": "row slabs with halos",
    "nbody": "target-particle shards",
    "cwt": "scale bands",
}
LANES = [
    ("CUDA", "single-device-src/{bench}-cuda", "multi-device-src/{bench}-cuda", "#1f5c99"),
    ("DPC++", "single-device-src/{bench}-sycl", "multi-device-src/{bench}-sycl", "#c46a00"),
    ("AdaptiveCpp", "single-device-src/{bench}-sycl", "multi-device-src/{bench}-sycl", "#2e8b57"),
    ("UniSYCL+IRIS", "single-device-src/{bench}-usy", "multi-device-src/{bench}-usy", "#b12a34"),
]
PLOT_LANES = [lane for lane in LANES if lane[0] != "UniSYCL+IRIS"]


def lane_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def _logical_makefile_lines(path: Path) -> list[str]:
    lines = path.read_text(errors="ignore").splitlines()
    logical: list[str] = []
    current = ""
    for line in lines:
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
            entries.extend(tok for tok in value.split() if Path(tok).suffix in SOURCE_EXTS)
    return [directory / entry for entry in entries if (directory / entry).exists()]


def _included_local_paths(path: Path) -> Iterable[Path]:
    include_re = re.compile(r'^\s*#include\s+"([^"]+)"')
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except OSError:
        return []
    included: list[Path] = []
    for line in lines:
        match = include_re.match(line)
        if not match:
            continue
        candidate = (path.parent / match.group(1)).resolve()
        if candidate.exists() and ROOT in candidate.parents:
            included.append(candidate)
    return included


def build_closure_files(directory: Path) -> list[Path]:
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
    try:
        text = path.read_text(errors="ignore")
    except OSError:
        return []
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("//"):
            lines.append(line)
    return lines


def count_code_lines(files: list[Path]) -> int:
    return sum(len(implementation_lines(path)) for path in files)


def code_lines(path: Path) -> list[str]:
    return implementation_lines(path)


ORCHESTRATION_RE = re.compile(
    r"("
    r"cudaGetDeviceCount|cudaSetDevice|cudaStream|cudaMemcpyAsync|cudaMemcpyPeer|"
    r"get_devices|sycl::device|std::vector<sycl::queue>|vector<sycl::queue>|"
    r"queues\.reserve|queues\.emplace_back|queues\[[^\]]+\]\.wait|"
    r"auto\s*&\s*q\s*=\s*queues\[|auto\s*&\s*q\s*=\s*queues\.at|"
    r"sycl::malloc_device<[^>]+>\([^;]+,\s*queues\[|sycl::free\([^;]+,\s*queues\[|"
    r"device_count|requested_gpus|int\s+devs\s*=|int\s+D\s*=|"
    r"std::vector<[^>]+>\s+\w+\(devs|std::vector<[^>]+>\s+\w+\(D\)|"
    r"shards_by_dev|tasks_by_dev|group_tasks_by_device|"
    r"shard\.dev|task\.slab\.device|p\.dev"
    r")"
)


def is_orchestration_line(line: str, label: str) -> bool:
    """Return true for explicit host-side multi-device orchestration.

    This intentionally excludes kernel-body rewrites, application partition
    math, comments, profiling output, and UniSYCL+IRIS' one-queue runtime
    selection. The paper uses this metric to isolate the code a programmer
    writes to manage devices, queues/streams, and cross-device coordination.
    """
    stripped = line.strip()
    if not stripped or stripped.startswith("//"):
        return False
    if label == "UniSYCL+IRIS":
        return False
    if re.search(r"printf|std::cout|throw std::runtime_error|CSV|csv|tasks_per_dev", stripped):
        return False
    if re.search(r"make_shards|make_slabs|make_tasks|tasks_total", stripped):
        return False
    return ORCHESTRATION_RE.search(stripped) is not None


def added_orchestration_lines(single_files: list[Path], multi_files: list[Path], label: str) -> int:
    """Count added host-side orchestration lines in the multi-device lift."""
    single_by_name = {path.name: path for path in single_files}
    added = 0
    for multi_path in multi_files:
        single_path = single_by_name.get(multi_path.name)
        multi_lines = code_lines(multi_path)
        if single_path is None:
            added += sum(1 for line in multi_lines if is_orchestration_line(line, label))
            continue
        single_lines = code_lines(single_path)
        for line in difflib.unified_diff(single_lines, multi_lines, lineterm=""):
            if line.startswith("+") and not line.startswith("+++"):
                added += int(is_orchestration_line(line[1:], label))
    return added


def collect_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for bench in BENCHMARKS:
        row: dict[str, object] = {
            "benchmark": bench,
            "split_axis": SPLIT_AXIS[bench],
        }
        for label, baseline_template, multi_template, _color in LANES:
            baseline_files = build_closure_files(ROOT / baseline_template.format(bench=bench))
            impl_files = build_closure_files(ROOT / multi_template.format(bench=bench))
            baseline_lines = count_code_lines(baseline_files)
            impl_lines = count_code_lines(impl_files)
            delta = impl_lines - baseline_lines
            added = added_orchestration_lines(baseline_files, impl_files, label)
            pct = 0.0 if baseline_lines == 0 else 100.0 * added / baseline_lines
            key = lane_key(label)
            row[f"{key}_single_lines"] = baseline_lines
            row[f"{key}_lines"] = impl_lines
            row[f"{key}_net_delta"] = delta
            row[f"{key}_orchestration_lines"] = added
            row[f"{key}_pct"] = pct
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, object]]) -> Path:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / "multidevice_overhead_summary.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


def plot(rows: list[dict[str, object]]) -> None:
    PLOTDIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    x = np.arange(len(BENCHMARKS))
    width = 0.22
    offsets = [-width, 0.0, width]
    fig, ax = plt.subplots(figsize=(7.35, 3.55), constrained_layout=True)

    for offset, (label, _baseline_template, _multi_template, color) in zip(offsets, PLOT_LANES):
        key = lane_key(label)
        lift = [int(r[f"{key}_orchestration_lines"]) for r in rows]
        edge = "#333333"
        hatch = None
        if label == "DPC++":
            edge = "#7f4700"
            hatch = "///"
        elif label == "AdaptiveCpp":
            edge = "#1f5e3b"
            hatch = "\\\\\\"
        elif label == "CUDA":
            edge = "#163f6b"
        ax.bar(
            x + offset,
            lift,
            width,
            color=color,
            edgecolor=edge,
            linewidth=0.65,
            hatch=hatch,
            label=label,
        )
    ax.set_xticks(x, [BENCH_LABELS[b] for b in BENCHMARKS], fontsize=10)
    ax.set_ylabel("Added orchestration lines", fontsize=10.5)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.axhline(0, color="#555555", linewidth=0.7)
    ymax = max(max(int(r[f"{lane_key(label)}_orchestration_lines"]) for r in rows) for label, *_rest in PLOT_LANES)
    ax.set_ylim(0, ymax + 6)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=9.3)

    fig.savefig(PLOTDIR / "multidevice_overhead_percent.pdf", bbox_inches="tight")
    fig.savefig(PLOTDIR / "multidevice_overhead_percent.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = collect_rows()
    write_csv(rows)
    plot(rows)


if __name__ == "__main__":
    main()
