#!/usr/bin/env python3
"""Generate exploratory scaling plots from copy-excluded/proxy timing fields.

This intentionally does not replace the paper figures. It uses only timing
fields that already exist in the final logs:
  * XSBench: average simulation-kernel execution time.
  * Hotspot3D: average kernel execution time.
  * CWT: timed forward+inverse phase wall time.

K-means and N-body are excluded because the current logs do not separate
kernel/compute time from end-to-end runtime.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DEFAULT_STRONG_RESULTS = ROOT / "results" / "20260421_multidevice_recovery_v3_strong_final"
DEFAULT_WEAK_RESULTS = ROOT / "results" / "20260421_multidevice_recovery_v3_weak_final"
DEFAULT_OUTDIR = ROOT / "plots" / "copy_excluded_exploratory"

BENCHMARKS = ["xsbench", "hotspot3D", "cwt"]
BENCH_LABELS = {
    "xsbench": "XSBench",
    "hotspot3D": "Hotspot3D",
    "cwt": "CWT",
}
BENCH_METRIC_LABELS = {
    "xsbench": "avg kernel time",
    "hotspot3D": "avg kernel time",
    "cwt": "forward+inverse timed phase",
}
LANES = ["CUDA", "DPC++", "AdaptiveCpp", "UniSYCL+IRIS best"]
GPUS = [1, 2, 4, 6]
XPOS = [0, 1, 2, 3]
COLORS = {
    "CUDA": "#1f5c99",
    "DPC++": "#c46a00",
    "AdaptiveCpp": "#0f766e",
    "UniSYCL+IRIS best": "#6f3c96",
}
MARKERS = {
    "CUDA": "o",
    "DPC++": "s",
    "AdaptiveCpp": "^",
    "UniSYCL+IRIS best": "D",
}
LINESTYLES = {"UniSYCL+IRIS best": "--"}
EXPLICIT_COMPILER_LABEL = {
    "cuda": "CUDA",
    "dpcpp": "DPC++",
    "adaptivecpp": "AdaptiveCpp",
}

XSBENCH_KERNEL_RE = re.compile(r"Average kernel execution time:\s*([0-9.]+)\s*seconds", re.I)
HOTSPOT_KERNEL_RE = re.compile(r"Average kernel execution time\s*([0-9.]+)\s*\(us\)", re.I)
CWT_TOTAL_RE = re.compile(r"total_wall_s=([0-9.]+)", re.I)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_rows(results_dir: Path) -> list[dict[str, str]]:
    with (results_dir / "runtime_results.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def is_strong_row(row: dict[str, str]) -> bool:
    mode = row.get("scaling_mode", "").strip().lower()
    return mode not in {"weak", "weak_scaling"}


def is_weak_row(row: dict[str, str]) -> bool:
    mode = row.get("scaling_mode", "").strip().lower()
    return mode in {"weak", "weak_scaling"} or "weak" in row.get("source_results_dir", "")


def lane_for_row(row: dict[str, str]) -> str | None:
    compiler = row.get("compiler", "")
    explicit = EXPLICIT_COMPILER_LABEL.get(compiler)
    if explicit is not None:
        return explicit
    if compiler in {"unisycl", "unisycl_iris_taskgraph", "unisycl_iris_tiled"}:
        if row.get("runtime", "").strip().lower() == "iris":
            return "UniSYCL+IRIS best"
    return None


def parse_existing_compute_metric(row: dict[str, str]) -> float | None:
    log_path = Path(row.get("log_path", ""))
    if not log_path.exists():
        return None
    text = log_path.read_text(errors="ignore")
    bench = row.get("benchmark")

    if bench == "xsbench":
        match = XSBENCH_KERNEL_RE.search(text)
        if match:
            return float(match.group(1))
        return None
    if bench == "hotspot3D":
        match = HOTSPOT_KERNEL_RE.search(text)
        if match:
            return float(match.group(1)) * 1e-6
        return None
    if bench == "cwt":
        match = CWT_TOTAL_RE.search(text)
        if match:
            return float(match.group(1))
        return None
    return None


def best_compute_metric(
    rows: list[dict[str, str]], profile: str, scaling: str
) -> dict[tuple[str, str, int], float]:
    best: dict[tuple[str, str, int], float] = {}
    for row in rows:
        if row.get("status") != "pass" or row.get("profile") != profile:
            continue
        if row.get("benchmark") not in BENCHMARKS:
            continue
        if scaling == "strong" and not is_strong_row(row):
            continue
        if scaling == "weak" and not is_weak_row(row):
            continue
        lane = lane_for_row(row)
        if lane is None:
            continue
        try:
            devices = int(row["devices"])
        except (KeyError, ValueError):
            continue
        value = parse_existing_compute_metric(row)
        if value is None or not math.isfinite(value) or value <= 0:
            continue
        key = (row["benchmark"], lane, devices)
        if value < best.get(key, float("inf")):
            best[key] = value
    return best


def draw_profile(
    rows: list[dict[str, str]], profile: str, scaling: str, outdir: Path
) -> None:
    best = best_compute_metric(rows, profile, scaling)
    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.55), sharey=True)

    for ax, bench in zip(axes, BENCHMARKS):
        for lane in LANES:
            base = best.get((bench, lane, 1))
            ys: list[float] = []
            for gpu in GPUS:
                value = best.get((bench, lane, gpu))
                if base is None or value is None:
                    ys.append(float("nan"))
                elif scaling == "weak":
                    ys.append(gpu * base / value)
                else:
                    ys.append(base / value)
            ax.plot(
                XPOS,
                ys,
                color=COLORS[lane],
                marker=MARKERS[lane],
                linestyle=LINESTYLES.get(lane, "-"),
                linewidth=1.05,
                markersize=3.3,
                label=lane,
            )
        ax.plot(XPOS, GPUS, color="#9ca3af", linewidth=0.8, linestyle=":", label="Ideal")
        ax.set_title(BENCH_LABELS[bench], fontweight="bold")
        ax.text(
            0.02,
            0.92,
            BENCH_METRIC_LABELS[bench],
            transform=ax.transAxes,
            fontsize=6.8,
            color="#52525b",
            ha="left",
            va="top",
        )
        ax.set_xticks(XPOS, GPUS)
        ax.set_xlabel("GPUs")
        ax.set_ylim(0, 6.4)
        ax.set_yticks([0, 1, 2, 4, 6])
        ax.grid(axis="y", color="#dddddd", linewidth=0.55)

    ylabel = "Throughput speedup" if scaling == "weak" else "Speedup"
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncols=5,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.06),
        columnspacing=0.95,
        handlelength=1.55,
    )
    fig.suptitle(
        f"Exploratory {scaling} scaling without explicit copy/setup time ({profile})",
        fontsize=9.5,
        fontweight="bold",
        y=1.16,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.55)
    stem = f"multidevice_{scaling}_scaling_copy_excluded_exploratory_{profile}"
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strong-results", type=Path, default=DEFAULT_STRONG_RESULTS)
    parser.add_argument("--weak-results", type=Path, default=DEFAULT_WEAK_RESULTS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    strong_rows = load_rows(args.strong_results)
    weak_rows = load_rows(args.weak_results)
    for profile in ("small", "medium"):
        draw_profile(strong_rows, profile, "strong", args.outdir)
        draw_profile(weak_rows, profile, "weak", args.outdir)


if __name__ == "__main__":
    main()
