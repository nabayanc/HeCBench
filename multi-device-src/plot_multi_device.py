#!/usr/bin/env python3
"""Generate Matplotlib strong-scaling plots for the multi-device study."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "results" / "20260425_multidevice_recovery_v3_strong_nbody_refresh"
DEFAULT_OUTDIR = ROOT / "plots"

BENCHMARKS = ["xsbench", "kmeans", "hotspot3D", "nbody", "cwt"]
BENCH_LABELS = {
    "xsbench": "XSBench",
    "kmeans": "K-means",
    "hotspot3D": "Hotspot3D",
    "nbody": "N-body",
    "cwt": "CWT",
}
LANES = ["CUDA", "DPC++", "AdaptiveCpp", "UniSYCL+IRIS best"]
GPUS = [1, 2, 4, 6]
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
LINESTYLES = {
    "CUDA": "-",
    "DPC++": "-",
    "AdaptiveCpp": "-",
    "UniSYCL+IRIS best": "--",
}
OFFSETS = {
    "CUDA": -0.18,
    "DPC++": -0.06,
    "AdaptiveCpp": 0.06,
    "UniSYCL+IRIS best": 0.18,
}
ZORDERS = {
    "CUDA": 4,
    "DPC++": 5,
    "AdaptiveCpp": 6,
    "UniSYCL+IRIS best": 7,
}
EXPLICIT_COMPILER_LABEL = {
    "cuda": "CUDA",
    "dpcpp": "DPC++",
    "adaptivecpp": "AdaptiveCpp",
}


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


def metric(row: dict[str, str]) -> float | None:
    try:
        value = float(row["metric_value"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def is_strong_row(row: dict[str, str]) -> bool:
    mode = row.get("scaling_mode", "").strip().lower()
    return mode not in {"weak", "weak_scaling"}


def lane_for_row(row: dict[str, str]) -> str | None:
    compiler = row.get("compiler", "")
    explicit = EXPLICIT_COMPILER_LABEL.get(compiler)
    if explicit is not None:
        return explicit
    if compiler in {"unisycl", "unisycl_iris_taskgraph", "unisycl_iris_tiled"}:
        if row.get("runtime", "").strip().lower() == "iris":
            return "UniSYCL+IRIS best"
    return None


def best_runtime_by_lane(
    rows: list[dict[str, str]], profile: str
) -> tuple[dict[tuple[str, str, int], float], dict[tuple[str, str, int], dict[str, str]]]:
    best: dict[tuple[str, str, int], float] = {}
    selected: dict[tuple[str, str, int], dict[str, str]] = {}
    for row in rows:
        if row.get("profile") != profile or row.get("status") != "pass" or not is_strong_row(row):
            continue
        value = metric(row)
        if value is None:
            continue
        lane = lane_for_row(row)
        if lane is None:
            continue
        try:
            devices = int(row["devices"])
        except (KeyError, ValueError):
            continue
        key = (row["benchmark"], lane, devices)
        if value < best.get(key, float("inf")):
            best[key] = value
            selected[key] = row
    return best, selected


def write_best_csv(
    selected: dict[tuple[str, str, int], dict[str, str]],
    best: dict[tuple[str, str, int], float],
    profile: str,
    outdir: Path,
) -> None:
    out = outdir / f"multidevice_strong_scaling_best_{profile}.csv"
    fields = [
        "profile",
        "benchmark",
        "lane",
        "devices",
        "runtime_s",
        "baseline_1gpu_s",
        "speedup",
        "compiler",
        "iris_policy",
        "tasks_per_dev",
        "implementation_style",
        "source_results_dir",
    ]
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for bench in BENCHMARKS:
            for lane in LANES:
                base = best.get((bench, lane, 1))
                for gpu in GPUS:
                    value = best.get((bench, lane, gpu))
                    row = selected.get((bench, lane, gpu), {})
                    writer.writerow(
                        {
                            "profile": profile,
                            "benchmark": bench,
                            "lane": lane,
                            "devices": gpu,
                            "runtime_s": "" if value is None else f"{value:.9g}",
                            "baseline_1gpu_s": "" if base is None else f"{base:.9g}",
                            "speedup": ""
                            if base is None or value is None
                            else f"{base / value:.6g}",
                            "compiler": row.get("compiler", ""),
                            "iris_policy": row.get("iris_policy", ""),
                            "tasks_per_dev": row.get("tasks_per_dev", ""),
                            "implementation_style": row.get("implementation_style", ""),
                            "source_results_dir": row.get("source_results_dir", ""),
                        }
                    )


def profile_ylim(best: dict[tuple[str, str, int], float]) -> tuple[float, list[float]]:
    observed: list[float] = []
    for bench in BENCHMARKS:
        for lane in LANES:
            base = best.get((bench, lane, 1))
            if base is None:
                continue
            for gpu in GPUS:
                value = best.get((bench, lane, gpu))
                if value is None or value <= 0:
                    continue
                observed.append(base / value)

    max_obs = max(observed, default=1.0)
    y_max = max(1.2, math.ceil(max_obs * 1.12 * 2.0) / 2.0)
    if y_max <= 2.2:
        ticks = [0, 0.5, 1.0, 1.5, 2.0]
    elif y_max <= 3.2:
        ticks = [0, 1, 2, 3]
    elif y_max <= 4.2:
        ticks = [0, 1, 2, 3, 4]
    else:
        ticks = [0, 1, 2, 3, 4, 5]
    ticks = [tick for tick in ticks if tick <= y_max + 1e-9]
    if ticks[-1] < y_max * 0.8:
        ticks.append(round(y_max, 1))
    return y_max, ticks


def draw_profile(rows: list[dict[str, str]], profile: str, outdir: Path) -> None:
    best, selected = best_runtime_by_lane(rows, profile)
    write_best_csv(selected, best, profile, outdir)
    style()
    fig, axes = plt.subplots(1, 5, figsize=(7.35, 2.55), sharey=True)
    y_max, y_ticks = profile_ylim(best)

    for ax, bench in zip(axes, BENCHMARKS):
        for lane in LANES:
            base = best.get((bench, lane, 1))
            ys: list[float] = []
            xs = [gpu + OFFSETS[lane] for gpu in GPUS]
            for gpu in GPUS:
                value = best.get((bench, lane, gpu))
                ys.append(float("nan") if base is None or value is None else base / value)
            ax.plot(
                xs,
                ys,
                color=COLORS[lane],
                marker=MARKERS[lane],
                linestyle=LINESTYLES.get(lane, "-"),
                linewidth=1.15,
                markersize=3.7,
                markeredgecolor="white",
                markeredgewidth=0.55,
                zorder=ZORDERS[lane],
                label=lane,
            )
        ax.plot(GPUS, GPUS, color="#d1d5db", linewidth=0.7, linestyle=":", alpha=0.7, zorder=1)
        ax.set_title(BENCH_LABELS[bench], fontweight="bold")
        ax.set_xticks(GPUS, GPUS)
        ax.set_xlabel("GPUs")
        ax.set_ylim(0, y_max)
        ax.set_yticks(y_ticks)
        ax.grid(axis="y", color="#dddddd", linewidth=0.55)
    axes[0].set_ylabel("Speedup")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.06),
        columnspacing=0.95,
        handlelength=1.55,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=0.5)
    fig.savefig(outdir / f"multidevice_strong_scaling_{profile}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"multidevice_strong_scaling_{profile}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", "--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.results_dir)
    draw_profile(rows, "small", args.outdir)
    draw_profile(rows, "medium", args.outdir)


if __name__ == "__main__":
    main()
