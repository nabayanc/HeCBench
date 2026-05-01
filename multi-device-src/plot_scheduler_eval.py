#!/usr/bin/env python3
"""Generate scheduler-evaluation figures for the multi-device study."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "plots"

COMMON_WEAK_RESULTS = {
    "small": ROOT / "results" / "20260414_multi_weak_scaling_merged" / "runtime_results.csv",
    "medium": ROOT / "results" / "20260418_multidevice_paper_weak_medium_merged" / "runtime_results.csv",
}

BENCHMARKS = ["xsbench", "kmeans", "hotspot3D", "nbody", "cwt"]
BENCH_LABELS = {
    "xsbench": "XSBench",
    "kmeans": "K-means",
    "hotspot3D": "Hotspot3D",
    "nbody": "N-body",
    "cwt": "CWT",
}
PROFILES = ["small", "medium"]
POLICIES = ["gpu", "roundrobin", "ftf"]
POLICY_LABELS = {
    "gpu": "GPU",
    "roundrobin": "Round-robin",
    "ftf": "First-to-finish",
}
POLICY_COLORS = {
    "gpu": "#6f3c96",
    "roundrobin": "#b12a34",
    "ftf": "#0f766e",
}
POLICY_MARKERS = {
    "gpu": "o",
    "roundrobin": "s",
    "ftf": "^",
}
GPUS = [1, 2, 4, 6]
TIMEOUT_SECONDS = 3600.0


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


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def metric(row: dict[str, str]) -> float | None:
    try:
        value = float(row["metric_value"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def completed_status(status: str) -> bool:
    return status in {"pass", "fail_check"}


def scheduler_heatmap(rows_by_profile: dict[str, list[dict[str, str]]], outdir: Path) -> None:
    style()
    row_labels: list[str] = []
    values: list[list[float]] = []
    annotations: list[list[str]] = []

    for bench in BENCHMARKS:
        row_vals: list[float] = []
        row_ann: list[str] = []
        benchmark_total = None
        for policy in POLICIES:
            done = 0
            total = 0
            for profile in PROFILES:
                rows = rows_by_profile[profile]
                subset = [
                    r
                    for r in rows
                    if r.get("profile") == profile
                    and r.get("benchmark") == bench
                    and r.get("iris_policy") == policy
                    and r.get("runtime") == "iris"
                    and r.get("compiler", "").startswith("unisycl")
                ]
                total += len(subset)
                done += sum(1 for r in subset if completed_status(r.get("status", "")))
            if benchmark_total is None:
                benchmark_total = total
            frac = 0.0 if total == 0 else done / total
            row_vals.append(frac)
            row_ann.append("--" if total == 0 else f"{100.0 * frac:.0f}%\n{done}/{total}")
        row_labels.append(f"{BENCH_LABELS[bench]} ({benchmark_total or 0} rows)")
        values.append(row_vals)
        annotations.append(row_ann)

    matrix = np.array(values)
    fig, ax = plt.subplots(figsize=(7.35, 2.75))
    im = ax.imshow(matrix, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(range(len(POLICIES)), [POLICY_LABELS[p] for p in POLICIES])
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xlabel("IRIS scheduler")
    ax.set_ylabel("Benchmark")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text_color = "#111827" if matrix[i, j] < 0.70 else "white"
            ax.text(j, i, annotations[i][j], ha="center", va="center", color=text_color, fontsize=7.6)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Completion rate")

    fig.tight_layout(pad=0.4)
    fig.savefig(outdir / "multidevice_iris_scheduler_heatmap.pdf", bbox_inches="tight")
    fig.savefig(outdir / "multidevice_iris_scheduler_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def kmeans_medium_runtime(rows: list[dict[str, str]], outdir: Path) -> None:
    style()
    grouped: dict[tuple[str, int], tuple[float | None, str]] = {}
    buckets: defaultdict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        if (
            row.get("benchmark") == "kmeans"
            and row.get("runtime") == "iris"
            and row.get("compiler", "").startswith("unisycl")
            and row.get("iris_policy") in POLICIES
        ):
            try:
                gpu = int(row["devices"])
            except (KeyError, ValueError):
                continue
            buckets[(row["iris_policy"], gpu)].append(row)

    for key, group in buckets.items():
        passing = [metric(r) for r in group if r.get("status") == "pass"]
        passing = [v for v in passing if v is not None]
        if passing:
            grouped[key] = (min(passing), "pass")
        elif any(r.get("failure_category") == "timeout" for r in group):
            grouped[key] = (TIMEOUT_SECONDS, "timeout")
        elif any(r.get("status") == "fail_check" for r in group):
            grouped[key] = (TIMEOUT_SECONDS, "fail_check")
        else:
            grouped[key] = (None, "fail")

    fig, ax = plt.subplots(figsize=(5.15, 3.15))
    for policy in POLICIES:
        ys: list[float] = []
        for gpu in GPUS:
            value, status = grouped.get((policy, gpu), (None, "missing"))
            if value is None:
                ys.append(float("nan"))
            else:
                ys.append(value / 60.0)
        ax.plot(
            GPUS,
            ys,
            color=POLICY_COLORS[policy],
            marker=POLICY_MARKERS[policy],
            linewidth=1.1,
            markersize=3.3,
            label=POLICY_LABELS[policy],
        )

        timeout_x = []
        timeout_y = []
        for gpu in GPUS:
            value, status = grouped.get((policy, gpu), (None, "missing"))
            if status == "timeout":
                timeout_x.append(gpu)
                timeout_y.append(TIMEOUT_SECONDS / 60.0)
        if timeout_x:
            ax.scatter(
                timeout_x,
                timeout_y,
                color=POLICY_COLORS[policy],
                marker="x",
                s=28,
                linewidths=1.2,
                zorder=4,
            )

    ax.axhline(TIMEOUT_SECONDS / 60.0, color="#9ca3af", linewidth=0.8, linestyle=":", label="Timeout")
    ax.set_xticks(GPUS)
    ax.set_xlabel("GPUs")
    ax.set_ylabel("Best runtime (min)")
    ax.set_ylim(0, 66)
    ax.grid(axis="y", color="#dddddd", linewidth=0.55)
    ax.legend(
        frameon=False,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        columnspacing=0.8,
        handlelength=1.5,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.90), pad=0.5)
    fig.savefig(outdir / "multidevice_iris_scheduler_kmeans_medium.pdf", bbox_inches="tight")
    fig.savefig(outdir / "multidevice_iris_scheduler_kmeans_medium.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows_by_profile = {profile: load_rows(path) for profile, path in COMMON_WEAK_RESULTS.items()}
    scheduler_heatmap(rows_by_profile, OUTDIR)
    kmeans_medium_runtime(rows_by_profile["medium"], OUTDIR)


if __name__ == "__main__":
    main()
