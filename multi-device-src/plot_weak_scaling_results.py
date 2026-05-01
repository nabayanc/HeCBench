#!/usr/bin/env python3
"""Generate paper figures for the multi-device weak-scaling study."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "results" / "20260428_milan2_weak_reset_hotspotfixed" / "runtime"
DEFAULT_OUTDIR = ROOT / "plots"

BENCHMARKS = ["xsbench", "kmeans", "hotspot3D", "nbody", "cwt"]
BENCH_LABELS = {
    "xsbench": "XSBench",
    "kmeans": "K-means",
    "hotspot3D": "Hotspot3D",
    "nbody": "N-body",
    "cwt": "CWT",
}
GPUS = [1, 2, 4, 6]
LANES = ["CUDA", "DPC++", "AdaptiveCpp", "UniSYCL+IRIS"]
IRIS_POLICY_ORDER = ["gpu", "roundrobin", "ftf", "depend", "data", "random", "sdq"]
IRIS_POLICY_LABELS = {
    "gpu": "GPU",
    "roundrobin": "Round-robin",
    "ftf": "First-to-finish",
    "depend": "Depend",
    "data": "Data",
    "random": "Random",
    "sdq": "Shortest queue",
}
COLORS = {
    "CUDA": "#1f5c99",
    "DPC++": "#c46a00",
    "AdaptiveCpp": "#2e8b57",
    "UniSYCL+IRIS": "#b12a34",
    "gpu": "#6f3c96",
    "roundrobin": "#b12a34",
    "ftf": "#2e8b57",
    "depend": "#c46a00",
    "data": "#1f5c99",
    "random": "#52525b",
    "sdq": "#a16207",
}
MARKERS = {
    "CUDA": "o",
    "DPC++": "s",
    "AdaptiveCpp": "^",
    "UniSYCL+IRIS": "D",
    "gpu": "o",
    "roundrobin": "s",
    "ftf": "^",
    "depend": "D",
    "data": "P",
    "random": "X",
    "sdq": "v",
}
LINESTYLES = {
    "CUDA": "-",
    "DPC++": "-",
    "AdaptiveCpp": "-",
    "UniSYCL+IRIS": "--",
}
OFFSETS = {
    "CUDA": -0.18,
    "DPC++": -0.06,
    "AdaptiveCpp": 0.06,
    "UniSYCL+IRIS": 0.18,
}
ZORDERS = {
    "CUDA": 4,
    "DPC++": 5,
    "AdaptiveCpp": 6,
    "UniSYCL+IRIS": 7,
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
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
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


def is_weak_row(row: dict[str, str]) -> bool:
    mode = row.get("scaling_mode", "").strip().lower()
    return mode in {"weak", "weak_scaling"} or row.get("source_results_dir", "").find("weak") != -1


def lane_for_row(row: dict[str, str]) -> str | None:
    compiler = row.get("compiler", "")
    explicit = EXPLICIT_COMPILER_LABEL.get(compiler)
    if explicit is not None:
        return explicit
    if compiler in {"unisycl", "unisycl_iris_taskgraph", "unisycl_iris_tiled"}:
        if row.get("runtime", "").strip().lower() == "iris":
            return "UniSYCL+IRIS"
    return None


def best_runtime_by_lane(
    rows: list[dict[str, str]], profile: str
) -> tuple[dict[tuple[str, str, int], float], dict[tuple[str, str, int], dict[str, str]]]:
    best: dict[tuple[str, str, int], float] = {}
    selected: dict[tuple[str, str, int], dict[str, str]] = {}
    for row in rows:
        if row.get("profile") != profile or row.get("status") != "pass" or not is_weak_row(row):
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
    out = outdir / f"multidevice_weak_scaling_best_{profile}.csv"
    fields = [
        "profile",
        "benchmark",
        "lane",
        "devices",
        "runtime_s",
        "baseline_1gpu_s",
        "throughput_speedup",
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
                            "throughput_speedup": ""
                            if base is None or value is None
                            else f"{gpu * base / value:.6g}",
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
                observed.append(gpu * base / value)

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


def draw_weak_profile(rows: list[dict[str, str]], profile: str, outdir: Path) -> None:
    best, selected = best_runtime_by_lane(rows, profile)
    write_best_csv(selected, best, profile, outdir)
    style()
    fig, axes = plt.subplots(1, 5, figsize=(7.35, 2.6), sharey=True)
    y_max, y_ticks = profile_ylim(best)

    for ax, bench in zip(axes, BENCHMARKS):
        for lane in LANES:
            base = best.get((bench, lane, 1))
            ys: list[float] = []
            xs: list[float] = []
            for gpu in GPUS:
                value = best.get((bench, lane, gpu))
                xs.append(gpu + OFFSETS[lane])
                if base is None or value is None:
                    ys.append(float("nan"))
                else:
                    ys.append(gpu * base / value)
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
        ax.set_xticks(GPUS)
        ax.set_xlabel("GPUs")
        ax.set_ylim(0, y_max)
        ax.set_yticks(y_ticks)
        ax.grid(axis="y", color="#dddddd", linewidth=0.55)
    axes[0].set_ylabel("Throughput speedup")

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
    fig.savefig(outdir / f"multidevice_weak_scaling_{profile}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"multidevice_weak_scaling_{profile}.png", bbox_inches="tight")
    plt.close(fig)


def policy_best(rows: list[dict[str, str]]) -> dict[tuple[str, int], tuple[float | None, str]]:
    data: dict[tuple[str, int], tuple[float | None, str]] = {}
    grouped: defaultdict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if (
            row.get("benchmark") == "kmeans"
            and row.get("compiler") in {"unisycl", "unisycl_iris_taskgraph"}
            and row.get("profile") == "medium"
        ):
            grouped[(row["iris_policy"], int(row["devices"]))].append(row)

    for key, group in grouped.items():
        passing = [metric(r) for r in group if r["status"] == "pass"]
        passing = [v for v in passing if v is not None]
        if passing:
            data[key] = (min(passing), "pass")
        elif any(r.get("failure_category") == "timeout" for r in group):
            data[key] = (3600.0, "timeout")
        else:
            data[key] = (None, "fail")
    return data


def draw_kmeans_policy(rows: list[dict[str, str]], outdir: Path) -> None:
    data = policy_best(rows)
    style()
    fig, ax = plt.subplots(figsize=(5.15, 2.75))
    present = {policy for policy, _gpu in data}
    policies = [policy for policy in IRIS_POLICY_ORDER if policy in present]
    policies.extend(sorted(present.difference(policies)))

    for policy in policies:
        ys = []
        for gpu in GPUS:
            value, _status = data.get((policy, gpu), (float("nan"), "missing"))
            ys.append(value / 60.0 if value is not None else float("nan"))
        ax.plot(
            GPUS,
            ys,
            color=COLORS[policy],
            marker=MARKERS[policy],
            linewidth=1.1,
            markersize=3.2,
            label=IRIS_POLICY_LABELS.get(policy, policy),
        )
        timeout_x = []
        timeout_y = []
        for gpu in GPUS:
            value, status = data.get((policy, gpu), (None, "missing"))
            if status == "timeout":
                timeout_x.append(gpu)
                timeout_y.append(60.0)
        if timeout_x:
            ax.scatter(
                timeout_x,
                timeout_y,
                color=COLORS[policy],
                marker="x",
                s=26,
                linewidths=1.2,
                zorder=4,
            )

    ax.axhline(60.0, color="#9ca3af", linewidth=0.8, linestyle=":", label="Timeout")
    ax.set_xticks(GPUS)
    ax.set_xlabel("GPUs")
    ax.set_ylabel("Best runtime (min)")
    ax.set_title("K-means medium IRIS policy", fontweight="bold")
    ax.set_ylim(0, 66)
    ax.grid(axis="y", color="#dddddd", linewidth=0.55)
    ax.legend(
        frameon=False,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.27),
        columnspacing=0.9,
        handlelength=1.45,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(outdir / "multidevice_kmeans_iris_policy.pdf", bbox_inches="tight")
    fig.savefig(outdir / "multidevice_kmeans_iris_policy.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", "--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.results_dir)
    draw_weak_profile(rows, "final", args.outdir)


if __name__ == "__main__":
    main()
