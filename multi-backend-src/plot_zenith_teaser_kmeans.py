#!/usr/bin/env python3
"""Generate a compact teaser for the aligned K-means mixed-backend tradeoff."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib.ticker import FixedLocator, FixedFormatter


ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "results" / "20260430_zenith_multibackend_kmeans_corrected_analysis" / "runtime_wall_summary.csv"
OUTDIR = ROOT / "plots"

POINT_STYLE = {
    "CUDA+HIP manual": {"x": 3706, "color": "#34495e", "size": 105},
    "DPC++ manual": {"x": 1849, "color": "#c46a00", "size": 105},
    "AdaptiveCpp manual": {"x": 1849, "color": "#2e8b57", "size": 105},
    "UniSYCL+IRIS": {"x": 1793, "color": "#8f1d2c", "size": 220},
}


def load_aligned_kmeans() -> dict[str, float]:
    with SUMMARY.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["profile"] == "aligned" and row["benchmark"] == "kmeans":
                return {
                    key: float(row[key])
                    for key in [
                        "CUDA",
                        "HIP",
                        "DPC++",
                        "AdaptiveCpp",
                        "UniSYCL CUDA",
                        "UniSYCL HIP",
                        "UniSYCL+IRIS",
                        "CUDA+HIP manual",
                        "DPC++ manual",
                        "AdaptiveCpp manual",
                    ]
                }
    raise RuntimeError("aligned kmeans row not found in Zenith summary")


def main() -> None:
    values = load_aligned_kmeans()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 9.6,
            "axes.labelsize": 9.4,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    best_native = min(values["CUDA"], values["HIP"])
    points = {
        "CUDA+HIP manual": {**POINT_STYLE["CUDA+HIP manual"], "y": values["CUDA+HIP manual"] / best_native},
        "DPC++ manual": {**POINT_STYLE["DPC++ manual"], "y": values["DPC++ manual"] / best_native},
        "AdaptiveCpp manual": {**POINT_STYLE["AdaptiveCpp manual"], "y": values["AdaptiveCpp manual"] / best_native},
        "UniSYCL+IRIS": {**POINT_STYLE["UniSYCL+IRIS"], "y": values["UniSYCL+IRIS"] / best_native},
    }
    iris_ratio = values["UniSYCL+IRIS"] / best_native

    fig, ax = plt.subplots(figsize=(3.42, 3.55))

    for label, spec in points.items():
        ax.scatter(spec["x"], spec["y"], s=spec["size"], color=spec["color"], edgecolor="white", linewidth=1.4, zorder=3)

    ax.text(
        3050,
        points["CUDA+HIP manual"]["y"] + 0.12,
        "CUDA+HIP manual",
        fontsize=8.1,
        color=points["CUDA+HIP manual"]["color"],
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.94),
        zorder=4,
    )
    ax.text(
        1915,
        2.34,
        "DPC++ manual",
        fontsize=8.1,
        color=points["DPC++ manual"]["color"],
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.94),
        zorder=4,
    )
    ax.text(
        1915,
        2.06,
        "AdaptiveCpp manual",
        fontsize=8.1,
        color=points["AdaptiveCpp manual"]["color"],
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.94),
        zorder=4,
    )
    ax.annotate(
        f"UniSYCL+IRIS\n{iris_ratio:.2f}x native",
        xy=(points["UniSYCL+IRIS"]["x"], points["UniSYCL+IRIS"]["y"]),
        xytext=(2090, 1.52),
        fontsize=8.7,
        fontweight="bold",
        color=points["UniSYCL+IRIS"]["color"],
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.95),
        arrowprops=dict(arrowstyle="-", color=points["UniSYCL+IRIS"]["color"], lw=0.9),
    )
    ax.axhline(1.0, color="#777777", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(
        1690,
        0.96,
        "fastest native",
        fontsize=8.0,
        color="#555555",
        ha="left",
        va="top",
    )
    ax.set_title("Mixed-backend K-means", fontweight="bold")
    ax.set_xlabel("Maintained implementation size (log LOC)")
    ax.set_ylabel("Runtime / fastest native", labelpad=0)
    ax.set_xscale("log")
    ax.set_xlim(1660, 3900)
    ax.set_ylim(0.84, 2.50)
    ax.xaxis.set_major_locator(FixedLocator([1800, 2400, 3600]))
    ax.xaxis.set_major_formatter(FixedFormatter(["1.8k", "2.4k", "3.6k"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.offsetText.set_visible(False)
    ax.minorticks_off()
    ax.tick_params(axis="both")
    ax.grid(axis="y", linestyle=":", alpha=0.28, zorder=1)
    fig.subplots_adjust(left=0.245, right=0.985, top=0.91, bottom=0.18)

    fig.savefig(OUTDIR / "zenith_multibackend_teaser_kmeans.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "zenith_multibackend_teaser_kmeans.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
