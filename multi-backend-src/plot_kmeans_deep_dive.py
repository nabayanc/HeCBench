#!/usr/bin/env python3
"""Plot the K-means deep-dive phase breakdown."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
LABELS = {
    "cuda_native": "CUDA",
    "hip_native": "HIP",
    "dpcpp_nvidia": "DPC++",
    "adaptivecpp_nvidia": "AdaptiveCpp",
    "unisycl_cuda": "UniSYCL CUDA",
    "unisycl_hip": "UniSYCL HIP",
    "unisycl_iris": "UniSYCL+IRIS",
}
ORDER = ["cuda_native", "hip_native", "dpcpp_nvidia", "adaptivecpp_nvidia", "unisycl_cuda", "unisycl_hip", "unisycl_iris"]
COLORS = {
    "initial copy": "#8fb6d8",
    "transpose": "#2f6f9f",
    "cluster copies": "#f0b45a",
    "membership kernel": "#8f1d2c",
    "membership copy-back": "#d9827f",
    "host update": "#4f7f52",
    "RMSE": "#6f6f6f",
}
PHASES = [
    ("initial copy", "initial_feature_copy_s_mean"),
    ("transpose", "feature_transpose_s_mean"),
    ("cluster copies", "cluster_copy_s_mean"),
    ("membership kernel", "membership_kernel_s_mean"),
    ("membership copy-back", "membership_copy_s_mean"),
    ("host update", "host_update_s_mean"),
    ("RMSE", "rmse_s_mean"),
]


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_key = {row["variant_key"]: row for row in rows}
    return [by_key[key] for key in ORDER if key in by_key]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "latest-kmeans-deep-dive" / "kmeans_deep_dive_summary.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "plots" / "zenith_kmeans_deep_dive.pdf")
    args = parser.parse_args()

    rows = load_rows(args.summary)
    labels = [LABELS[row["variant_key"]] for row in rows]
    x = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(7.1, 3.55))
    bottom = np.zeros(len(rows))
    for phase_label, key in PHASES:
        values = np.array([float(row[key]) for row in rows])
        ax.bar(x, values, bottom=bottom, width=0.72, color=COLORS[phase_label], edgecolor="white", linewidth=0.45, label=phase_label)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.6)
    ax.set_ylabel("seconds")
    ax.set_title("K-means aligned phase breakdown on Zenith", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.legend(ncol=4, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))

    iris_row = next((row for row in rows if row["variant_key"] == "unisycl_iris"), None)
    cuda_row = next((row for row in rows if row["variant_key"] == "cuda_native"), None)
    if iris_row and cuda_row:
      speedup = float(cuda_row["elapsed_s_mean"]) / float(iris_row["elapsed_s_mean"])
      ax.annotate(
          f"{speedup:.2f}x vs CUDA",
          xy=(labels.index("UniSYCL+IRIS"), float(iris_row["core_s_mean"])),
          xytext=(-55, 24),
          textcoords="offset points",
          arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 0.9},
          fontsize=8.3,
          ha="center",
      )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=220)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
