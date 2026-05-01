#!/usr/bin/env python3
"""Generate the final single-device runtime comparison plot."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTDIR = ROOT / "plots"

COLORS = {
    "CUDA": "#1f5c99",
    "DPC++": "#c46a00",
    "AdaptiveCpp": "#2e8b57",
    "UniSYCL": "#b12a34",
}

RUNTIMES = {
    "XS": {"CUDA": 67.271352, "DPC++": 61.149246, "AdaptiveCpp": 57.219344, "UniSYCL": 65.016806},
    "KM": {"CUDA": 256.032930, "DPC++": 280.173818, "AdaptiveCpp": 285.167381, "UniSYCL": 314.794779},
    "HS": {"CUDA": 31.755275, "DPC++": 29.955052, "AdaptiveCpp": 25.586947, "UniSYCL": 28.309302},
    "NB": {"CUDA": 30.759872, "DPC++": 24.349496, "AdaptiveCpp": 25.820498, "UniSYCL": 30.920746},
    "CWT": {"CUDA": 38.938085, "DPC++": 38.574102, "AdaptiveCpp": 39.023284, "UniSYCL": 38.204411},
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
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


def normalized() -> dict[str, dict[str, float]]:
    out = {}
    for bench, values in RUNTIMES.items():
        best = min(values.values())
        out[bench] = {name: value / best for name, value in values.items()}
    return out


def draw(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    style()

    fig, ax = plt.subplots(1, 1, figsize=(7.35, 2.55))
    compilers = ["CUDA", "DPC++", "AdaptiveCpp", "UniSYCL"]
    benches = ["XS", "KM", "HS", "NB", "CWT"]
    width = 0.18
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    data = normalized()
    for offset, compiler in zip(offsets, compilers):
        xs = [i + offset for i in range(len(benches))]
        ys = [data[b][compiler] for b in benches]
        ax.bar(xs, ys, width=width * 0.9, color=COLORS[compiler])
    ax.set_title("One-GPU baseline workloads", loc="left", fontweight="bold")
    ax.set_xticks(range(len(benches)), benches)
    ax.set_ylim(0, 1.35)
    ax.grid(axis="y", color="#dddddd", linewidth=0.55)
    ax.set_xlabel("Benchmark")
    ax.set_ylabel("runtime / fastest")
    fig.legend(
        handles=[Patch(facecolor=COLORS[c], label=c) for c in compilers],
        frameon=False,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.06),
        handlelength=1.0,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(outdir / "single_device_runtime_normalized.pdf", bbox_inches="tight")
    fig.savefig(outdir / "single_device_runtime_normalized.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    draw(args.outdir)


if __name__ == "__main__":
    main()
