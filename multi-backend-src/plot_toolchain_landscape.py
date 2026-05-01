#!/usr/bin/env python3
"""Generate a front-matter toolchain landscape figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "plots"


def add_box(ax, x, y, w, h, text, face, edge, fs=8.6, weight="bold") -> tuple[float, float, float, float]:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.2,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=weight, color=edge)
    return x, y, w, h


def connect(ax, x0, y0, x1, y1, color="#666666", lw=1.2) -> None:
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-", lw=lw, color=color))


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    root = add_box(ax, 0.36, 0.84, 0.28, 0.11, "Toolchains Evaluated", "#f4f5f7", "#3b3b3b", fs=11.0)

    left_top = add_box(ax, 0.04, 0.61, 0.26, 0.12, "CUDA / HIP", "#eef2f7", "#3a4c63", fs=10.2)
    mid_top = add_box(ax, 0.37, 0.61, 0.26, 0.12, "DPC++ / AdaptiveCpp", "#eef5fb", "#2d6d9f", fs=9.8)
    right_top = add_box(ax, 0.70, 0.61, 0.26, 0.12, "UniSYCL + IRIS", "#fbe7ef", "#a32054", fs=10.2)

    connect(ax, root[0] + root[2] * 0.46, root[1], left_top[0] + left_top[2] * 0.52, left_top[1] + left_top[3])
    connect(ax, root[0] + root[2] * 0.50, root[1], mid_top[0] + mid_top[2] * 0.50, mid_top[1] + mid_top[3])
    connect(ax, root[0] + root[2] * 0.54, root[1], right_top[0] + right_top[2] * 0.48, right_top[1] + right_top[3])

    left_bottom = add_box(
        ax,
        0.01,
        0.17,
        0.31,
        0.24,
        "Strong single-backend paths\n\nVendor-specific\norchestration",
        "#f9fbfd",
        "#3a4c63",
        fs=9.2,
        weight="normal",
    )
    mid_bottom = add_box(
        ax,
        0.345,
        0.17,
        0.31,
        0.24,
        "Portable compilation\nacross backends\n\nHeterogeneous scheduling\nstill explicit",
        "#f7fbfe",
        "#2d6d9f",
        fs=8.8,
        weight="normal",
    )
    right_bottom = add_box(
        ax,
        0.68,
        0.17,
        0.31,
        0.24,
        "Portable source plus\nmixed-backend execution\n\nIRIS exposes easy multi-device\nand multi-backend scheduling",
        "#fff3f8",
        "#a32054",
        fs=8.5,
        weight="normal",
    )

    connect(ax, left_top[0] + left_top[2] * 0.50, left_top[1], left_bottom[0] + left_bottom[2] * 0.50, left_bottom[1] + left_bottom[3])
    connect(ax, mid_top[0] + mid_top[2] * 0.50, mid_top[1], mid_bottom[0] + mid_bottom[2] * 0.50, mid_bottom[1] + mid_bottom[3])
    connect(ax, right_top[0] + right_top[2] * 0.50, right_top[1], right_bottom[0] + right_bottom[2] * 0.50, right_bottom[1] + right_bottom[3])

    fig.subplots_adjust(left=0.02, right=0.985, top=0.97, bottom=0.06)
    fig.savefig(OUTDIR / "toolchain_landscape.pdf", bbox_inches="tight")
    fig.savefig(OUTDIR / "toolchain_landscape.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
