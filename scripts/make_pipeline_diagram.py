"""Draw the pipeline of the system (for the README, the report and the poster).

Usage (from the repository root):
    python -m scripts.make_pipeline_diagram       # -> results/diagrams/pipeline.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.viz.style import BLUE, GRID, INK, INK_2, SURFACE, WARNING_RED, apply_style, save

ROOT = Path(__file__).resolve().parents[1]

COL_W, ROW_H, BOX_W, BOX_H = 2.45, 1.6, 2.15, 1.18

# (column, row, title, details, style)
BOXES = {
    "data": (0, 0, "Trajectories", "FLUID drone data\n10 Hz, metres", "plain"),
    "clean": (1, 0, "Cleaning", "velocity from positions,\nsmaller boxes, track\nedges and jumps removed", "plain"),
    "window": (2, 0, "History", "last 2 s of every\nroad user", "plain"),
    "model": (3, 0, "Predictor", "chosen: GRU with\nattention over the\n8 nearest road users", "model"),
    "pred": (4, 0, "Predicted paths", "next 5 s,\nevery 0.1 s", "plain"),
    "warn": (5, 0, "Warning", "footprints touch\nwithin the horizon", "warning"),
    "future": (2, 1, "Actual future", "next 5 s", "eval"),
    "traj_eval": (4, 1, "Prediction error", "ADE up to 3 s,\nmiss rate (> 2 m)", "eval"),
    "ref": (1, 2, "Reference conflicts", "TTC on the actual\ntrajectories < 1.5 / 2.0 s", "eval"),
    "warn_eval": (5, 2, "Warning evaluation", "detected, lead time,\nfalse alarms per hour", "eval"),
}
ARROWS = [("data", "clean"), ("clean", "window"), ("window", "model"), ("model", "pred"), ("pred", "warn"),
          ("window", "future"), ("future", "traj_eval"), ("pred", "traj_eval"),
          ("clean", "ref"), ("ref", "warn_eval"), ("warn", "warn_eval")]


def centre(key):
    col, row = BOXES[key][:2]
    return col * COL_W, -row * ROW_H


def main() -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(-BOX_W / 2 - 0.1, 5 * COL_W + BOX_W / 2 + 0.1)
    ax.set_ylim(-2 * ROW_H - BOX_H / 2 - 0.35, BOX_H / 2 + 0.45)
    ax.set_aspect("equal")
    ax.axis("off")

    styles = {"plain": ("#ffffff", GRID, 1.0), "model": ("#ffffff", BLUE, 2.2),
              "warning": ("#ffffff", WARNING_RED, 2.2), "eval": ("#f1f0ec", GRID, 1.0)}
    for key, (col, row, title, details, style) in BOXES.items():
        x, y = centre(key)
        face, edge, lw = styles[style]
        ax.add_patch(FancyBboxPatch((x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=face, edgecolor=edge, linewidth=lw, zorder=2))
        ax.text(x, y + BOX_H / 2 - 0.12, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=INK, zorder=3)
        ax.text(x, y + 0.14, details, ha="center", va="top", fontsize=7.4, color=INK_2, linespacing=1.25, zorder=3)
    x, y = centre("model")
    ax.text(x, y + BOX_H / 2 + 0.08, "our model", ha="center", va="bottom", fontsize=8, color=BLUE, fontweight="bold")

    for a, b in ARROWS:
        (xa, ya), (xb, yb) = centre(a), centre(b)
        if ya == yb:  # same row: right edge to left edge
            start, end = (xa + BOX_W / 2, ya), (xb - BOX_W / 2, yb)
        else:  # different rows: bottom edge down, or across to the side of the lower box
            if xa == xb:
                start, end = (xa, ya - BOX_H / 2), (xb, yb + BOX_H / 2)
            else:
                start, end = (xa + 0.3 * (1 if xb > xa else -1), ya - BOX_H / 2), (xb, yb + BOX_H / 2)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, color=INK_2,
                                     lw=1.1, shrinkA=2, shrinkB=2, zorder=1,
                                     connectionstyle="arc3" if (ya == yb or xa == xb) else "angle3,angleA=-90,angleB=0"))

    ax.text(-BOX_W / 2, BOX_H / 2 + 0.38, "Real-Time Road Hazard Detection: from trajectories to warnings",
            fontsize=12, fontweight="bold", color=INK, ha="left")
    ax.text(5 * COL_W + BOX_W / 2, -2 * ROW_H - BOX_H / 2 - 0.3,
            "White: the system at run time (only the past is used).  Grey: evaluation on recorded data.",
            fontsize=8, color=INK_2, ha="right")
    fig.patch.set_facecolor(SURFACE)
    path = save(fig, ROOT / "results" / "diagrams", "pipeline")
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
