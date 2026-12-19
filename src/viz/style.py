"""Shared chart style for all figures of the project (report, README, poster)."""

from pathlib import Path

import matplotlib.pyplot as plt

# Categorical colours, always assigned in this order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8b5cf6"]
BLUE = SERIES[0]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
TRACK_GREY = "#d6d5d0"


def apply_style() -> None:
    """Light surface, recessive axes and grid, thin marks, left-aligned titles."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "lines.linewidth": 1.5, "savefig.dpi": 160, "savefig.bbox": "tight",
        "legend.frameon": False,
    })


def save(fig, folder: Path, name: str) -> Path:
    """Save a figure as PNG in ``folder`` and return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    return path

# Status colour for warnings (reserved: never used for a data series); always shown with a text label
WARNING_RED = "#d93a3a"
