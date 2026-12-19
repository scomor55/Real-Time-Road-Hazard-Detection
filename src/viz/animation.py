"""Side-by-side animation of warnings from two predictors on the same real scene.

Every panel shows the same frames of a recording: the road users as boxes, the
path each predictor expects for the next ``horizon_s`` seconds, and the pairs
it warns about (predicted contact within ``horizon_s``) in red. The two road
users of a reference conflict are drawn in colour, the others in grey.
Used by ``notebooks/13_animation.ipynb``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from src.viz.style import GRID, INK, INK_2, SERIES, SURFACE, TRACK_GREY, apply_style

WARNING_RED = "#d93a3a"


def box_corners(x: float, y: float, heading: float, length: float, width: float) -> np.ndarray:
    """Corners (4, 2) of a box centred at (x, y) and turned by ``heading`` (rad)."""
    c, s = np.cos(heading), np.sin(heading)
    local = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [length / 2, width / 2]
    return np.c_[x + local[:, 0] * c - local[:, 1] * s, y + local[:, 0] * s + local[:, 1] * c]


def render_clip(path: Path, scene: pd.DataFrame, predictions: dict, warnings: dict, frames: np.ndarray,
                focus: tuple, centre: tuple, half_size_m: float = 22.0, horizon_s: float = 2.5, fps: int = 10,
                background: pd.DataFrame | None = None, title: str = "", reference: tuple | None = None,
                dpi: int = 90, still: int | None = None) -> Path:
    """Write a GIF with one panel per predictor.

    Parameters
    ----------
    scene : one row per road user and frame: ``frame``, ``id``, ``x``, ``y``, ``heading``,
        ``length``, ``width``, and ``row`` (index into the prediction arrays, -1 if the
        road user takes no part in that frame).
    predictions : name -> array (rows, fut_steps, 2) of predicted positions (NaN where none).
    warnings : name -> DataFrame ``frame``, ``id_1``, ``id_2``, ``tau`` (predicted conflict time, s).
    frames : the frames to show; ``focus`` : ids of the two road users of the conflict.
    background : ``x``, ``y`` of many positions of the recording, drawn as a faint road map.
    reference : (first, last) frame of the reference conflict, labelled in the panels.
    still : a frame to save also as a PNG next to the GIF (for the poster).
    """
    apply_style()
    names = list(predictions)
    steps = int(round(horizon_s * fps))
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 5.6), dpi=dpi)
    axes = np.atleast_1d(axes)
    by_frame = {f: g for f, g in scene[scene["frame"].isin(frames)].groupby("frame")}
    warned = {name: {f: g for f, g in w[(w["frame"].isin(frames)) & (w["tau"] <= horizon_s)].groupby("frame")}
              for name, w in warnings.items()}
    colours = {focus[0]: SERIES[0], focus[1]: SERIES[1]}

    for ax, name in zip(axes, names):
        ax.set_aspect("equal")
        ax.set_xlim(centre[0] - half_size_m, centre[0] + half_size_m)
        ax.set_ylim(centre[1] - half_size_m, centre[1] + half_size_m)
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(True), side.set_color(GRID)
        if background is not None:
            ax.scatter(background["x"], background["y"], s=0.8, color=TRACK_GREY, alpha=0.6, lw=0, rasterized=True)
        x0, y0 = centre[0] + half_size_m * 0.55, centre[1] - half_size_m * 0.9      # scale bar, 10 m
        ax.plot([x0, x0 + 10], [y0, y0], color=INK_2, lw=1.5)
        ax.text(x0 + 5, y0 + half_size_m * 0.03, "10 m", ha="center", va="bottom", fontsize=8, color=INK_2)
        ax.set_title(name, fontsize=11)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.02, 0.025, f"Lines: path predicted for the next {horizon_s:g} s. Red: predicted contact within {horizon_s:g} s (a warning). "
             "Blue and orange: the two road users of the reference conflict.", fontsize=7.5, color=INK_2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.07, wspace=0.04)
    dynamic: list = []

    def draw(f):
        for artist in dynamic:
            artist.remove()
        dynamic.clear()
        here = by_frame.get(f)
        for ax, name in zip(axes, names):
            pairs = warned[name].get(f)
            warned_ids = set() if pairs is None else set(pairs["id_1"]) | set(pairs["id_2"])
            if here is not None:
                for r in here.itertuples():
                    colour = colours.get(r.id, "#9a9893")
                    edge = WARNING_RED if r.id in warned_ids else colour
                    poly = Polygon(box_corners(r.x, r.y, r.heading, r.length, r.width), closed=True, facecolor=colour,
                                   alpha=0.9 if r.id in colours else 0.55, edgecolor=edge, lw=2.2 if r.id in warned_ids else 0.6,
                                   zorder=3)
                    ax.add_patch(poly)
                    dynamic.append(poly)
                    if r.row >= 0 and np.isfinite(predictions[name][r.row, 0, 0]):
                        p = np.vstack([[r.x, r.y], predictions[name][r.row, :steps]])
                        line, = ax.plot(p[:, 0], p[:, 1], color=edge if r.id in warned_ids else colour,
                                        lw=1.8 if r.id in colours or r.id in warned_ids else 1.0, zorder=2)
                        dynamic.append(line)
                if pairs is not None:
                    pos = here.set_index("id")[["x", "y"]]
                    for p in pairs.itertuples():
                        if p.id_1 in pos.index and p.id_2 in pos.index:
                            seg, = ax.plot(*np.c_[pos.loc[p.id_1], pos.loc[p.id_2]], color=WARNING_RED, lw=1, ls=":", zorder=4)
                            dynamic.append(seg)
            status = "WARNING" if pairs is not None and len(pairs) else "no warning"
            focus_warned = pairs is not None and any({a, b} == set(focus) for a, b in zip(pairs["id_1"], pairs["id_2"]))
            text = ax.text(0.02, 0.97, f"{status}" + (" for the blue/orange pair" if focus_warned else ""),
                           transform=ax.transAxes, va="top", fontsize=10, fontweight="bold",
                           color=WARNING_RED if status == "WARNING" else INK_2, zorder=5,
                           bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
            dynamic.append(text)
            t = (f - frames[0]) / fps
            label = f"t = {t:4.1f} s"
            if reference is not None and reference[0] <= f <= reference[1]:
                label += "   reference conflict now (TTC < 2 s)"
            clock = ax.text(0.02, 0.02, label, transform=ax.transAxes, fontsize=9, color=INK_2, zorder=5,
                            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
            dynamic.append(clock)
        return dynamic

    anim = FuncAnimation(fig, draw, frames=list(frames), interval=1000 / fps, blit=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    if still is not None:
        draw(still)
        fig.savefig(path.with_suffix(".png"), dpi=160)
    plt.close(fig)
    return path
