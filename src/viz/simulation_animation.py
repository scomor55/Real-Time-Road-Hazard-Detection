"""Side-by-side animation of simulator runs (today's fixed signal plan vs. the plan with the warning system).

Each panel draws the TI lanes, the stop lines with a signal light per approach,
every vehicle as a box, and the path the predictor expects for the vehicles
approaching a yellow or red light. A predicted red-light runner is outlined in
red, and the panel says when the system holds all directions on red.
Used by ``notebooks/15_signal_simulation.ipynb``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon

from src.simulation.layout import SIGNAL_GROUP
from src.simulation.loop import footprint_gap
from src.viz.animation import WARNING_RED, box_corners
from src.viz.style import GRID, INK, INK_2, SERIES, SURFACE, apply_style

LIGHT = {"G": "#2e9e5b", "y": "#e8b10c", "r": WARNING_RED}
ROAD = "#dcdad3"


def _draw_layout(ax, layout, points_per_m: float, lane_width: float = 3.6):
    for lane in layout.lanes.values():
        ax.plot(lane.points[:, 0], lane.points[:, 1], color=ROAD, lw=lane_width * points_per_m, solid_capstyle="butt",
                zorder=0)
    for mv, lane in layout.lanes.items():
        p, h = lane.at(lane.stop_s)
        n = np.array([-np.sin(h), np.cos(h)])
        ax.plot(*np.c_[p - n * 1.8, p + n * 1.8], color=INK_2, lw=2, zorder=1)


def render_runs(path: Path, layout, runs: dict, focus: dict, centre=(0.0, 5.0), half_size_m: float = 55.0,
                title: str = "", fps: int = 10, dpi: int = 80, still: float | None = None, show_from_s: float = 2.0) -> Path:
    """GIF with one panel per run. ``runs``: panel title -> result of :func:`src.simulation.loop.run`;
    ``focus``: vehicle id -> colour index (the runner and the car it would meet)."""
    apply_style()
    names = list(runs)
    fig, axes = plt.subplots(1, len(names), figsize=(5.6 * len(names), 6.0), dpi=dpi)
    axes = np.atleast_1d(axes)
    points_per_m = 5.6 * 0.96 / len(names) * len(names) * 72 / (2 * half_size_m)
    for ax, name in zip(axes, names):
        ax.set_aspect("equal")
        ax.set_xlim(centre[0] - half_size_m, centre[0] + half_size_m)
        ax.set_ylim(centre[1] - half_size_m, centre[1] + half_size_m)
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(True), side.set_color(GRID)
        _draw_layout(ax, layout, points_per_m)
        ax.set_title(name, fontsize=11)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.02, 0.02, "Lines: path predicted for the next 2.5 s of vehicles facing yellow or red. Red outline: predicted "
             "red-light runner. Dots at the stop lines: signal of each approach.", fontsize=7.5, color=INK_2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.06, wspace=0.04)
    n_frames = min(len(r["frames"]) for r in runs.values())
    first = int(show_from_s * fps)
    dynamic: list = []

    def draw(k):
        for a in dynamic:
            a.remove()
        dynamic.clear()
        for ax, name in zip(axes, names):
            f = runs[name]["frames"][k]
            for mv, lane in layout.lanes.items():                       # signal lights
                p, h = lane.at(lane.stop_s - 4.0)
                n = np.array([-np.sin(h), np.cos(h)])
                c = Circle(p - n * 4.5, 1.6, color=LIGHT[f["signals"][SIGNAL_GROUP[mv]]], zorder=5)
                ax.add_patch(c)
                dynamic.append(c)
            runners = set(f["runners"])
            for r in f["vehicles"].itertuples():
                colour = SERIES[focus[r.track_uid]] if r.track_uid in focus else "#9a9893"
                edge = WARNING_RED if r.track_uid in runners else colour
                poly = Polygon(box_corners(r.x, r.y, r.heading, r.length, r.width), closed=True, facecolor=colour,
                               edgecolor=edge, lw=2.5 if r.track_uid in runners else 0.6, zorder=4)
                ax.add_patch(poly)
                dynamic.append(poly)
                pred = f["preds"].get(r.track_uid)
                state = f["signals"][SIGNAL_GROUP[r.movement]]
                lane = layout.lanes[r.movement]
                if pred is not None and state != "G" and r.s + r.length / 2 < lane.stop_s:
                    line, = ax.plot(np.r_[r.x, pred[:25, 0]], np.r_[r.y, pred[:25, 1]], color=edge, lw=1.6, zorder=3)
                    dynamic.append(line)
            v = f["vehicles"].set_index("track_uid")
            pair = list(focus)
            if len(pair) == 2 and all(u in v.index for u in pair):
                gap = footprint_gap(v.loc[pair[0]], v.loc[pair[1]])
                close = gap <= 0.3
                g = ax.text(0.98, 0.02, "COLLISION" if close else f"distance between them: {gap:4.1f} m", ha="right",
                            transform=ax.transAxes, fontsize=10, fontweight="bold" if close else "normal",
                            color=WARNING_RED if close else INK_2, zorder=6,
                            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
                dynamic.append(g)
            status = "ALL-RED HOLD by the system" if f["stage"] == "all-red" else ""
            txt = ax.text(0.02, 0.97, status, transform=ax.transAxes, va="top", fontsize=10.5, fontweight="bold",
                          color=WARNING_RED, zorder=6, bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
            clock = ax.text(0.02, 0.02, f"t = {f['t']:4.1f} s", transform=ax.transAxes, fontsize=9, color=INK_2, zorder=6,
                            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=2))
            dynamic.extend([txt, clock])
        return dynamic

    anim = FuncAnimation(fig, draw, frames=list(range(first, n_frames)), interval=1000 / fps, blit=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    if still is not None:
        draw(int(round(still * fps)) - 1)
        fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    return path
