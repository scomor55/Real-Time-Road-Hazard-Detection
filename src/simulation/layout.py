"""Lanes, stop lines and the signal plan of the TI intersection, taken from FLUID.

The simulator (:mod:`src.simulation.traffic`) moves vehicles along lane centre
lines. They are measured from the development recordings of TI (1 and 3; test A,
recording 2, is not used):

* the centre line of every movement (``W-E``, ``E-W``, ``N-E``, ...) is the most
  typical route of that movement in FLUID's route files, smoothed and extended
  upstream in a straight line, so that a vehicle has a few seconds of approach
  before it enters the camera view;
* the **stop line** of a movement is where vehicles enter the intersection (the
  median position at FLUID's ``in_time``), the **exit** where they leave it
  (``out_time``);
* the **signal plan** is the median duration of every green and yellow in the
  signal files; pedestrians cross the main road while the side road has green;
* a **crosswalk** across each arm of the main road lies 2 m past the stop line,
  from curb to curb (``P-W``, ``P-E``).

:func:`measure_layout` needs the data; it writes a small JSON file
(``results/simulation/ti_layout.json``) that :func:`load_layout` reads, so the
scenarios run without the data.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MOVEMENTS = ("W-E", "E-W", "N-E", "N-W", "W-N", "E-N")
# signal group of every movement: (approach, turn) in FLUID's signal files
SIGNAL_GROUP = {"W-E": ("W", "s"), "E-W": ("E", "s"), "W-N": ("W", "l"), "N-E": ("N", "l"), "N-W": ("N", "s"),
                "E-N": ("E", "r")}


@dataclass
class Lane:
    """Centre line of one movement, with the arc length of its stop line and exit."""

    points: np.ndarray            # (P, 2) metres
    stop_s: float                 # arc length of the stop line
    exit_s: float                 # arc length where the vehicle has left the intersection
    s: np.ndarray = field(init=False)

    def __post_init__(self):
        self.points = np.asarray(self.points, float)
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def at(self, s) -> tuple[np.ndarray, np.ndarray]:
        """Positions (..., 2) and headings (...) at arc lengths ``s`` (extrapolated straight beyond the ends)."""
        s = np.asarray(s, float)
        i = np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.s) - 2)
        seg = self.points[i + 1] - self.points[i]
        seg_len = np.linalg.norm(seg, axis=-1)
        t = (s - self.s[i])[..., None] / seg_len[..., None]
        return self.points[i] + t * seg, np.arctan2(seg[..., 1], seg[..., 0])

    def project(self, xy) -> np.ndarray:
        """Arc length (...) of the nearest point of the centre line to every point ``xy`` (..., 2)."""
        xy = np.asarray(xy, float)
        a, b = self.points[:-1], self.points[1:]
        ab = b - a
        t = np.clip(((xy[..., None, :] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
        d = np.linalg.norm(xy[..., None, :] - (a + t[..., None] * ab), axis=-1)
        k = d.argmin(-1)
        seg_len = np.linalg.norm(ab, axis=-1)
        return self.s[k] + np.take_along_axis(t, k[..., None], -1)[..., 0] * seg_len[k]


@dataclass
class Layout:
    lanes: dict                   # movement -> Lane (crosswalks too, as "P-W" and "P-E")
    phases: list                  # [{"green": [(approach, turn), ...], "green_s": float, "yellow_s": float}]
    conflicts: dict               # movement -> movements whose paths cross it inside the intersection
    clear_s: dict                 # movement -> arc length after which it is past every conflicting path
    groups: dict = field(default_factory=lambda: dict(SIGNAL_GROUP))   # movement -> signal group
    crossing_ranges: dict = field(default_factory=dict)  # crosswalk -> {vehicle movement: (from_s, to_s) on the crosswalk}

    def group_of(self, movement: str) -> tuple:
        return self.groups[movement]


def _parse_linestring(text: str) -> np.ndarray:
    return np.array([[float(v) for v in p.split()] for p in text[text.index("(") + 1:-1].split(",")])


def _resample(points: np.ndarray, step: float = 1.0) -> np.ndarray:
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    points, s = points[keep], s[keep]
    grid = np.arange(0, s[-1], step)
    return np.c_[np.interp(grid, s, points[:, 0]), np.interp(grid, s, points[:, 1])]


def _smooth(points: np.ndarray, window: int = 7) -> np.ndarray:
    kernel = np.ones(window) / window
    pad = np.pad(points, ((window // 2, window // 2), (0, 0)), mode="edge")
    return np.c_[np.convolve(pad[:, 0], kernel, "valid"), np.convolve(pad[:, 1], kernel, "valid")]


def _extend(points: np.ndarray, before_m: float, after_m: float, step: float = 1.0) -> np.ndarray:
    """Extend the line straight before its start and after its end."""
    d0 = points[0] - points[min(10, len(points) - 1)]
    d1 = points[-1] - points[max(-11, -len(points))]
    d0, d1 = d0 / np.linalg.norm(d0), d1 / np.linalg.norm(d1)
    head = points[0] + d0 * np.arange(before_m, 0, -step)[:, None]
    tail = points[-1] + d1 * np.arange(step, after_m + step, step)[:, None]
    return np.vstack([head, points, tail])


def measure_layout(data_dir: Path, recordings=("20250529_video-1", "20250529_video-3"), approach_m: float = 150.0,
                   min_routes: int = 10) -> dict:
    """Lane centre lines, stop lines, exits and the signal plan from the TI development recordings (as a dict)."""
    from src.data.fluid import find_files, load_trajectories

    entries, routes = [], []
    for rec in recordings:
        route = pd.read_csv(next(iter(find_files(data_dir, f"{rec}_Route.csv"))))
        route = route[route["in_time"].notna() & route["out_time"].notna() & route["overall_direction"].isin(MOVEMENTS)]
        traj = load_trajectories([p for p in find_files(data_dir, f"{rec}_Traj.csv") if re.match(r"^\d{8}_", p.name)])
        by_id = {i: g for i, g in traj.groupby("id")}
        for r in route.itertuples():
            g = by_id.get(r.id)
            if g is None:
                continue
            t = g["frame"].to_numpy() / 10.0
            pos = g[["cx_m", "cy_m"]].to_numpy()
            entries.append({"movement": r.overall_direction, "in": pos[np.abs(t - r.in_time).argmin()],
                            "out": pos[np.abs(t - r.out_time).argmin()]})
            routes.append({"movement": r.overall_direction, "line": _resample(_parse_linestring(r.geometry))})
    entries, routes = pd.DataFrame(entries), pd.DataFrame(routes)

    lanes = {}
    for mv in MOVEMENTS:
        e = entries[entries["movement"] == mv]
        cand = routes[routes["movement"] == mv]["line"].tolist()
        if len(e) < min_routes or len(cand) < min_routes:
            continue
        p_in, p_out = np.median(np.stack(e["in"]), 0), np.median(np.stack(e["out"]), 0)
        # the most typical route: closest to the median entry and exit, among the long ones
        long_enough = [c for c in cand if len(c) > np.percentile([len(x) for x in cand], 50)]
        score = [np.min(np.linalg.norm(c - p_in, axis=1)) + np.min(np.linalg.norm(c - p_out, axis=1)) for c in long_enough]
        line = _extend(_smooth(long_enough[int(np.argmin(score))]), approach_m, 30.0)
        lane = Lane(line, 0.0, 0.0)
        lanes[mv] = {"points": np.round(line, 2).tolist(), "stop_s": float(lane.project(p_in)),
                     "exit_s": float(lane.project(p_out))}

    signals = pd.concat([pd.read_csv(next(iter(find_files(data_dir, f"{rec}_signal.csv")))) for rec in recordings])
    veh = signals[signals["turn"] != "p"]
    median = veh.groupby(["direction", "turn", "state"])["duration"].median()
    phase_1 = [("E", "s"), ("W", "s"), ("W", "l"), ("N", "p")]            # with the crosswalk across the north arm
    phase_2 = [("N", "l"), ("N", "s"), ("E", "p"), ("W", "p")]            # with the crosswalks across the main road
    phases = [{"green": phase_1, "green_s": float(median[("W", "s", "G")]), "yellow_s": float(median[("W", "s", "y")])},
              {"green": phase_2, "green_s": float(median[("N", "l", "G")]), "yellow_s": float(median[("N", "l", "y")])}]
    return {"source": f"FLUID TI recordings {', '.join(recordings)} (development recordings, not test A)",
            "lanes": lanes, "phases": phases}


def _close_part(a: Lane, b: Lane, min_gap_m: float = 3.0) -> np.ndarray:
    """Arc lengths of ``a`` (inside the intersection) where ``b``'s centre line is closer than ``min_gap_m``."""
    sa = np.arange(a.stop_s, a.exit_s, 0.5)
    pa = a.at(sa)[0]
    pb = b.at(np.arange(b.stop_s, b.exit_s, 0.5))[0]
    return sa[(np.linalg.norm(pa[:, None] - pb[None], axis=-1) < min_gap_m).any(axis=1)]


CROSSWALKS = {"P-W": ("W-E", ("W", "p")), "P-E": ("E-W", ("E", "p"))}   # crosswalk -> (inbound movement, signal group)


def _crosswalk(lanes: dict, inbound: str, beyond_line_m: float = 2.0, curb_m: float = 3.0) -> Lane:
    """A straight crosswalk across the arm of ``inbound``, ``beyond_line_m`` past its stop line, from the far curb
    (beyond the outbound lanes) to the near curb (beside the inbound lane)."""
    lane = lanes[inbound]
    p, h = lane.at(lane.stop_s + beyond_line_m)
    along, normal = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
    offsets = [0.0]
    for other in lanes.values():
        pts = other.at(np.arange(0, other.length, 0.5))[0]
        near = np.abs((pts - p) @ along) < 1.0
        offsets += list(((pts[near] - p) @ normal))
    far, near_side = max(offsets) + curb_m, min(offsets) - curb_m
    t = np.linspace(far, near_side, int(abs(far - near_side) * 2) + 1)
    return Lane(p + t[:, None] * normal, 0.0, abs(far - near_side))


def load_layout(path: Path) -> Layout:
    """The layout written by :func:`measure_layout`, with the conflicting movements worked out."""
    d = json.loads(Path(path).read_text())
    lanes = {mv: Lane(np.array(v["points"]), v["stop_s"], v["exit_s"]) for mv, v in d["lanes"].items()}
    phases = [{"green": [tuple(g) for g in p["green"]], "green_s": p["green_s"], "yellow_s": p["yellow_s"]}
              for p in d["phases"]]
    conflicts = {a: [b for b in lanes if b != a and SIGNAL_GROUP[a] != SIGNAL_GROUP[b] and len(_close_part(lanes[a], lanes[b]))]
                 for a in lanes}
    clear_s = {a: max([float(_close_part(lanes[a], lanes[b]).max()) for b in conflicts[a]], default=lanes[a].stop_s)
               for a in lanes}
    groups = dict(SIGNAL_GROUP)
    crossing_ranges = {}
    vehicle_lanes = dict(lanes)
    for name, (inbound, group) in CROSSWALKS.items():
        if inbound not in vehicle_lanes:
            continue
        cw = _crosswalk(vehicle_lanes, inbound)
        lanes[name], groups[name] = cw, group
        ranges = {}
        for mv, lane in vehicle_lanes.items():                         # where each vehicle lane crosses the crosswalk
            pts = lane.at(np.arange(0, lane.length, 0.25))[0]
            d = np.linalg.norm(pts[:, None] - cw.points[None], axis=-1).min(axis=0)
            on = cw.s[d < 2.2]                                         # half a lane plus 0.4 m
            if len(on):
                ranges[mv] = (float(on.min()), float(on.max()))
        crossing_ranges[name] = ranges
        conflicts[name] = list(ranges)
        clear_s[name] = cw.length
        for mv in ranges:
            conflicts[mv] = conflicts[mv] + [name]
    return Layout(lanes, phases, conflicts, clear_s, groups, crossing_ranges)
