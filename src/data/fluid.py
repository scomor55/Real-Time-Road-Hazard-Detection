"""Helpers for loading and inspecting the FLUID dataset.

FLUID: A Fine-Grained Lightweight Urban Signalized-Intersection Dataset of
Dense Conflict Trajectories (Chen et al., 2025, CC BY 4.0).
https://doi.org/10.6084/m9.figshare.29974954
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Road-user classes grouped into the three categories used in the project.
CLASS_GROUPS = {
    "car": "motor vehicle",
    "van": "motor vehicle",
    "truck": "motor vehicle",
    "bus": "motor vehicle",
    "trailer": "motor vehicle",
    "moped": "two/three-wheeler",
    "tricycle": "two/three-wheeler",
    "pedestrian": "pedestrian",
}

VULNERABLE_CLASSES = {"pedestrian", "moped", "tricycle"}

# Columns that must never be model inputs (see data/README.md).
# Computed from the whole track, so at the moment of prediction they contain the future
# (route, exit, turn, and the moment and signal state when the vehicle enters / leaves the intersection).
FUTURE_COLUMNS = (
    "exit_direction", "overall_direction", "turn",
    "in_time", "out_time", "in_state", "in_cycle", "out_state", "out_cycle", "in_delta", "out_delta", "geometry",
)
# Wrong for part of the tracks (rotated by up to 90 degrees): velocity and heading are computed from positions.
UNRELIABLE_COLUMNS = ("vx", "vy", "ax", "ay", "yaw", "course")
FORBIDDEN_INPUT_COLUMNS = FUTURE_COLUMNS + UNRELIABLE_COLUMNS


def check_model_inputs(columns) -> None:
    """Raise if any forbidden column (future information or unreliable kinematics) is among model inputs."""
    bad = sorted(set(columns) & set(FORBIDDEN_INPUT_COLUMNS))
    if bad:
        raise ValueError(f"forbidden model inputs: {bad}")


def find_files(data_dir: Path, pattern: str) -> list[Path]:
    """Return all files under ``data_dir`` matching ``pattern``, sorted by name."""
    return sorted(Path(data_dir).rglob(pattern))


# The three FLUID intersections: T-intersection, four-leg intersection, four-leg with right-turn lanes
INTERSECTIONS = ("TI", "FI", "FIDRT")


def intersection_of(path: Path) -> str:
    """Intersection of a FLUID file: from a folder named TI / FI / FIDRT, or from a file name
    like 'FI_conflict.csv'. Files without either (the original flat layout) belong to TI."""
    path = Path(path)
    for part in reversed(path.parent.parts):
        if part in INTERSECTIONS:
            return part
    prefix = path.name.split("_", 1)[0]
    return prefix if prefix in INTERSECTIONS else "TI"


def recording_name(path: Path) -> str:
    """'.../FI/traj/20250120_video_Traj.csv' -> 'FI/20250120_video'.

    The intersection is part of the name because the same recording name appears at
    more than one intersection (20250120_video exists at FI and at FIDRT).
    """
    path = Path(path)
    return f"{intersection_of(path)}/{path.stem.rsplit('_', 1)[0]}"


def load_trajectories(paths: list[Path]) -> pd.DataFrame:
    """Load one or more *_Traj.csv files into a single DataFrame.

    Adds a ``recording`` column and a globally unique ``track_uid``,
    because track ids restart from 1 in every recording.
    """
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        df["recording"] = recording_name(path)
        df["intersection"] = intersection_of(path)
        frames.append(df)
    traj = pd.concat(frames, ignore_index=True)
    traj["track_uid"] = traj["recording"] + "/" + traj["id"].astype(str)
    traj["group"] = traj["type"].map(CLASS_GROUPS).fillna("other")
    return traj


def track_summary(traj: pd.DataFrame) -> pd.DataFrame:
    """One row per track: class, duration, displacement and speed statistics."""
    g = traj.sort_values("frame").groupby("track_uid")
    first, last = g.first(), g.last()
    summary = pd.DataFrame(
        {
            "recording": first["recording"],
            "type": first["type"],
            "group": first["group"],
            "n_rows": g.size(),
            "duration_s": last["time"] - first["time"],
            "displacement_m": np.hypot(
                last["cx_m"] - first["cx_m"], last["cy_m"] - first["cy_m"]
            ),
            "interpolated_share": 1 - g["isReal"].mean(),
            "mean_confidence": g["confidence"].mean(),
            "max_speed_smooth": g["speed_smooth"].max(),
            "entry": first["entry_direction"],
            "exit": first["exit_direction"],
        }
    )
    return summary


def fit_homography(px: np.ndarray, world: np.ndarray) -> np.ndarray:
    """Fit a 3x3 homography H mapping pixel points to ground-plane points.

    Uses the normalised Direct Linear Transform (Hartley & Zisserman).
    ``px`` and ``world`` are arrays of shape (N, 2), N >= 4.
    """

    def normaliser(pts: np.ndarray) -> np.ndarray:
        centre = pts.mean(axis=0)
        scale = np.sqrt(2) / np.mean(np.linalg.norm(pts - centre, axis=1))
        return np.array(
            [[scale, 0, -scale * centre[0]], [0, scale, -scale * centre[1]], [0, 0, 1]]
        )

    t_px, t_w = normaliser(px), normaliser(world)
    p = (t_px @ np.column_stack([px, np.ones(len(px))]).T).T
    q = (t_w @ np.column_stack([world, np.ones(len(world))]).T).T

    a, b = p[:, 0], p[:, 1]
    c, d = q[:, 0], q[:, 1]
    zeros, ones = np.zeros_like(a), np.ones_like(a)
    rows_x = np.column_stack([a, b, ones, zeros, zeros, zeros, -c * a, -c * b, -c])
    rows_y = np.column_stack([zeros, zeros, zeros, a, b, ones, -d * a, -d * b, -d])
    _, _, vt = np.linalg.svd(np.vstack([rows_x, rows_y]), full_matrices=False)

    h = np.linalg.inv(t_w) @ vt[-1].reshape(3, 3) @ t_px
    return h / h[2, 2]


def apply_homography(h: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Map pixel points (N, 2) to ground-plane points (N, 2) with homography ``h``."""
    pts = h @ np.column_stack([px, np.ones(len(px))]).T
    return (pts[:2] / pts[2]).T


def add_raw_positions(traj: pd.DataFrame) -> pd.DataFrame:
    """Add ``raw_x_m``, ``raw_y_m``: positions in metres from the raw detections, without smoothing.

    FLUID gives metres only for the smoothed centre (``cx_m``, ``cy_m`` from ``smooth_cx``,
    ``smooth_cy``). For every recording a homography pixels -> metres is fitted on the smoothed
    pairs and applied to the raw centre (``cx``, ``cy``). Interpolated rows (``isReal == 0``)
    have no raw detection, so they keep the published position.
    """
    out = traj.copy()
    out["raw_x_m"], out["raw_y_m"] = out["cx_m"].to_numpy(float), out["cy_m"].to_numpy(float)
    for _, d in out.groupby("recording"):
        real = d[d["isReal"] == 1]
        h = fit_homography(real[["smooth_cx", "smooth_cy"]].to_numpy(float), real[["cx_m", "cy_m"]].to_numpy(float))
        xy = apply_homography(h, real[["cx", "cy"]].to_numpy(float))
        out.loc[real.index, "raw_x_m"], out.loc[real.index, "raw_y_m"] = xy[:, 0], xy[:, 1]
    return out


# Codes used in the *_Route.csv files (inferred from the data).
TURN_NAMES = {"s": "straight", "l": "left", "r": "right", "t": "U-turn"}
SIGNAL_NAMES = {"G": "green", "y": "yellow", "r": "red"}


def load_routes(paths: list[Path]) -> pd.DataFrame:
    """Load *_Route.csv files (one row per motor-vehicle track).

    The WKT ``geometry`` column (full path as a line string) is dropped
    because the same positions are already in the trajectory files.
    """
    frames = []
    for path in paths:
        df = pd.read_csv(path).drop(columns="geometry", errors="ignore")
        df["recording"] = recording_name(path)
        frames.append(df)
    routes = pd.concat(frames, ignore_index=True)
    routes["track_uid"] = routes["recording"] + "/" + routes["id"].astype(str)
    routes["turn_name"] = routes["turn"].map(TURN_NAMES)
    routes["entry_signal"] = routes["in_state"].map(SIGNAL_NAMES)
    routes["exit_signal"] = routes["out_state"].map(SIGNAL_NAMES)
    return routes


FPS = 10  # FLUID videos and trajectories are sampled at 10 frames per second


def load_conflicts(paths: list[Path], fps: float = FPS) -> pd.DataFrame:
    """Load *_conflict.csv files (one row per annotated vehicle-vehicle conflict).

    Columns are renamed to snake_case; ``recording`` and ``time`` (s) are added.
    FLUID defines a conflict as 0 s <= TTC <= 2 s and 0 s <= DGT <= 4 s.
    """
    conflicts = pd.concat([pd.read_csv(p).assign(intersection=intersection_of(p)) for p in paths], ignore_index=True)
    conflicts = conflicts.rename(
        columns={
            "Scene": "scene", "Frame": "frame",
            "Car 1 ID": "id_1", "Car 2 ID": "id_2",
            "Car 1 X": "x_1", "Car 1 Y": "y_1", "Car 2 X": "x_2", "Car 2 Y": "y_2",
            "diff": "angle_diff_deg", "TTC": "ttc", "MTTC": "mttc",
            "DGT/PET": "dgt", "conflict_type": "conflict_type",
        }
    )
    conflicts["recording"] = conflicts["intersection"] + "/" + conflicts["scene"].str.replace("_Traj", "", regex=False)
    conflicts["time"] = conflicts["frame"] / fps
    return conflicts


def load_signals(paths: list[Path]) -> pd.DataFrame:
    """Load *_signal.csv files: one row per (movement, state) interval.

    ``turn`` codes: s straight, l left, p pedestrian crossing.
    Exact duplicate rows present in the raw files are removed.
    """
    frames = []
    for path in paths:
        df = pd.read_csv(path).drop_duplicates()
        df["recording"] = recording_name(path)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def green_intervals(signals: pd.DataFrame, direction: str, turn: str) -> pd.DataFrame:
    """Green intervals (recording, begin_time, end_time) of one signal-controlled movement."""
    mask = (signals["direction"] == direction) & (signals["turn"] == turn) & (signals["state"] == "G")
    return signals.loc[mask, ["recording", "begin_time", "end_time"]].sort_values(["recording", "begin_time"])


def phase_at(time: float, phases: dict[str, pd.DataFrame]) -> tuple[str, float]:
    """Return (phase name, seconds since that phase's green began) at ``time``.

    ``phases`` maps a phase name to its green intervals for one recording.
    Times outside every green interval are reported as ('yellow / all-red', nan).
    """
    for name, intervals in phases.items():
        hit = intervals[(intervals["begin_time"] <= time) & (time < intervals["end_time"])]
        if len(hit):
            return name, time - hit["begin_time"].iloc[0]
    return "yellow / all-red", np.nan


def rotated_velocity_share(traj: pd.DataFrame, min_speed: float = 2.0, max_angle_deg: float = 30.0) -> dict:
    """How often FLUID's velocity (vx, vy) points elsewhere than the actual motion.

    The direction of motion is taken from positions (central difference over two
    frames). Rows moving faster than ``min_speed`` whose ``vx``/``vy`` direction
    differs by more than ``max_angle_deg`` are counted as rotated.
    Returns counts of moving rows, rotated rows, affected tracks and tracks
    rotated in more than 90 % of their moving rows.
    """
    d = traj.sort_values(["id", "frame"])
    g = d.groupby("id")
    dx = g["cx_m"].shift(-1) - g["cx_m"].shift(1)
    dy = g["cy_m"].shift(-1) - g["cy_m"].shift(1)
    dt = (g["frame"].shift(-1) - g["frame"].shift(1)) / FPS
    moving = np.hypot(dx, dy) / dt > min_speed
    diff = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(d["vy"], d["vx"]) - np.arctan2(dy, dx))))))
    rotated = moving & (diff > max_angle_deg)
    per_track = rotated[moving].groupby(d.loc[moving, "id"]).mean()
    return {
        "moving_rows": int(moving.sum()),
        "rotated_rows": int(rotated.sum()),
        "rotated_%": round(100 * rotated.sum() / max(moving.sum(), 1), 2),
        "tracks_affected": int((per_track > 0).sum()),
        "tracks_fully_rotated": int((per_track > 0.9).sum()),
        "tracks_moving": int(len(per_track)),
    }
