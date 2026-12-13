"""Windows (examples for the models) and the time-based train / validation / test split.

A window is one moment "now" of one road user: ``hist_steps + 1`` past positions
(the last one is now) and ``fut_steps`` future positions to predict. All
positions are in metres. Every model uses the same list of windows, so results
are directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.fluid import track_summary


@dataclass
class WindowConfig:
    """Parameters of windows and split (see configs/data.yaml)."""

    fps: int = 10
    hist_steps: int = 20
    fut_steps: int = 50
    stride: int = 5
    min_track_displacement_m: float = 5.0
    test_recording: str = "TI/20250529_video-2"
    test_b_intersections: tuple = ("FIDRT",)
    val_share: float = 0.2

    @classmethod
    def from_dict(cls, values: dict) -> "WindowConfig":
        return cls(**{k: v for k, v in values.items() if k in cls.__dataclass_fields__})

    @property
    def hist_s(self) -> float:
        return self.hist_steps / self.fps

    @property
    def fut_s(self) -> float:
        return self.fut_steps / self.fps


def kept_tracks(traj: pd.DataFrame, cfg: WindowConfig) -> pd.DataFrame:
    """Track summary of the road users used for windows: parked ones dropped, pedestrians kept."""
    tracks = track_summary(traj)
    parked = (tracks["displacement_m"] < cfg.min_track_displacement_m) & (tracks["type"] != "pedestrian")
    return tracks[~parked]


def track_positions(traj: pd.DataFrame, track_uids, columns=("cx_m", "cy_m")) -> dict[str, np.ndarray]:
    """Positions (n, 2) in metres per track, ordered by frame.

    ``columns`` selects which positions: the published smoothed ones by default, or
    ``("raw_x_m", "raw_y_m")`` from :func:`src.data.fluid.add_raw_positions`.
    """
    sub = traj[traj["track_uid"].isin(set(track_uids))].sort_values("frame")
    return {uid: d[list(columns)].to_numpy() for uid, d in sub.groupby("track_uid")}


def build_windows(traj: pd.DataFrame, cfg: WindowConfig) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """List all windows and assign each one to train, val, test or gap.

    For a track with positions ``p``, window index ``i`` runs from ``hist_steps``
    to ``len(p) - fut_steps - 1`` in steps of ``stride``; the history is
    ``p[i - hist_steps : i + 1]`` and the future ``p[i + 1 : i + fut_steps + 1]``.

    Split: the whole ``test_recording`` is test (test A, an intersection the
    models know), and every recording of ``test_b_intersections`` is ``test_b``
    (an intersection never seen in training). In every other recording the
    boundary is at ``(1 - val_share)`` of its duration; a window is train if it
    ends (now + future) before the boundary, val if it starts (now - history)
    after it, and ``gap`` otherwise, so that no moment in time belongs to both
    a train and a validation window.

    Returns the window table (one row per window, with ``window_id``) and the
    positions per track used to cut the windows.
    """
    tracks = kept_tracks(traj, cfg)
    positions = track_positions(traj, tracks.index)
    rec_end = traj.groupby("recording")["time"].max()

    rows = []
    for uid, d in traj[traj["track_uid"].isin(tracks.index)].sort_values("frame").groupby("track_uid"):
        times, frames = d["time"].to_numpy(), d["frame"].to_numpy()
        rec = d["recording"].iloc[0]
        for i in range(cfg.hist_steps, len(d) - cfg.fut_steps, cfg.stride):
            rows.append((uid, rec, i, frames[i], times[i]))
    windows = pd.DataFrame(rows, columns=["track_uid", "recording", "i", "frame", "t"])

    boundary = windows["recording"].map((1 - cfg.val_share) * rec_end)
    windows["intersection"] = windows["recording"].str.split("/").str[0]
    is_test = windows["recording"] == cfg.test_recording
    is_test_b = windows["intersection"].isin(cfg.test_b_intersections)
    held_out = is_test | is_test_b
    is_train = ~held_out & (windows["t"] + cfg.fut_s <= boundary)
    is_val = ~held_out & (windows["t"] - cfg.hist_s >= boundary)
    windows["split"] = np.select([is_test, is_test_b, is_train, is_val], ["test", "test_b", "train", "val"], default="gap")
    windows["type"] = windows["track_uid"].map(tracks["type"])
    windows["group"] = windows["track_uid"].map(tracks["group"])
    windows.insert(0, "window_id", np.arange(len(windows)))
    return windows, positions


def window_arrays(windows: pd.DataFrame, positions: dict[str, np.ndarray], cfg: WindowConfig) -> tuple[np.ndarray, np.ndarray]:
    """Cut history (N, hist_steps + 1, 2) and future (N, fut_steps, 2) for the given windows."""
    hist = np.empty((len(windows), cfg.hist_steps + 1, 2))
    fut = np.empty((len(windows), cfg.fut_steps, 2))
    for k, (uid, i) in enumerate(zip(windows["track_uid"], windows["i"])):
        p = positions[uid]
        hist[k] = p[i - cfg.hist_steps : i + 1]
        fut[k] = p[i + 1 : i + cfg.fut_steps + 1]
    return hist, fut


def split_overlap_s(windows: pd.DataFrame, cfg: WindowConfig) -> float:
    """Longest stretch of time shared by a train and a validation window of the same recording (0 = no leak)."""
    worst = 0.0
    for _, w in windows[windows["split"].isin(["train", "val"])].groupby("recording"):
        train, val = w[w["split"] == "train"], w[w["split"] == "val"]
        if len(train) and len(val):
            worst = max(worst, (train["t"] + cfg.fut_s).max() - (val["t"] - cfg.hist_s).min())
    return max(worst, 0.0)


def save_windows(path: Path, windows: pd.DataFrame, hist: np.ndarray, fut: np.ndarray) -> None:
    """Save windows in the shared format: ``<path>.npz`` (hist, fut, window_id) and ``<path>_meta.csv``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), hist=hist, fut=fut, window_id=windows["window_id"].to_numpy())
    windows.to_csv(path.parent / f"{path.stem}_meta.csv", index=False)


def load_windows(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load windows saved by :func:`save_windows`; returns (meta, hist, fut) in the same order."""
    path = Path(path)
    arrays = np.load(path.with_suffix(".npz"))
    meta = pd.read_csv(path.parent / f"{path.stem}_meta.csv").set_index("window_id").loc[arrays["window_id"]].reset_index()
    return meta, arrays["hist"], arrays["fut"]


def split_by_time(df: pd.DataFrame, rec_end: pd.Series, cfg: WindowConfig) -> np.ndarray:
    """Split of single moments (rows with ``recording`` and ``time``), without the gap.

    Used to describe the split (minutes, tracks, conflicts per split); windows
    themselves are assigned in :func:`build_windows`.
    """
    end = df["recording"].map(rec_end)
    is_val = df["time"] >= (1 - cfg.val_share) * end
    is_test_b = df["recording"].str.split("/").str[0].isin(cfg.test_b_intersections)
    return np.where(df["recording"] == cfg.test_recording, "test",
                    np.where(is_test_b, "test_b", np.where(is_val, "val", "train")))

def validation_half(meta: pd.DataFrame, block_s: float = 60.0) -> np.ndarray:
    """Which half of validation a window belongs to: ``"stop"``, ``"report"`` or ``""`` (not validation).

    Validation time is cut into blocks of ``block_s`` seconds (by the moment
    "now"); blocks alternate between the two halves. Early stopping and the
    learning-rate schedule look only at the ``stop`` half, and models are
    compared on the ``report`` half, so the reported number is not the one the
    training already picked the best epoch on.
    """
    block = np.floor(meta["t"].to_numpy() / block_s).astype(int)
    half = np.where(block % 2 == 0, "stop", "report")
    return np.where(meta["split"].to_numpy() == "val", half, "")
