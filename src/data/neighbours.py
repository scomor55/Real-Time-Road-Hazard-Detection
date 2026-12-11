"""Neighbours of every window: the nearest other road users at the moment "now".

For each window we keep up to ``k`` other road users that are within
``radius_m`` of our road user at the same frame, nearest first. Parked
vehicles are included (they block lanes), and so are pedestrians.

Only information up to "now" is used: the neighbour's position in the frame
"now" and its velocity from the displacement over the last ``lag`` frames
(0.5 s by default). Features are stored in the intersection's coordinates;
:func:`src.training.data.neighbour_inputs` turns them into the frame of our
road user.

The positions are the same ones the windows use (smoothed by default, see
data/README.md), so the neighbours carry the same small smoothing look-ahead
as our own history; with ``columns=("raw_x_m", "raw_y_m")`` they are built
from raw positions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.fluid import CLASS_GROUPS

NEIGHBOUR_GROUPS = ("motor vehicle", "two/three-wheeler", "pedestrian")
FEATURE_NAMES = ("present", "x_m", "y_m", "vx_mps", "vy_mps") + tuple(f"is_{g}" for g in NEIGHBOUR_GROUPS)
SOURCE_COLUMNS = ("recording", "frame", "track_uid", "type")  # plus the position columns


def track_velocities(traj: pd.DataFrame, columns=("cx_m", "cy_m"), lag: int = 5, fps: int = 10) -> np.ndarray:
    """Velocity (rows, 2) in m/s of every row of ``traj`` from positions ``lag`` frames earlier.

    At the start of a track, where there are fewer than ``lag`` earlier frames,
    the earliest frame of the track is used; on the very first frame the
    velocity is 0. ``traj`` must be sorted by track and frame.
    """
    uid = traj["track_uid"].to_numpy()
    frame = traj["frame"].to_numpy()
    pos = traj[list(columns)].to_numpy(float)
    start = np.r_[0, np.flatnonzero(uid[1:] != uid[:-1]) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(uid)]))       # first row of the track of every row
    row = np.arange(len(uid))
    prev = np.maximum(row - lag, first)
    dt = (frame - frame[prev]) / fps
    v = np.zeros_like(pos)
    ok = dt > 0
    v[ok] = (pos[ok] - pos[prev[ok]]) / dt[ok, None]
    return v


def neighbour_features(windows: pd.DataFrame, traj: pd.DataFrame, k: int = 8, radius_m: float = 50.0,
                       columns=("cx_m", "cy_m"), lag: int = 5, fps: int = 10) -> np.ndarray:
    """Array (windows, k, len(FEATURE_NAMES)) of the nearest road users at the frame "now".

    ``windows`` needs ``recording``, ``frame`` (the frame "now") and ``track_uid``;
    ``traj`` all rows of the same recordings (every road user, parked ones too).
    Missing neighbours are rows of zeros (``present`` = 0).
    """
    t = traj[list(SOURCE_COLUMNS) + list(columns)].sort_values(["track_uid", "frame"]).reset_index(drop=True)
    vel = track_velocities(t, columns, lag, fps)
    group = t["type"].map(CLASS_GROUPS).map({g: i for i, g in enumerate(NEIGHBOUR_GROUPS)}).fillna(-1).to_numpy(int)
    pos = t[list(columns)].to_numpy(float)

    # Rows of the same (recording, frame) next to each other.
    key = t["recording"].astype(str) + "#" + t["frame"].astype(str)
    order = np.argsort(key.to_numpy(), kind="stable")
    keys_sorted = key.to_numpy()[order]
    uniq, start = np.unique(keys_sorted, return_index=True)
    end = np.r_[start[1:], len(keys_sorted)]
    uids_sorted = t["track_uid"].to_numpy()[order]

    out = np.zeros((len(windows), k, len(FEATURE_NAMES)), np.float32)
    wkey = (windows["recording"].astype(str) + "#" + windows["frame"].astype(str)).to_numpy()
    wuid = windows["track_uid"].to_numpy()
    for key_value, rows in pd.Series(np.arange(len(windows))).groupby(wkey):
        g = np.searchsorted(uniq, key_value)
        if g >= len(uniq) or uniq[g] != key_value:           # a missing frame must not fall back to the next key
            raise KeyError(f"frame {key_value} of a window is not in the trajectories")
        members = order[start[g]:end[g]]                     # rows of traj present at this frame
        if len(members) < 2:
            continue
        p, v, grp, uids = pos[members], vel[members], group[members], uids_sorted[start[g]:end[g]]
        rows = rows.to_numpy()
        me = pd.Index(uids).get_indexer(wuid[rows])
        if (me < 0).any():                                    # the road user itself must be present at "now"
            raise KeyError(f"road user of a window is missing in frame {key_value}")
        d = np.linalg.norm(p[me][:, None, :] - p[None, :, :], axis=-1)   # (windows here, members)
        d[np.arange(len(rows)), me] = np.inf                            # not our own road user
        d[d > radius_m] = np.inf
        nearest = np.argsort(d, axis=1)[:, :k]
        dist = np.take_along_axis(d, nearest, axis=1)
        present = np.isfinite(dist)
        sel = np.where(present, nearest, 0)
        feats = np.concatenate([present[..., None], p[sel], v[sel],
                                np.stack([grp[sel] == i for i in range(len(NEIGHBOUR_GROUPS))], -1)], -1)
        feats[~present] = 0
        out[rows, : feats.shape[1]] = feats
    return out
