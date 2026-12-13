"""Evaluation by subgroup: situation, road-user group, manoeuvre and intersection.

The labels may use the future (e.g. "starts moving within 5 s", the turn from the
route file): they are only used to split the evaluation, never as model inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.baselines.physics import speed
from src.evaluation.metrics import metrics

SITUATIONS = ("moving", "slow", "starting from standstill", "standing")
MANOEUVRES = {"s": "straight", "l": "left", "r": "right", "t": "U-turn"}


def situations(hist: np.ndarray, fut: np.ndarray, moving_speed: float = 1.0, standing_speed: float = 0.5,
               start_displacement: float = 2.0) -> np.ndarray:
    """Situation of every window.

    * ``moving``: speed over the last 0.5 s at least ``moving_speed`` (the main metric uses these);
    * ``slow``: between ``standing_speed`` and ``moving_speed``;
    * ``starting from standstill``: standing now, more than ``start_displacement`` metres away after 5 s;
    * ``standing``: standing now and still there after 5 s.
    """
    v = speed(hist, 5)
    moved = np.linalg.norm(fut[:, -1] - hist[:, -1], axis=1)
    return np.select([v >= moving_speed, v >= standing_speed, moved > start_displacement],
                     ["moving", "slow", "starting from standstill"], default="standing")


def evaluation_labels(meta: pd.DataFrame, hist: np.ndarray, fut: np.ndarray, routes: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per window: situation, group, type, manoeuvre (from the route file, motor vehicles), intersection, track."""
    labels = pd.DataFrame({
        "situation": situations(hist, fut),
        "group": meta["group"].to_numpy(),
        "type": meta["type"].to_numpy(),
        "intersection": meta["intersection"].to_numpy(),
        "track_uid": meta["track_uid"].to_numpy(),
    })
    turn = pd.Series(np.nan, index=labels.index, dtype=object)
    if routes is not None:
        turn = labels["track_uid"].map(routes.set_index("track_uid")["turn"].map(MANOEUVRES))
    labels["manoeuvre"] = turn.fillna("unknown").to_numpy()
    return labels


def subgroup_metrics(errors: np.ndarray, labels: pd.DataFrame, by, mask: np.ndarray | None = None,
                     min_windows: int = 30) -> pd.DataFrame:
    """Metrics per subgroup (rows with fewer than ``min_windows`` windows are left out)."""
    by = [by] if isinstance(by, str) else list(by)
    keep = np.ones(len(errors), bool) if mask is None else mask
    labels = labels.reset_index(drop=True)          # group indices must be row positions of ``errors``
    rows = []
    for key, idx in labels[keep].groupby(by[0] if len(by) == 1 else by).groups.items():
        if len(idx) < min_windows:
            continue
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **metrics(errors[np.asarray(idx)])})
    return pd.DataFrame(rows)
