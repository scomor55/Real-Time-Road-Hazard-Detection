"""Metrics for trajectory prediction, shared by every method.

Errors are Euclidean distances in metres between predicted and true positions
at every future step (10 steps per second).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS_S = (1, 2, 3, 5)
MISS_THRESHOLD_M = 2.0


def displacement_errors(pred: np.ndarray, fut: np.ndarray) -> np.ndarray:
    """Distance (N, fut_steps) between prediction and truth at every future step."""
    return np.linalg.norm(pred - fut, axis=-1)


def metrics(errors: np.ndarray, fps: int = 10, horizons_s=HORIZONS_S, miss_m: float = MISS_THRESHOLD_M) -> dict:
    """Summary of an error matrix (N, fut_steps).

    * ``ADE_3s_m``: average error over all steps up to 3 s (main comparison metric);
    * ``err_<h>s_m``: average error at horizon h;
    * ``miss_<h>s_%``: share of windows whose error at horizon h exceeds ``miss_m``.
    """
    out = {"windows": len(errors), "ADE_3s_m": errors[:, : 3 * fps].mean()}
    for h in horizons_s:
        k = h * fps - 1
        out[f"err_{h}s_m"] = errors[:, k].mean()
        out[f"miss_{h}s_%"] = 100 * (errors[:, k] > miss_m).mean()
    return out


def moving_motor_vehicles(meta: pd.DataFrame, speed_now: np.ndarray, min_speed: float = 1.0) -> np.ndarray:
    """Mask of windows used for the main comparison: motor vehicles moving at least ``min_speed``."""
    return (meta["group"].to_numpy() == "motor vehicle") & (speed_now >= min_speed)