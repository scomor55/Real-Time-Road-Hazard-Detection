"""From windows (meta, hist, fut) and context features to model inputs and targets in the chosen frame.

Every model gets one flat input vector per window, laid out as

    [history | road-user type (8) | signal state (13, optional) | neighbours (K x 8, optional)]

* MLP: the history points without "now" (in ``relative`` / ``agent`` it is always (0, 0)), 20 x 2;
* sequence models: per history step the position and the displacement from the
  previous step, 21 x 4 (the displacement of the first step is 0).

``scaled`` marks the columns the normaliser standardises (history only); the
type and signal columns are 0 / 1 or small numbers already, the neighbour
columns are divided by fixed scales (positions by 10 m, velocities by 5 m/s).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.fluid import check_model_inputs
from src.data.neighbours import FEATURE_NAMES as NEIGHBOUR_FEATURES
from src.data.signals import FEATURE_NAMES as SIGNAL_FEATURES
from src.models.frames import frame_of, to_frame
from src.models.mlp import ROAD_USER_TYPES, type_one_hot

NEIGHBOUR_POSITION_SCALE_M = 10.0
NEIGHBOUR_VELOCITY_SCALE_MPS = 5.0
CONTEXTS = ("signal", "neighbours")
# Columns of the FLUID files each part of the input comes from (checked against the forbidden list).
SOURCE_COLUMNS = {
    "history": ("cx_m", "cy_m", "frame", "id"),
    "type": ("type",),
    "signal": ("entry_direction", "direction", "movement", "begin_time", "end_time", "state"),
    "neighbours": ("cx_m", "cy_m", "frame", "id", "type"),
}


def sequence_inputs(hist_in_frame: np.ndarray) -> np.ndarray:
    """Per step: position and displacement from the previous step, (N, T, 4)."""
    step = np.diff(hist_in_frame, axis=1, prepend=hist_in_frame[:, :1])
    return np.concatenate([hist_in_frame, step], axis=-1).astype(np.float32)


def neighbour_inputs(neighbours: np.ndarray, hist: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Neighbour features (N, K, 8) from intersection coordinates into our road user's frame.

    Position relative to our road user "now", velocity rotated by the frame's
    angle, both divided by fixed scales; the presence and group columns stay as they are.
    """
    nb = neighbours.astype(np.float32).copy()
    present = nb[..., 0:1] > 0.5
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    dx, dy = nb[..., 1] - hist[:, -1, None, 0], nb[..., 2] - hist[:, -1, None, 1]
    vx, vy = nb[..., 3].copy(), nb[..., 4].copy()            # copies: nb is changed in place below
    nb[..., 1] = (c * dx + s * dy) / NEIGHBOUR_POSITION_SCALE_M
    nb[..., 2] = (-s * dx + c * dy) / NEIGHBOUR_POSITION_SCALE_M
    nb[..., 3] = (c * vx + s * vy) / NEIGHBOUR_VELOCITY_SCALE_MPS
    nb[..., 4] = (-s * vx + c * vy) / NEIGHBOUR_VELOCITY_SCALE_MPS
    return np.where(present, nb, 0).astype(np.float32)


def model_data(meta: pd.DataFrame, hist: np.ndarray, fut: np.ndarray, frame: str = "agent",
               heading_lag: int = 10, min_displacement: float = 0.5, model: str = "mlp",
               signal: np.ndarray | None = None, neighbours: np.ndarray | None = None) -> dict:
    """Inputs ``x`` (N, F), targets ``y`` (N, fut_steps, 2) in the frame, the frame and the input layout.

    ``signal`` (N, 11) and ``neighbours`` (N, K, 8) are the context features of
    the same windows in the same order (from ``data/processed/*_features.npz``);
    leave them out for a model without that context. ``origin`` and ``angle``
    map predictions back with :func:`src.models.frames.from_frame`.
    """
    used = ["history", "type"] + [name for name, part in (("signal", signal), ("neighbours", neighbours))
                                  if part is not None]
    check_model_inputs([c for part in used for c in SOURCE_COLUMNS[part]])
    origin, angle = frame_of(hist, frame, heading_lag, min_displacement)
    h = to_frame(hist, origin, angle)
    if model == "mlp":
        points = h if frame == "global" else h[:, :-1]      # same as src.models.mlp.model_inputs
        x_hist = points.reshape(len(points), -1).astype(np.float32)
        n_hist = x_hist.shape[1]
        seq_shape = None
    else:
        seq = sequence_inputs(h)
        seq_shape = list(seq.shape[1:])
        x_hist, n_hist = seq.reshape(len(seq), -1), seq.shape[1] * seq.shape[2]
    parts, names = [x_hist, type_one_hot(meta["type"])], [f"type_{t}" for t in ROAD_USER_TYPES]
    if signal is not None:
        parts.append(signal.astype(np.float32))
        names += list(SIGNAL_FEATURES)
    n_static = sum(p.shape[1] for p in parts[1:])
    nb_shape = None
    if neighbours is not None:
        nb = neighbour_inputs(neighbours, hist, angle)
        nb_shape = list(nb.shape[1:])
        parts.append(nb.reshape(len(nb), -1))
        names += [f"nb{j}_{f}" for j in range(nb.shape[1]) for f in NEIGHBOUR_FEATURES]
    x = np.concatenate(parts, axis=1).astype(np.float32)
    del parts
    scaled = np.zeros(x.shape[1], bool)
    scaled[:n_hist] = True
    y = to_frame(fut, origin, angle).astype(np.float32)
    layout = {"n_history": int(n_hist), "seq_shape": seq_shape, "n_static": int(n_static), "nb_shape": nb_shape}
    return {"x": x, "y": y, "scaled": scaled, "n_position_columns": int(n_hist), "layout": layout,
            "static_names": names, "origin": origin, "angle": angle}


def load_context(path, window_ids: np.ndarray) -> np.ndarray:
    """Features from a ``*_features.npz`` file in the order of ``window_ids``."""
    data = np.load(path)
    index = pd.Index(data["window_id"]).get_indexer(window_ids)
    if (index < 0).any():
        raise ValueError(f"{(index < 0).sum()} windows have no features in {path}")
    return data["features"][index]
