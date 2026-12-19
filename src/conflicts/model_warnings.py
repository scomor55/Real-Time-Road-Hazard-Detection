"""Predictions of a trained model for the warning loop.

The warnings (:mod:`src.conflicts.warnings`) need a prediction for every road
user with 2 s of history at every frame, not only at the windows used for
training (every 0.5 s, with 5 s of future). This module builds the model inputs
for exactly those rows: the history from the warning agents, the type, and the
nearest neighbours at that frame from all road users of the recording, with the
same features and the same frame of reference as in training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.neighbours import neighbour_features
from src.models.build import build_net
from src.models.frames import from_frame
from src.training.data import model_data
from src.training.train import load_checkpoint, predict


def eligible_rows(agents: pd.DataFrame) -> np.ndarray:
    """Index of the rows of ``agents`` that take part in the warnings (full history, known velocity)."""
    return agents.index[agents["has_history"] & agents["past_vx"].notna()].to_numpy()


def model_predictions(agents: pd.DataFrame, traj: pd.DataFrame, checkpoint: Path, hist_steps: int = 20,
                      batch_size: int = 16384) -> np.ndarray:
    """Predicted future positions (len(agents), fut_steps, 2) of a checkpoint, NaN for rows that do not take part.

    ``agents`` comes from :func:`src.conflicts.warnings.add_history_columns` (one
    recording, with ``recording``, ``track_uid`` and ``type``); ``traj`` holds all
    rows of the same recording, parked road users too, for the neighbours.
    Only models with ``context`` empty or ``["neighbours"]`` are supported.
    """
    model, settings = load_checkpoint(Path(checkpoint), build_net)
    context = settings.get("context", [])
    if set(context) - {"neighbours"}:
        raise ValueError(f"context {context} is not supported in the warning loop")
    idx = eligible_rows(agents)
    pos = agents[["cx_m", "cy_m"]].to_numpy()
    hist = pos[idx[:, None] + np.arange(-hist_steps, 1)]
    meta = agents.loc[idx, ["recording", "frame", "track_uid", "type"]].reset_index(drop=True)
    neighbours = neighbour_features(meta, traj) if "neighbours" in context else None
    fut_steps = settings["fut_steps"]
    d = model_data(meta, hist, np.zeros((len(idx), fut_steps, 2)), settings["frame"], settings["heading_lag_steps"],
                   settings["min_heading_displacement_m"], settings["model"], None, neighbours)
    pred = from_frame(predict(model, d["x"], batch_size=batch_size), d["origin"], d["angle"])
    out = np.full((len(agents), fut_steps, 2), np.nan, np.float32)
    out[idx] = pred
    return out
