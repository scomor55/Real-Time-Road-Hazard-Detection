"""From windows (meta, hist, fut) to model inputs and targets in the chosen frame."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.frames import frame_of, to_frame
from src.models.mlp import model_inputs


def model_data(meta: pd.DataFrame, hist: np.ndarray, fut: np.ndarray, frame: str,
               heading_lag: int = 10, min_displacement: float = 0.5) -> dict:
    """Inputs ``x`` (N, F), targets ``y`` (N, fut_steps, 2) in the frame, and the frame itself.

    ``origin`` and ``angle`` map predictions back to the intersection's
    coordinates with :func:`src.models.frames.from_frame`.
    """
    origin, angle = frame_of(hist, frame, heading_lag, min_displacement)
    x, n_position_columns = model_inputs(to_frame(hist, origin, angle), meta["type"], frame)
    y = to_frame(fut, origin, angle).astype(np.float32)
    return {"x": x, "y": y, "n_position_columns": n_position_columns, "origin": origin, "angle": angle}
