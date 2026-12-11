"""MLP over the history of one road user.

Input: the history points in the chosen frame (see :mod:`src.models.frames`)
and the road-user type as a one-hot vector. Output: the 50 future positions
(5 s at 10 Hz) in the same frame.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.data.fluid import CLASS_GROUPS

ROAD_USER_TYPES = tuple(CLASS_GROUPS)  # fixed order of the one-hot columns


def type_one_hot(types) -> np.ndarray:
    """One-hot (N, len(ROAD_USER_TYPES)) of the road-user type; unknown types are all zeros."""
    types = np.asarray(types)
    return np.stack([types == t for t in ROAD_USER_TYPES], axis=1).astype(np.float32)


def model_inputs(hist_in_frame: np.ndarray, types, frame: str) -> tuple[np.ndarray, int]:
    """Flat inputs (N, F) and the number of position columns at the start.

    In ``relative`` and ``agent`` the last history point is always (0, 0), so it is left out.
    """
    points = hist_in_frame if frame == "global" else hist_in_frame[:, :-1]
    positions = points.reshape(len(points), -1)
    return np.concatenate([positions, type_one_hot(types)], axis=1).astype(np.float32), positions.shape[1]


class MLP(nn.Module):
    """Fully connected layers with ReLU; the last layer gives fut_steps x 2 coordinates."""

    def __init__(self, n_inputs: int, fut_steps: int = 50, hidden=(256, 256)):
        super().__init__()
        layers, n = [], n_inputs
        for h in hidden:
            layers += [nn.Linear(n, h), nn.ReLU()]
            n = h
        layers.append(nn.Linear(n, fut_steps * 2))
        self.net = nn.Sequential(*layers)
        self.fut_steps = fut_steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, self.fut_steps, 2)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
