"""MLP over the history of one road user, and the output head shared by all models.

Input: the history points in the chosen frame (see :mod:`src.models.frames`),
the road-user type as a one-hot vector and, optionally, context features
(signal state, neighbours) as one flat vector. Output: the 50 future
positions (5 s at 10 Hz) in the same frame; with ``modes`` > 1, ``modes``
alternative futures and a score for each (see :class:`Head`).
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


class Head(nn.Module):
    """Fully connected layers with ReLU (and dropout, if set) ending in the future positions.

    ``modes`` = 1: output (N, fut_steps, 2). ``modes`` = K > 1: a tuple of K
    futures (N, K, fut_steps, 2) and K scores (N, K) (logits of the probability
    that each future is the right one).
    """

    def __init__(self, n_inputs: int, fut_steps: int = 50, hidden=(256, 256), dropout: float = 0.0, modes: int = 1):
        super().__init__()
        layers, n = [], n_inputs
        for h in hidden:
            layers += [nn.Linear(n, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            n = h
        layers.append(nn.Linear(n, modes * fut_steps * 2 + (modes if modes > 1 else 0)))
        self.net = nn.Sequential(*layers)
        self.fut_steps = fut_steps
        self.modes = modes

    def forward(self, x: torch.Tensor):
        out = self.net(x)
        if self.modes == 1:
            return out.view(-1, self.fut_steps, 2)
        k, t = self.modes, self.fut_steps
        return out[:, : k * t * 2].reshape(-1, k, t, 2), out[:, k * t * 2:]


class MLP(Head):
    """The MLP model: the head applied directly to the flat input vector."""


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
