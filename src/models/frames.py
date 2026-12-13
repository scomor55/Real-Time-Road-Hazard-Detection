"""Coordinate frames for the learned models.

* ``global``: the intersection's own coordinates in metres, as in the windows.
* ``relative``: origin moved to the position "now" (last history point); axes as in ``global``.
* ``agent``: origin at "now" and the x axis along the direction of motion, so a
  road user always drives "to the right" in its own frame.

Distances do not change under a shift and a rotation, so errors computed in
any of these frames are the same as errors in the intersection's coordinates.
"""

from __future__ import annotations

import numpy as np

FRAMES = ("global", "relative", "agent")


def heading(hist: np.ndarray, lag: int = 10, min_displacement: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Direction of motion (N,) in radians, from positions only, and whether it is known (N,).

    The direction is that of the displacement over the last ``lag`` steps. If
    the road user moved less than ``min_displacement`` metres in that time, the
    displacement over the whole history is used. If it barely moved in the whole
    history, the direction is unknown and set to 0 (the intersection's x axis).
    """
    now = hist[:, -1]
    recent = now - hist[:, -1 - lag]
    whole = now - hist[:, 0]
    use_recent = np.linalg.norm(recent, axis=1) >= min_displacement
    d = np.where(use_recent[:, None], recent, whole)
    known = np.linalg.norm(d, axis=1) >= min_displacement
    angle = np.where(known, np.arctan2(d[:, 1], d[:, 0]), 0.0)
    return angle, known


def to_frame(points: np.ndarray, origin: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Points (N, T, 2) into the frame with the given origin (N, 2) and x axis at ``angle`` (N,)."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    d = points - origin[:, None, :]
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)


def from_frame(points: np.ndarray, origin: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_frame`: back to the intersection's coordinates."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    x, y = points[..., 0], points[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1) + origin[:, None, :]


def frame_of(hist: np.ndarray, frame: str, lag: int = 10, min_displacement: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Origin (N, 2) and angle (N,) of the chosen frame for every window."""
    n = len(hist)
    if frame == "global":
        return np.zeros((n, 2)), np.zeros(n)
    if frame == "relative":
        return hist[:, -1].copy(), np.zeros(n)
    if frame == "agent":
        return hist[:, -1].copy(), heading(hist, lag, min_displacement)[0]
    raise ValueError(f"unknown frame {frame!r}, expected one of {FRAMES}")
