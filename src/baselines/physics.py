"""Physics baselines: constant velocity and constant acceleration.

Both work on window arrays: ``hist`` (N, H + 1, 2) with the last point being
"now", positions in metres. They return predicted future positions
(N, fut_steps, 2) in metres, the shared prediction format.
"""

from __future__ import annotations

import numpy as np


def future_times(fut_steps: int, fps: int = 10) -> np.ndarray:
    """Prediction times 0.1 s, 0.2 s, ... as a column (fut_steps, 1)."""
    return (np.arange(1, fut_steps + 1) / fps)[:, None]


def velocity(hist: np.ndarray, lag: int, end: int = 0, fps: int = 10) -> np.ndarray:
    """Velocity (N, 2) in m/s from the displacement over ``lag`` steps.

    ``end`` shifts the measurement into the past: 0 means the velocity "now",
    ``end = k`` the velocity ``k`` steps ago.
    """
    last = hist.shape[1] - 1 - end
    if lag < 1 or last - lag < 0:
        raise ValueError(f"velocity over {lag} steps ending {end} steps ago needs {lag + end + 1} points, "
                         f"history has {hist.shape[1]}")
    return (hist[:, last] - hist[:, last - lag]) / (lag / fps)


def speed(hist: np.ndarray, lag: int = 5, fps: int = 10) -> np.ndarray:
    """Speed (N,) in m/s over the last ``lag`` steps of history."""
    return np.linalg.norm(velocity(hist, lag, fps=fps), axis=1)


def constant_velocity(hist: np.ndarray, fut_steps: int, velocity_lag: int = 1, fps: int = 10) -> np.ndarray:
    """Move along a straight line at the velocity of the last ``velocity_lag`` steps."""
    v = velocity(hist, velocity_lag, fps=fps)
    return hist[:, -1][:, None, :] + future_times(fut_steps, fps)[None] * v[:, None, :]


def constant_acceleration(hist: np.ndarray, fut_steps: int, velocity_lag: int = 1,
                          acceleration_lag: int = 10, fps: int = 10, stop: bool = False) -> np.ndarray:
    """p(t) = p_now + v t + a t^2 / 2.

    v is the velocity of the last ``velocity_lag`` steps; a is the change of
    that velocity over the last ``acceleration_lag`` steps. Needs
    ``acceleration_lag + velocity_lag`` steps of history.

    With ``stop=True`` a braking road user stops and stays instead of reversing.
    Only the part of a along the direction of motion decides braking (the
    sideways part only turns); the stop time is |v| / (-a_along), and after it
    the time is held at the stop time, so the position no longer changes.
    """
    v_now = velocity(hist, velocity_lag, fps=fps)
    v_before = velocity(hist, velocity_lag, end=acceleration_lag, fps=fps)
    a = (v_now - v_before) / (acceleration_lag / fps)
    t = future_times(fut_steps, fps)[None, :, 0]                      # (1, fut_steps)
    if stop:
        speed_now = np.linalg.norm(v_now, axis=1)
        a_along = (a * v_now).sum(axis=1) / np.maximum(speed_now, 1e-6)
        braking = (a_along < 0) & (speed_now > 1e-6)
        t_stop = np.where(braking, speed_now / np.maximum(-a_along, 1e-6), np.inf)
        t = np.minimum(t, t_stop[:, None])
    t = t[..., None]
    return hist[:, -1][:, None, :] + v_now[:, None, :] * t + 0.5 * a[:, None, :] * t**2
