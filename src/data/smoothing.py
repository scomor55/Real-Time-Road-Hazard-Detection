"""Smoothing of raw positions that uses only the past (causal filters).

FLUID's published positions (``cx_m``, ``cy_m``) are smoothed with a centred
Savitzky-Golay filter over 9 frames, so the position at time t already uses
detections up to 0.4 s later (``notebooks/05_leakage_checks.ipynb``). A live
system cannot do that. The filters here estimate the position at t from the raw
detections at t and before only:

* ``sg``: one-sided Savitzky-Golay. A polynomial of order ``order`` is fitted to
  the last ``length`` raw points by least squares and evaluated at "now".
* ``holt``: double exponential smoothing (level and trend), weights ``alpha``
  for the level and ``beta`` for the trend.
* ``kalman``: constant-velocity Kalman filter per axis, measurement noise
  ``meas_std_m`` and random acceleration ``accel_std_mps2``.

Rows without a raw detection (``isReal == 0``, filled in by FLUID by
interpolation, which uses a later detection) are treated as missing: the
filters predict through them instead of using them.

All filters work on many tracks at once: positions (m, T, 2) padded to the
longest track, ``valid`` (m, T) marks real detections, and steps after the end
of a track are ignored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def causal_sg(raw: np.ndarray, valid: np.ndarray, length: int = 7, order: int = 1) -> np.ndarray:
    """One-sided Savitzky-Golay estimate at every step.

    At step t a polynomial of order ``order`` is fitted to the valid points among
    t - length + 1 ... t (fewer at the start of a track) and evaluated at t.
    With fewer than ``order + 1`` valid points the last valid point is kept.
    """
    m, n, d = raw.shape
    x = np.arange(-length + 1, 1, dtype=float)  # times of the window relative to now
    basis = np.vander(x, order + 1, increasing=True)  # (length, order + 1)
    out = np.empty((m, n, d))
    pad = np.concatenate([np.zeros((m, length - 1, d)), raw], axis=1)
    w = np.concatenate([np.zeros((m, length - 1), bool), valid], axis=1).astype(float)
    last = raw[:, 0].astype(float).copy()
    for t in range(n):
        win, wt = pad[:, t : t + length], w[:, t : t + length]  # (m, length, d), (m, length)
        a = np.einsum("ml,lp,lq->mpq", wt, basis, basis)  # weighted normal equations
        b = np.einsum("ml,lp,mld->mpd", wt, basis, win)
        enough = wt.sum(axis=1) >= order + 1
        est = last.copy()
        if enough.any():
            coef = np.linalg.solve(a[enough], b[enough])  # (k, order + 1, d)
            est[enough] = coef[:, 0]  # value at x = 0
        last = np.where(valid[:, t, None], raw[:, t], last)
        out[:, t] = np.where(enough[:, None], est, last)
    return out


def holt(raw: np.ndarray, valid: np.ndarray, alpha: float = 0.5, beta: float = 0.3) -> np.ndarray:
    """Double exponential smoothing (level and trend per step)."""
    m, n, d = raw.shape
    out = np.empty((m, n, d))
    level = raw[:, 0].astype(float).copy()
    trend = np.zeros((m, d))
    out[:, 0] = level
    for t in range(1, n):
        predicted = level + trend
        new_level = alpha * raw[:, t] + (1 - alpha) * predicted
        new_trend = beta * (new_level - level) + (1 - beta) * trend
        ok = valid[:, t, None]
        level, trend = np.where(ok, new_level, predicted), np.where(ok, new_trend, trend)
        out[:, t] = level
    return out


def kalman_cv(raw: np.ndarray, valid: np.ndarray, fps: float = 10.0, meas_std_m: float = 0.05,
              accel_std_mps2: float = 2.0) -> np.ndarray:
    """Constant-velocity Kalman filter, every axis separately (state: position and velocity)."""
    m, n, d = raw.shape
    dt = 1.0 / fps
    q11, q12, q22 = (dt ** 4 / 4, dt ** 3 / 2, dt ** 2)
    q11, q12, q22 = (v * accel_std_mps2 ** 2 for v in (q11, q12, q22))
    r = meas_std_m ** 2
    pos = raw[:, 0].astype(float).copy()  # (m, d)
    vel = np.zeros((m, d))
    p11, p12, p22 = np.full(m, r), np.zeros(m), np.full(m, 25.0)  # same covariance for both axes
    out = np.empty((m, n, d))
    out[:, 0] = pos
    for t in range(1, n):
        pos = pos + dt * vel
        p11, p12, p22 = (p11 + 2 * dt * p12 + dt * dt * p22 + q11, p12 + dt * p22 + q12, p22 + q22)
        ok = valid[:, t]
        s = p11 + r
        k1, k2 = p11 / s, p12 / s
        innov = raw[:, t] - pos
        pos = np.where(ok[:, None], pos + k1[:, None] * innov, pos)
        vel = np.where(ok[:, None], vel + k2[:, None] * innov, vel)
        n11, n12, n22 = (1 - k1) * p11, (1 - k1) * p12, p22 - k2 * p12
        p11, p12, p22 = np.where(ok, n11, p11), np.where(ok, n12, p12), np.where(ok, n22, p22)
        out[:, t] = pos
    return out


FILTERS = {"sg": causal_sg, "holt": holt, "kalman": kalman_cv}


def add_causal_positions(traj: pd.DataFrame, method: str, columns=("causal_x_m", "causal_y_m"), **params) -> pd.DataFrame:
    """Add positions smoothed with a causal filter from the raw positions.

    ``traj`` needs ``raw_x_m``, ``raw_y_m`` (:func:`src.data.fluid.add_raw_positions`),
    ``isReal``, ``track_uid`` and ``frame``; every track must have consecutive
    frames. Returns a copy with ``columns`` added.
    """
    d = traj.sort_values(["track_uid", "frame"])
    codes, uids = pd.factorize(d["track_uid"])
    step = d.groupby("track_uid", sort=False).cumcount().to_numpy()
    m, n = len(uids), step.max() + 1
    raw = np.zeros((m, n, 2))
    valid = np.zeros((m, n), bool)
    raw[codes, step] = d[["raw_x_m", "raw_y_m"]].to_numpy(float)
    valid[codes, step] = d["isReal"].to_numpy() == 1
    smoothed = FILTERS[method](raw, valid, **params)
    out = traj.copy()
    out.loc[d.index, list(columns)] = smoothed[codes, step]
    return out
