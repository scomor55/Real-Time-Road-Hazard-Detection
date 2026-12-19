"""Checks of the causal smoothing filters on cases with a known answer."""

import numpy as np
import pandas as pd
import pytest

from src.data.smoothing import FILTERS, add_causal_positions

SETTINGS = {"sg": dict(length=7, order=1), "holt": dict(alpha=0.6, beta=0.1), "kalman": dict()}


def line(n=80, speed=10.0):
    t = np.arange(n) / 10
    return np.stack([speed * t, 0.5 * speed * t], axis=1)


@pytest.mark.parametrize("method", list(FILTERS))
def test_filters_use_only_the_past(method):
    raw = line() + np.random.default_rng(0).normal(0, 0.05, (80, 2))
    changed = raw.copy()
    changed[41:] += 30.0  # the future changes completely
    valid = np.ones((1, 80), bool)
    a = FILTERS[method](raw[None], valid, **SETTINGS[method])[0]
    b = FILTERS[method](changed[None], valid, **SETTINGS[method])[0]
    assert np.allclose(a[:41], b[:41])


@pytest.mark.parametrize("method", list(FILTERS))
def test_filters_follow_a_straight_line_without_lag(method):
    raw = line()
    est = FILTERS[method](raw[None], np.ones((1, 80), bool), **SETTINGS[method])[0]
    assert np.allclose(est[60:], raw[60:], atol=0.02)  # after the start-up the estimate is on the line


@pytest.mark.parametrize("method", list(FILTERS))
def test_rows_without_detection_are_not_used(method):
    raw = line()
    valid = np.ones((1, 80), bool)
    valid[0, 50] = False
    garbage = raw.copy()
    garbage[50] = [999.0, -999.0]  # an interpolated row must not pull the estimate
    a = FILTERS[method](raw[None], valid, **SETTINGS[method])[0]
    b = FILTERS[method](garbage[None], valid, **SETTINGS[method])[0]
    assert np.allclose(a, b)


def test_tracks_are_filtered_separately():
    rows = []
    for uid, offset in (("r/1", 0.0), ("r/2", 500.0)):
        p = line(40) + offset
        rows.append(pd.DataFrame({"track_uid": uid, "frame": np.arange(40), "isReal": 1,
                                  "raw_x_m": p[:, 0], "raw_y_m": p[:, 1]}))
    traj = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=0)  # order must not matter
    out = add_causal_positions(traj, "holt", alpha=0.6, beta=0.1)
    first = out[out["track_uid"] == "r/1"].sort_values("frame")
    second = out[out["track_uid"] == "r/2"].sort_values("frame")
    assert np.allclose(second["causal_x_m"].to_numpy() - first["causal_x_m"].to_numpy(), 500.0)
