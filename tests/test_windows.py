"""Checks of windows, split, physics baselines and metrics on cases with a known answer."""

import numpy as np
import pandas as pd

from src.baselines.physics import constant_acceleration, constant_velocity, speed
from src.data.windows import WindowConfig, build_windows, split_overlap_s, window_arrays
from src.evaluation.metrics import displacement_errors, metrics


def straight_track(uid, recording, n, v=(10.0, 0.0), a=(0.0, 0.0), fps=10):
    t = np.arange(n) / fps
    x = v[0] * t + 0.5 * a[0] * t**2
    y = v[1] * t + 0.5 * a[1] * t**2
    return pd.DataFrame({"recording": recording, "id": uid, "track_uid": f"{recording}/{uid}", "frame": np.arange(n),
                         "time": t, "cx_m": x, "cy_m": y, "type": "car", "group": "motor vehicle",
                         "entry_direction": "E", "exit_direction": "W", "isReal": 1, "confidence": 0.9,
                         "speed_smooth": 10.0})


def toy_traj():
    return pd.concat([straight_track(1, "rec-a", 600), straight_track(2, "rec-b", 600)], ignore_index=True)


def test_window_shapes_and_split_without_leak():
    cfg = WindowConfig(test_recording="rec-b")
    windows, positions = build_windows(toy_traj(), cfg)
    hist, fut = window_arrays(windows, positions, cfg)
    assert hist.shape[1:] == (21, 2) and fut.shape[1:] == (50, 2)
    assert set(windows["split"]) == {"train", "val", "test", "gap"}
    assert (windows.loc[windows["recording"] == "rec-b", "split"] == "test").all()
    assert split_overlap_s(windows, cfg) == 0.0


def test_history_ends_now_and_future_follows():
    cfg = WindowConfig(test_recording="rec-b")
    windows, positions = build_windows(toy_traj(), cfg)
    hist, fut = window_arrays(windows.iloc[:1], positions, cfg)
    assert np.isclose(fut[0, 0, 0] - hist[0, -1, 0], 1.0)  # 10 m/s for 0.1 s


def test_constant_velocity_is_exact_on_straight_line():
    track = straight_track(1, "r", 71)[["cx_m", "cy_m"]].to_numpy()
    hist, fut = track[None, :21], track[None, 21:]
    assert np.allclose(constant_velocity(hist, 50), fut)
    assert np.isclose(speed(hist), 10.0)


def test_constant_acceleration_is_exact_on_accelerating_line():
    track = straight_track(1, "r", 71, v=(5.0, 0.0), a=(2.0, 0.0))[["cx_m", "cy_m"]].to_numpy()
    hist, fut = track[None, :21], track[None, 21:]
    # velocity from the last step lags by half a step (0.05 s), so CA is off by a * 0.05 * t (0.5 m at 5 s)
    assert np.allclose(constant_acceleration(hist, 50, velocity_lag=1, acceleration_lag=10), fut, atol=0.55)
    assert not np.allclose(constant_velocity(hist, 50), fut, atol=0.55)  # CV misses the acceleration: 25 m at 5 s


def test_metrics_on_known_errors():
    errors = np.tile(np.arange(1, 51) / 10, (4, 1))  # error grows 0.1 m per step
    m = metrics(errors)
    assert np.isclose(m["err_1s_m"], 1.0) and np.isclose(m["err_3s_m"], 3.0)
    assert np.isclose(m["ADE_3s_m"], np.arange(1, 31).mean() / 10)
    assert m["miss_1s_%"] == 0 and m["miss_3s_%"] == 100
    assert np.allclose(displacement_errors(np.zeros((1, 2, 2)), np.ones((1, 2, 2))), np.sqrt(2))
