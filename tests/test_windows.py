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


def test_constant_acceleration_with_stop_never_reverses():
    # 12 m/s and braking at 3 m/s^2: now (t = 2 s) the speed is 6 m/s, so the car stops 6 m further
    hist = straight_track(1, "r", 21, v=(12.0, 0.0), a=(-3.0, 0.0))[["cx_m", "cy_m"]].to_numpy()[None]
    stop_x = hist[0, -1, 0] + 6.0
    pred = constant_acceleration(hist, 50, velocity_lag=1, acceleration_lag=10, stop=True)
    assert np.all(np.diff(pred[0, :, 0]) >= 0)  # never moves backwards
    # velocity from the last step lags by half a step (0.05 s), so the stop is 0.3 m further
    assert np.isclose(pred[0, -1, 0], stop_x, atol=0.35)
    plain = constant_acceleration(hist, 50, velocity_lag=1, acceleration_lag=10)
    assert plain[0, -1, 0] < stop_x - 10  # without the stop it reverses: 11.25 m instead of 24 m


def test_stop_does_not_change_accelerating_or_turning_road_users():
    speeding_up = straight_track(1, "r", 21, v=(5.0, 0.0), a=(2.0, 0.0))[["cx_m", "cy_m"]].to_numpy()[None]
    # turning at constant speed: the acceleration points sideways, the speed does not drop
    ang = np.arange(21) / 10 * 0.3
    turning = np.stack([20 * np.sin(ang), 20 * (1 - np.cos(ang))], axis=1)[None]
    for hist in (speeding_up, turning):
        assert np.allclose(constant_acceleration(hist, 50, stop=True), constant_acceleration(hist, 50))

def test_metrics_on_known_errors():
    errors = np.tile(np.arange(1, 51) / 10, (4, 1))  # error grows 0.1 m per step
    m = metrics(errors)
    assert np.isclose(m["err_1s_m"], 1.0) and np.isclose(m["err_3s_m"], 3.0)
    assert np.isclose(m["ADE_3s_m"], np.arange(1, 31).mean() / 10)
    assert m["miss_1s_%"] == 0 and m["miss_3s_%"] == 100
    assert np.allclose(displacement_errors(np.zeros((1, 2, 2)), np.ones((1, 2, 2))), np.sqrt(2))


def test_validation_half_alternates_blocks():
    from src.data.windows import validation_half
    meta = pd.DataFrame({"t": [10.0, 59.9, 60.0, 130.0, 5.0], "split": ["val", "val", "val", "val", "train"]})
    assert validation_half(meta, 60.0).tolist() == ["stop", "stop", "report", "stop", ""]
