import numpy as np
import pandas as pd

from src.data.signals import (FEATURE_NAMES, checked_entry_directions, in_periods, signal_features, state_runs,
                              suspicious_signal_periods)
from src.evaluation.bootstrap import cluster_bootstrap, paired_difference, window_ade
from src.evaluation.subgroups import evaluation_labels, situations, subgroup_metrics


def track(speed: float, steps: int, start: float = 0.0) -> np.ndarray:
    x = start + speed * np.arange(steps) / 10
    return np.stack([x, np.zeros(steps)], axis=1)


def test_situations():
    hist = np.stack([track(5, 21), track(0, 21), track(0, 21), track(0.7, 21)])
    fut = np.stack([track(5, 50, 10.1), track(0, 50), track(1.0, 50, 0.1), track(0.7, 50, 1.5)])
    assert situations(hist, fut).tolist() == ["moving", "standing", "starting from standstill", "slow"]


def test_labels_and_subgroups():
    meta = pd.DataFrame({"group": ["motor vehicle"] * 4, "type": ["car"] * 4, "intersection": ["TI"] * 4,
                         "track_uid": ["a", "a", "b", "c"]})
    hist = np.stack([track(5, 21)] * 4)
    fut = np.stack([track(5, 50, 10.1)] * 4)
    routes = pd.DataFrame({"track_uid": ["a", "b"], "turn": ["l", "s"]})
    labels = evaluation_labels(meta, hist, fut, routes)
    assert labels["manoeuvre"].tolist() == ["left", "left", "straight", "unknown"]
    errors = np.ones((4, 50))
    table = subgroup_metrics(errors, labels, "manoeuvre", min_windows=1)
    assert set(table["manoeuvre"]) == {"left", "straight", "unknown"}
    assert np.allclose(table["ADE_3s_m"], 1.0)


def test_bootstrap_resamples_road_users():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(200), 10)                 # 200 road users, 10 windows each
    per_user = rng.normal(1.0, 0.3, 200)
    values = np.repeat(per_user, 10) + rng.normal(0, 0.01, 2000)
    ci = cluster_bootstrap(values, clusters, n_boot=500)
    naive = cluster_bootstrap(values, np.arange(2000), n_boot=500)
    assert ci["low"] < ci["mean"] < ci["high"]
    # windows of one road user are not independent: the road-user interval must be wider
    assert (ci["high"] - ci["low"]) > 2 * (naive["high"] - naive["low"])


def test_paired_difference():
    clusters = np.repeat(np.arange(100), 5)
    b = np.ones(500)
    a = b - 0.1
    d = paired_difference(a, b, clusters, n_boot=200)
    assert np.isclose(d["diff"], -0.1) and np.isclose(d["relative"], -0.1)
    assert d["share_a_not_better"] == 0
    assert np.allclose(window_ade(np.ones((2, 50))), 1)


def test_signal_features_use_only_the_present():
    signals = pd.DataFrame({
        "recording": ["R"] * 4, "direction": ["N"] * 4, "turn": ["s", "s", "s", "l"],
        "begin_time": [0, 30, 33, 0], "end_time": [30, 33, 60, 60], "state": ["G", "y", "r", "r"]})
    runs = state_runs(signals)
    windows = pd.DataFrame({"recording": ["R", "R", "R", "R"], "t": [10.0, 31.0, 45.0, 45.0],
                            "entry_direction": ["N", "N", "N", "Unknown"], "group": ["motor vehicle"] * 3 + ["motor vehicle"]})
    f = pd.DataFrame(signal_features(windows, runs), columns=FEATURE_NAMES)
    assert f["s_green"].tolist() == [1, 0, 0, 0] and f["s_yellow"].tolist() == [0, 1, 0, 0]
    assert np.allclose(f["s_elapsed_min"][:3], [10 / 60, 1 / 60, 12 / 60])   # time since the state began
    assert f["l_red"].tolist() == [1, 1, 1, 0] and f["signal_known"].tolist() == [1, 1, 1, 0]
    # the first state of the recording began before the video: its duration is only a lower bound
    assert f["s_elapsed_known"].tolist() == [0, 1, 1, 0] and f["l_elapsed_known"].tolist() == [0, 0, 0, 0]


def test_entry_direction_check_and_periods():
    rng = np.random.default_rng(0)
    xy = np.r_[rng.normal([0, 50], 2, (20, 2)), rng.normal([50, 0], 2, (20, 2)), [[0, 50]]]
    entry = np.array(["N"] * 20 + ["E"] * 20 + ["E"])        # the last track starts among the N tracks
    checked = checked_entry_directions(xy, entry, np.array(["X"] * 41), k=5)
    assert checked[-1] == "Unknown" and (checked[:40] == entry[:40]).all()
    windows = pd.DataFrame({"recording": ["R", "R", "Q"], "t": [10.0, 50.0, 50.0]})
    periods = pd.DataFrame({"recording": ["R"], "start": [40.0], "end": [60.0]})
    assert in_periods(windows, periods).tolist() == [False, True, False]


def test_suspicious_periods():
    routes = pd.DataFrame({"recording": ["R"] * 7, "id": range(7), "in_state": ["r"] * 6 + ["G"],
                           "in_time": [100, 103, 106, 109, 112, 400, 50]})
    p = suspicious_signal_periods(routes, min_vehicles=5, margin_s=60)
    assert len(p) == 1 and p.loc[0, "start"] == 40 and p.loc[0, "end"] == 172


def test_time_block_clusters_and_positional_subgroups():
    from src.evaluation.bootstrap import time_block_clusters
    from src.evaluation.subgroups import subgroup_metrics
    meta = pd.DataFrame({"recording": ["A", "A", "B"], "t": [10.0, 70.0, 10.0]}, index=[5, 6, 7])
    assert time_block_clusters(meta).tolist() == ["A#0", "A#1", "B#0"]
    labels = pd.DataFrame({"g": ["x", "y", "x"]}, index=[10, 11, 12])     # not 0..N-1
    out = subgroup_metrics(np.array([[1.0] * 50, [3.0] * 50, [1.0] * 50]), labels, "g", min_windows=1)
    assert out.set_index("g").loc["x", "ADE_3s_m"] == 1.0
