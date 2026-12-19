"""Checks of warnings from predicted trajectories on cases with a known answer."""

import numpy as np
import pytest
import pandas as pd

from src.baselines.physics import constant_velocity
from src.conflicts.warnings import (
    WarningConfig, add_history_columns, frame_predicted_conflicts, match_warnings, operating_point,
    recording_predicted_conflicts, warning_episodes,
)

CFG = WarningConfig()


def straight_history(start, velocity, steps=21, fps=10):
    """History (steps, 2) ending at ``start`` for a road user moving at constant ``velocity``."""
    t = np.arange(-(steps - 1), 1)[:, None] / fps
    return np.asarray(start) + t * np.asarray(velocity)


def predicted(starts, velocities, length=5.0, width=2.0):
    hist = np.stack([straight_history(s, v) for s, v in zip(starts, velocities)])
    pred = constant_velocity(hist, CFG.fut_steps)
    velocity = np.asarray(velocities, dtype=float)
    heading = np.arctan2(velocity[:, 1], velocity[:, 0])
    n = len(starts)
    return frame_predicted_conflicts(hist[:, -1], heading, velocity, pred,
                                     np.full(n, length), np.full(n, width), CFG)


def test_head_on_in_one_lane():
    # bumpers 40 - 5 = 35 m apart, closing at 20 m/s -> touch at 1.75 s, first predicted step 1.8 s
    found = predicted([(0, 0), (40, 0)], [(10, 0), (-10, 0)])
    assert len(found) == 1 and np.isclose(found["tau"].iloc[0], 1.8)


def test_oncoming_in_neighbouring_lane_is_not_a_conflict():
    found = predicted([(0, 0), (40, 3.5)], [(10, 0), (-10, 0)])
    assert found.empty


def test_road_users_moving_together_are_ignored():
    # 2 m behind at the same speed: footprints are close, but there is no approach
    found = predicted([(0, 0), (7, 0)], [(10, 0), (10, 0)])
    assert found.empty


def test_history_uses_only_the_past():
    frames = np.arange(60)
    track = pd.DataFrame({"id": 1, "frame": frames, "cx_m": frames * 1.0, "cy_m": 0.0})
    changed = track.copy()
    changed.loc[changed["frame"] > 30, "cy_m"] = 50.0  # the future changes completely
    a = add_history_columns(track, CFG).set_index("frame")
    b = add_history_columns(changed, CFG).set_index("frame")
    cols = ["has_history", "past_vx", "past_vy", "past_heading"]
    assert a.loc[:30, cols].equals(b.loc[:30, cols])
    assert not a.loc[19, "has_history"] and a.loc[20, "has_history"]


def test_episodes_merge_close_frames_and_drop_single_frames():
    predicted_table = pd.DataFrame({
        "frame": [10, 11, 12, 18, 40, 70, 71], "id_1": 1, "id_2": 2,
        "tau": [2.0, 1.9, 1.8, 1.7, 1.0, 4.9, 4.8],
    })
    episodes = warning_episodes(predicted_table, horizon_s=3.0, cfg=CFG)
    # 10-18 merge (gaps below 1 s); 40 alone is too short; 70-71 is above the horizon
    assert episodes[["start_frame", "end_frame"]].values.tolist() == [[10, 18]]


def test_matching_lead_time_and_false_alarms():
    events = pd.DataFrame({"id_1": [1, 3], "id_2": [2, 4], "onset_frame": [100, 300], "end_frame": [105, 305]})
    episodes = pd.DataFrame({
        "id_1": [1, 3, 5], "id_2": [2, 4, 6],
        "start_frame": [80, 302, 500], "end_frame": [101, 306, 510],
    })
    matched, warned = match_warnings(episodes, events, events, artifact_pairs=set(), cfg=CFG)
    assert matched["detected"].tolist() == [True, False]  # the second warning comes after the onset
    assert np.isclose(matched["lead_s"].iloc[0], 2.0)
    assert warned["false_alarm"].tolist() == [False, False, True]  # pair 5-6 never had a conflict
    _, warned = match_warnings(episodes, events, events, artifact_pairs={(5, 6)}, cfg=CFG)
    assert len(warned) == 2  # tracking errors are left out


def test_operating_point_is_shortest_horizon_with_best_recall():
    curve = pd.DataFrame({"horizon_s": [1.0, 2.0, 3.0, 4.0], "recall": [0.1, 0.5, 0.5, 0.4]})
    assert operating_point(curve) == 2.0


def test_matching_without_any_warning():
    events = pd.DataFrame({"id_1": [1], "id_2": [2], "onset_frame": [100], "end_frame": [105]})
    no_warnings = pd.DataFrame(columns=["id_1", "id_2", "start_frame", "end_frame"])
    matched, warned = match_warnings(no_warnings, events, events, artifact_pairs={(7, 8)}, cfg=CFG)
    assert matched["detected"].tolist() == [False] and warned.empty and "false_alarm" in warned


def test_precomputed_predictions_give_the_same_warnings_as_a_predictor():
    frames = np.arange(40)
    rows = []
    for uid, (x0, vx) in enumerate([(0.0, 10.0), (60.0, -10.0)], start=1):
        rows.append(pd.DataFrame({"id": uid, "frame": frames, "cx_m": x0 + vx * frames / 10, "cy_m": 0.0,
                                  "length": 4.5, "width": 1.8}))
    agents = add_history_columns(pd.concat(rows, ignore_index=True), CFG)
    pos = agents[["cx_m", "cy_m"]].to_numpy()
    ok = (agents["has_history"] & agents["past_vx"].notna()).to_numpy()
    pre = np.full((len(agents), CFG.fut_steps, 2), np.nan)
    idx = np.flatnonzero(ok)
    pre[idx] = constant_velocity(pos[idx[:, None] + np.arange(-CFG.hist_steps, 1)], CFG.fut_steps)
    from_function = recording_predicted_conflicts(agents, lambda h: constant_velocity(h, CFG.fut_steps), CFG)
    from_array = recording_predicted_conflicts(agents, pre, CFG)
    assert len(from_function) > 0 and from_function.equals(from_array)

def test_conflict_times_match_a_check_of_every_step():
    # Busy random scene with curved paths and mixed sizes (pedestrians wider than long too); the
    # conflict check skips steps where the footprints are too far apart to touch, so compare it with
    # circle distances at every step of every pair.
    from src.conflicts.ttc import footprint_offsets
    from src.conflicts.warnings import _centres, path_headings

    rng = np.random.default_rng(1)
    n = 40
    now = rng.uniform(0, 40, (n, 2))
    velocity = rng.normal(0, 6, (n, 2))
    turn = rng.normal(0, 0.3, n)
    t = np.arange(1, CFG.fut_steps + 1) / CFG.fps
    angle = np.arctan2(velocity[:, 1], velocity[:, 0])[:, None] + turn[:, None] * t
    speed = np.hypot(*velocity.T)[:, None]
    pred = now[:, None] + np.cumsum(np.stack([np.cos(angle), np.sin(angle)], -1) * speed[..., None] / CFG.fps, axis=1)
    length, width = rng.uniform(0.5, 6, n), rng.uniform(0.5, 2.5, n)
    heading = angle[:, 0]
    found = frame_predicted_conflicts(now, heading, velocity, pred, length, width, CFG)

    off = np.full((n, 20), np.nan)
    for k in range(n):
        o = footprint_offsets(length[k], width[k])
        off[k, : len(o)] = o
    centres = _centres(pred, path_headings(now, pred, heading, CFG.heading_min_speed_mps / CFG.fps), off)
    centres_now = _centres(now, heading, off)
    expected = {}
    for a in range(n):
        for b in range(a + 1, n):
            if np.hypot(*(velocity[b] - velocity[a])) < CFG.min_relative_speed_mps:
                continue
            if np.linalg.norm(pred[b] - pred[a], axis=-1).min() > (length[a] + length[b]) / 2:
                continue
            r = (width[a] + width[b]) / 2
            if np.nanmin(np.linalg.norm(centres_now[b][None] - centres_now[a][:, None], axis=-1)) - r <= 0:
                continue
            gap = np.nanmin(np.linalg.norm(centres[b][:, None] - centres[a][:, :, None], axis=-1).reshape(CFG.fut_steps, -1), 1) - r
            if (gap <= 0).any():
                expected[(a, b)] = (np.argmax(gap <= 0) + 1) / CFG.fps
    assert len(expected) > 5
    assert dict(zip(zip(found["i"], found["j"]), found["tau"])) == pytest.approx(expected)
