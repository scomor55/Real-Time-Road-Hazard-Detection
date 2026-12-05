"""Checks of the TTC computation on cases with a known answer."""

import numpy as np
import pandas as pd

from src.conflicts.ttc import (
    ConflictConfig, circles_ttc, drop_passing, extract_events, footprint_offsets, frame_pairs_ttc,
)


def test_head_on_circles():
    # 20 m apart, closing at 10 m/s, radii sum 2 m -> touch after (20 - 2) / 10 = 1.8 s
    ttc = circles_ttc(np.array([20.0, 0.0]), np.array([-10.0, 0.0]), np.array(2.0))
    assert np.isclose(ttc, 1.8)


def test_moving_apart_is_infinite():
    assert np.isinf(circles_ttc(np.array([20.0, 0.0]), np.array([10.0, 0.0]), np.array(2.0)))


def test_passing_beside_is_infinite():
    # lateral offset 3 m, radii sum 2 m: they pass without touching
    assert np.isinf(circles_ttc(np.array([20.0, 3.0]), np.array([-10.0, 0.0]), np.array(2.0)))


def test_overlap_is_zero():
    assert circles_ttc(np.array([1.0, 0.0]), np.array([-1.0, 0.0]), np.array(2.0)) == 0.0


def test_footprint_covers_length():
    off = footprint_offsets(length=5.0, width=2.0)
    # circles of radius 1 m: front of the first and back of the last reach +-2.5 m
    assert np.isclose(off.min() - 1.0, -2.5) and np.isclose(off.max() + 1.0, 2.5)
    assert np.all(np.diff(off) <= 1.0 + 1e-9)


def test_rear_end_between_cars():
    # car B 15 m ahead of car A (centre to centre), both 5 m x 2 m, A faster by 5 m/s
    # bumper gap 15 - 5 = 10 m -> TTC 2 s
    frame = pd.DataFrame({
        "id": [1, 2], "type": ["car", "car"], "cx_m": [0.0, 15.0], "cy_m": [0.0, 0.0],
        "vx": [15.0, 10.0], "vy": [0.0, 0.0], "heading": [0.0, 0.0],
        "length": [5.0, 5.0], "width": [2.0, 2.0],
    })
    pairs = frame_pairs_ttc(frame, ConflictConfig())
    assert len(pairs) == 1 and np.isclose(pairs["ttc"].iloc[0], 2.0)


def test_events_merge_close_frames_and_skip_overlap():
    cfg = ConflictConfig()
    pairs = pd.DataFrame({
        "frame": [10, 11, 12, 30, 31, 50],
        "id_1": 1, "id_2": 2,
        "ttc": [1.2, 0.9, 1.1, 1.4, 1.3, 0.0],
        "overlap": [False] * 5 + [True],
        "rel_speed": 5.0, "heading_diff_deg": 0.0, "speed_1": 10.0, "speed_2": 5.0, "x": 0.0, "y": 0.0,
        "lateral_offset": 0.2, "corridor": 2.0,
    })
    events = extract_events(pairs, threshold_s=1.5, cfg=cfg)
    # frames 10-12 and 30-31 are more than 1 s apart -> two events; the overlap frame is ignored
    assert len(events) == 2
    assert np.isclose(events["min_ttc"].min(), 0.9)


def test_passing_in_neighbouring_lane_is_removed():
    cfg = ConflictConfig()
    # two cars driving towards each other in opposite lanes 3.5 m apart (side by side at frame 10)
    frames = np.arange(0, 21)
    car_a = pd.DataFrame({"frame": frames, "id": 1, "cx_m": -15 + 1.5 * frames, "cy_m": 0.0, "heading": 0.0})
    car_b = pd.DataFrame({"frame": frames, "id": 2, "cx_m": 15 - 1.5 * frames, "cy_m": 3.5, "heading": np.pi})
    agents = pd.concat([car_a, car_b]).assign(length=4.6, width=1.9)
    events = pd.DataFrame({"id_1": [1], "id_2": [2], "onset_frame": [0], "conflict_type": ["opposite direction"]})
    assert drop_passing(events, agents, cfg).empty
    # same situation in one lane (head-on course) is kept
    agents.loc[agents["id"] == 2, "cy_m"] = 0.3
    assert len(drop_passing(events, agents, cfg)) == 1


def test_artifact_pairs_are_removed():
    cfg = ConflictConfig()
    pairs = pd.DataFrame({
        "frame": [1, 2], "id_1": 1, "id_2": 2, "ttc": [0.5, 0.4], "overlap": False,
        "rel_speed": 5.0, "heading_diff_deg": 0.0, "speed_1": 6.0, "speed_2": 1.0, "x": 0.0, "y": 0.0,
        "lateral_offset": 0.1, "corridor": 1.9,
    })
    artifacts = pd.DataFrame({"id_1": [1], "id_2": [2]})
    assert extract_events(pairs, 1.5, cfg, artifact_pairs=artifacts).empty
    assert len(extract_events(pairs, 1.5, cfg)) == 1
