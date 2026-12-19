"""Checks of the outcome-based conflicts (PET) on cases with a known answer."""

import numpy as np
import pandas as pd

from src.conflicts.pet import (PetConfig, actual_crossings, block_counts, bootstrap_difference, f1_score,
                               frame_predicted_pet, recording_predicted_pet, scores)
from src.conflicts.warnings import WarningConfig, add_history_columns, match_warnings, warning_episodes

CFG = PetConfig()
WCFG = WarningConfig()


def make_agents(tracks, n=120, length=4.0, width=2.0):
    """Agents table for road users moving at constant velocity: (id, start at frame 0, velocity, type)."""
    rows = []
    for i, start, vel, kind in tracks:
        f = np.arange(n)
        pos = np.asarray(start) + f[:, None] / 10 * np.asarray(vel, float)
        rows.append(pd.DataFrame({"id": i, "frame": f, "cx_m": pos[:, 0], "cy_m": pos[:, 1], "vx": float(vel[0]),
                                  "vy": float(vel[1]), "type": kind, "length": length, "width": width}))
    return pd.concat(rows, ignore_index=True)


def crossing_pair(delay_s, kinds=("car", "car")):
    """Two road users at 10 m/s on perpendicular roads; the second reaches the crossing point ``delay_s`` later."""
    return make_agents([(1, (-50, 0), (10, 0), kinds[0]), (2, (0, -50 - 10 * delay_s), (0, 10), kinds[1])])


def test_pet_of_a_right_angle_crossing():
    # Footprints 4 x 2 m are circles of radius 1 m at -1, 0 and 1 m. The rear circle of the first (u, 0) and the front circle
    # of the second (0, -v) touch while u^2 + v^2 <= 2^2; the most time is saved at u = v, where u + v = 2 * sqrt(2) m.
    # With the two 1 m offsets that is 4.83 m at 10 m/s, so the PET is 2.0 - 0.483 = 1.52 s: 1.6 s at 10 frames per second.
    found = actual_crossings(crossing_pair(2.0), CFG)
    assert len(found) == 1
    assert np.isclose(found["pet"].iloc[0], 1.6)
    assert found["first_id"].iloc[0] == 1
    assert abs(found["angle_deg"].iloc[0] - 90) < 1e-6


def test_far_apart_in_time_is_no_crossing():
    assert actual_crossings(crossing_pair(4.5), CFG).empty


def test_following_in_one_lane_is_left_out():
    agents = make_agents([(1, (0, 0), (10, 0), "car"), (2, (-8, 0), (10, 0), "car")])
    assert actual_crossings(agents, CFG).empty


def test_a_motor_vehicle_is_required():
    assert actual_crossings(crossing_pair(1.5, ("pedestrian", "moped")), CFG).empty
    assert len(actual_crossings(crossing_pair(1.5, ("pedestrian", "car")), CFG)) == 1


def test_exact_prediction_gives_the_actual_pet():
    """The warning uses the same rule: with the true future as prediction, PET and moment agree with the actual ones."""
    agents = crossing_pair(2.0)
    actual = actual_crossings(agents, CFG).iloc[0]
    k = 25                                                 # 2.5 s: both are still before the crossing
    track = [agents[agents["id"] == i][["cx_m", "cy_m"]].to_numpy() for i in (1, 2)]
    now = np.stack([t[k] for t in track])
    pred = np.stack([t[k + 1: k + 51] for t in track])
    found = frame_predicted_pet(now, pred, np.full(2, 4.0), np.full(2, 2.0), np.array([True, True]), CFG, 3.0).iloc[0]
    assert np.isclose(found["pet"], actual["pet"])
    assert np.isclose(k + found["tau"] * 10, actual["onset_frame"])


def test_predicted_pet_matches_a_check_of_every_pair_of_steps():
    rng = np.random.default_rng(0)
    n = 20
    now = rng.uniform(-30, 30, (n, 2))
    angle, speed = rng.uniform(-np.pi, np.pi, n), rng.uniform(0.5, 12, n)
    t = np.arange(1, 51) / 10
    turn = rng.uniform(-0.2, 0.2, n)
    heading = angle[:, None] + turn[:, None] * t
    step = speed[:, None, None] * 0.1 * np.stack([np.cos(heading), np.sin(heading)], axis=-1)
    pred = now[:, None] + np.cumsum(step, axis=1)
    length, width, motor = rng.uniform(1, 8, n), rng.uniform(0.5, 2.5, n), rng.random(n) < 0.6
    found = frame_predicted_pet(now, pred, length, width, motor, CFG, 3.0)
    assert len(found) > 3

    from src.conflicts.ttc import footprint_offsets
    path = np.concatenate([now[:, None], pred], axis=1)
    vel = np.concatenate([(path[:, 2:] - path[:, :-2]) * 5, (path[:, -1:] - path[:, -2:-1]) * 10], axis=1)
    best = {}
    for i in range(n):
        for j in range(i + 1, n):
            if not (motor[i] or motor[j]):
                continue
            for a in range(50):
                for b in range(max(0, a - 30), min(50, a + 31)):
                    va, vb = vel[i, a], vel[j, b]
                    sa, sb = np.linalg.norm(va), np.linalg.norm(vb)
                    if sa < 1 or sb < 1:
                        continue
                    deg = np.degrees(np.arccos(np.clip(va @ vb / sa / sb, -1, 1)))
                    if not 30 <= deg <= 150:
                        continue
                    ca = pred[i, a] + footprint_offsets(length[i], width[i])[:, None] * va / sa
                    cb = pred[j, b] + footprint_offsets(length[j], width[j])[:, None] * vb / sb
                    if np.linalg.norm(ca[:, None] - cb[None], axis=-1).min() <= (width[i] + width[j]) / 2:
                        best[(i, j)] = min(best.get((i, j), (99, 99)), (abs(a - b), min(a, b)))
    assert {(r.i, r.j): (round(r.pet * 10), round(r.tau * 10) - 1) for r in found.itertuples()} == best


def test_warning_before_the_crossing_is_matched():
    agents = add_history_columns(crossing_pair(1.5), WCFG)
    agents["recording"] = "R"
    events = actual_crossings(agents, CFG)
    velocity = agents[["vx", "vy"]].to_numpy()
    exact = agents[["cx_m", "cy_m"]].to_numpy()[:, None] + velocity[:, None] * np.arange(1, 51)[None, :, None] / 10
    predicted = recording_predicted_pet(agents, exact, CFG, WCFG)
    episodes = warning_episodes(predicted[predicted["pet"] <= CFG.pet_event_s], 2.0, WCFG)
    matched, warned = match_warnings(episodes, events, events, set(), WCFG)
    assert matched["detected"].all() and not warned["false_alarm"].any()
    assert np.isclose(matched["lead_s"].iloc[0], 2.0)      # warned as soon as the crossing is 2 s away


def test_scores_and_bootstrap():
    assert f1_score(0, 5, 0, 0) == 0
    assert np.isclose(f1_score(5, 10, 5, 10), 0.5)
    events = pd.DataFrame({"recording": "R", "onset_frame": [10, 700, 1300], "detected": [True, False, True], "lead_s": [2.0, np.nan, 0.5]})
    episodes = pd.DataFrame({"recording": "R", "start_frame": [0, 900, 1250, 1900], "false_alarm": [False, True, False, True]})
    counts = block_counts(events, episodes, 600, 1.0)
    s = scores(counts)
    assert np.isclose(s["recall"], 2 / 3) and np.isclose(s["precision"], 0.5) and np.isclose(s["useful_recall"], 1 / 3)
    blocks = pd.MultiIndex.from_product([["R"], range(5)], names=["recording", "block"])
    same = bootstrap_difference([counts, counts], counts, blocks, n_boot=50)
    assert np.allclose(same[["difference", "low", "high"]].to_numpy(), 0)
