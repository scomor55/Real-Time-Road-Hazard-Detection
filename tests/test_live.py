"""Checks of the frame-by-frame warning loop (with the committed weights of the chosen model)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.conflicts.live import STAGES, LiveWarner
from src.conflicts.model_warnings import eligible_rows, model_predictions
from src.conflicts.warnings import WarningConfig, add_history_columns
from src.data.smoothing import holt

CHECKPOINT = Path(__file__).resolve().parents[1] / "results" / "final_models" / "gru_neighbours" / "seed0.pt"
needs_weights = pytest.mark.skipif(not CHECKPOINT.exists(), reason="weights of the chosen model are not in this clone")


def scene(n_frames=60):
    """Three cars: two in opposite lanes, one parked; a fourth enters later. Positions with a little noise."""
    rng = np.random.default_rng(0)
    rows = []
    for uid, (y, vx, start) in enumerate([(0.0, 8.0, 0), (3.5, -6.0, 0), (20.0, 0.0, 0), (-3.5, 5.0, 25)], start=1):
        f = np.arange(start, n_frames)
        rows.append(pd.DataFrame({"recording": "TI/r", "track_uid": f"TI/r/{uid}", "id": uid, "type": "car", "frame": f,
                                  "cx_m": vx * f / 10 + rng.normal(0, 0.05, len(f)), "cy_m": y + rng.normal(0, 0.05, len(f)),
                                  "length": 4.5, "width": 1.8}))
    return pd.concat(rows, ignore_index=True)


@needs_weights
def test_live_predictions_equal_the_batch_predictions():
    traj = scene()
    cfg = WarningConfig()
    agents = add_history_columns(traj, cfg)
    batch = model_predictions(agents, traj, CHECKPOINT)
    idx = eligible_rows(agents)
    expected = {(u, f): batch[i] for i, u, f in zip(idx, agents.loc[idx, "track_uid"], agents.loc[idx, "frame"])}

    live = LiveWarner(CHECKPOINT, cfg)
    compared = 0
    for frame_no, det in traj.assign(x=traj["cx_m"], y=traj["cy_m"]).groupby("frame", sort=True):
        _, ms, rows, pred = live.step(frame_no, det)
        assert set(ms) == set(STAGES)
        for r, p in zip(rows, pred):
            np.testing.assert_allclose(p, expected[(det.at[r, "track_uid"], frame_no)], atol=1e-4)
            compared += 1
    assert compared == len(expected) > 0


@needs_weights
def test_road_users_take_part_only_with_two_seconds_of_history():
    traj = scene()
    live = LiveWarner(CHECKPOINT, WarningConfig())
    taking_part = {}
    for frame_no, det in traj.assign(x=traj["cx_m"], y=traj["cy_m"]).groupby("frame", sort=True):
        _, _, rows, _ = live.step(frame_no, det)
        taking_part[frame_no] = set(det.loc[rows, "id"])
    assert taking_part[19] == set() and taking_part[20] == {1, 2, 3}
    assert 4 not in taking_part[44] and 4 in taking_part[45]


@needs_weights
def test_live_smoothing_is_holt_on_each_track():
    traj = scene().assign(real=True)
    traj.loc[traj.index[5::7], "real"] = False                      # some interpolated rows are skipped
    live = LiveWarner(CHECKPOINT, WarningConfig(), smoothing={"alpha": 0.6, "beta": 0.1})
    for frame_no, det in traj.assign(x=traj["cx_m"], y=traj["cy_m"]).groupby("frame", sort=True):
        live.step(frame_no, det)
    for uid, g in traj.groupby("track_uid"):
        g = g.sort_values("frame")
        expected = holt(g[["cx_m", "cy_m"]].to_numpy()[None], g["real"].to_numpy()[None], alpha=0.6, beta=0.1)[0]
        np.testing.assert_allclose(np.array(live.tracks[uid]["pos"]), expected[-len(live.tracks[uid]["pos"]):])
