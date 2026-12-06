"""Checks that model inputs cannot contain the future or FLUID's unreliable columns."""

import numpy as np
import pandas as pd
import pytest

from src.data.fluid import FORBIDDEN_INPUT_COLUMNS, add_raw_positions, check_model_inputs
from src.data.windows import WindowConfig, build_windows, window_arrays
from tests.test_windows import straight_track


def test_check_model_inputs_rejects_forbidden_columns():
    check_model_inputs(["cx_m", "cy_m", "type", "entry_direction"])
    for col in ("exit_direction", "turn", "out_state", "vx", "yaw"):
        assert col in FORBIDDEN_INPUT_COLUMNS
        with pytest.raises(ValueError):
            check_model_inputs(["cx_m", "cy_m", col])


def test_windows_do_not_depend_on_forbidden_columns():
    a = pd.concat([straight_track(1, "rec-a", 600), straight_track(2, "rec-b", 600)], ignore_index=True)
    b = a.copy()
    rng = np.random.default_rng(0)
    for col in ("exit_direction", "vx", "vy", "yaw", "course"):
        b[col] = rng.normal(size=len(b))
    cfg = WindowConfig(test_recording="rec-b")
    (wa, pa), (wb, pb) = build_windows(a, cfg), build_windows(b, cfg)
    ha, fa = window_arrays(wa, pa, cfg)
    hb, fb = window_arrays(wb, pb, cfg)
    assert wa.equals(wb) and np.array_equal(ha, hb) and np.array_equal(fa, fb)


def test_raw_positions_follow_the_raw_pixels():
    # metres are a known affine map of pixels (0.05 m per pixel); raw pixels are the smoothed ones + 10 px in x
    px = np.random.default_rng(1).uniform(0, 1000, size=(50, 2))
    traj = pd.DataFrame({"recording": "r", "smooth_cx": px[:, 0], "smooth_cy": px[:, 1], "cx": px[:, 0] + 10, "cy": px[:, 1],
                         "cx_m": 0.05 * px[:, 0] - 20, "cy_m": -0.05 * px[:, 1] + 30, "isReal": 1})
    traj.loc[0, "isReal"] = 0
    out = add_raw_positions(traj)
    assert np.allclose(out["raw_x_m"].iloc[1:], traj["cx_m"].iloc[1:] + 0.5)
    assert np.allclose(out["raw_y_m"].iloc[1:], traj["cy_m"].iloc[1:])
    assert out.loc[0, "raw_x_m"] == traj.loc[0, "cx_m"]  # interpolated row keeps the published position
