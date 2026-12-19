"""Checks of the side-by-side animation."""

import numpy as np
import pandas as pd

from src.viz.animation import box_corners, render_clip


def test_box_corners_turned_by_heading():
    corners = box_corners(10.0, 5.0, np.pi / 2, length=4.0, width=2.0)   # pointing along +y
    np.testing.assert_allclose(corners.mean(axis=0), [10.0, 5.0])
    np.testing.assert_allclose(np.ptp(corners, axis=0), [2.0, 4.0])


def test_clip_is_written_with_a_still(tmp_path):
    frames = np.arange(3)
    scene = pd.DataFrame({"frame": np.repeat(frames, 2), "id": np.tile([1, 2], 3), "x": [0, 10, 1, 9, 2, 8.0],
                          "y": 0.0, "heading": np.tile([0.0, np.pi], 3), "length": 4.5, "width": 1.8, "row": np.arange(6)})
    pred = np.cumsum(np.tile([[[1.0, 0.0]], [[-1.0, 0.0]]], (3, 50, 1)), axis=1) + scene[["x", "y"]].to_numpy()[:, None]
    warnings = pd.DataFrame({"frame": [1, 2], "id_1": 1, "id_2": 2, "tau": [1.0, 0.5]})
    path = render_clip(tmp_path / "clip.gif", scene, {"A": pred, "B": pred}, {"A": warnings, "B": warnings.iloc[:0]},
                       frames, focus=(1, 2), centre=(5.0, 0.0), half_size_m=10, still=2, dpi=40)
    assert path.exists() and path.stat().st_size > 0
    assert path.with_suffix(".png").exists()
