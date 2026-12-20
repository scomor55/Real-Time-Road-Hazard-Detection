"""The attention summary on a small case with a known answer."""

import numpy as np

from scripts.check_neighbours import attention_summary


def test_attention_summary_counts_ahead_lane_and_nearest():
    # columns: nobody, nearest, second; positions are (forward, left) in metres
    weights = np.array([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7], [0.1, 0.7, 0.2], [0.2, 0.1, 0.7]])
    positions = np.array([[[5, 0], [9, 0]],        # looks at nobody
                          [[3, 3], [10, 1]],       # second: straight ahead in the lane
                          [[-4, 0], [12, 0]],      # nearest: behind
                          [[2, 2], [20, 6]]], float)   # second: ahead, but in another lane
    s = attention_summary(weights, positions)
    assert s["windows"] == 4 and s["somebody_%"] == 75
    assert np.isclose(s["ahead_%_of_somebody"], 200 / 3)
    assert np.isclose(s["same_lane_ahead_%_of_somebody"], 100 / 3)
    assert np.isclose(s["nearest_%_of_somebody"], 100 / 3)
    assert np.isclose(s["median_distance_ahead_m"], (np.hypot(10, 1) + np.hypot(20, 6)) / 2)
