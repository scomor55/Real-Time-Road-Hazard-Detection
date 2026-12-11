"""Recording names with the intersection, and the held-out intersection (test B)."""

from pathlib import Path

import pandas as pd

from src.data.fluid import intersection_of, recording_name
from src.data.windows import WindowConfig, build_windows, split_overlap_s
from tests.test_windows import straight_track


def test_recording_names_include_the_intersection():
    assert recording_name(Path("data/FLUID/FI/traj/20250120_video_Traj.csv")) == "FI/20250120_video"
    assert recording_name(Path("data/FLUID/FIDRT/20250120_video_Traj.csv")) == "FIDRT/20250120_video"
    assert recording_name(Path("data/FLUID/20250529_video-2_Traj.csv")) == "TI/20250529_video-2"  # old flat layout
    assert intersection_of(Path("data/FLUID/FI_conflict.csv")) == "FI"
    assert intersection_of(Path("MPVI projekat/FI-data/FIDRT/conflict/FIDRT_conflict.csv")) == "FIDRT"


def test_test_b_intersection_is_held_out():
    traj = pd.concat([straight_track(1, "TI/a", 600), straight_track(2, "TI/b", 600),
                      straight_track(3, "FI/a", 600), straight_track(4, "FIDRT/a", 600)], ignore_index=True)
    cfg = WindowConfig(test_recording="TI/b", test_b_intersections=("FIDRT",))
    windows, _ = build_windows(traj, cfg)
    split = windows.groupby("recording")["split"].agg(set)
    assert split["TI/b"] == {"test"} and split["FIDRT/a"] == {"test_b"}
    assert split["TI/a"] == split["FI/a"] == {"train", "val", "gap"}
    assert split_overlap_s(windows, cfg) == 0.0
