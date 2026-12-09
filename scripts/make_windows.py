"""Build the windows for all recordings of all intersections and save them in the shared format.

Reads every trajectory file under FLUID_DIR (or data/FLUID): TI, FI and FIDRT,
one folder per intersection (see data/README.md). Splits: train / val (TI
recordings 1 and 3, FI), test (test A, TI recording 2), test_b (FIDRT).

Usage (from the repository root):
    python -m scripts.make_windows            # uses configs/data.yaml and FLUID_DIR or data/FLUID
    python -m scripts.make_windows --raw      # same windows, history from RAW positions (final check)

``--raw`` writes ``windows_raw.npz``: the same windows (same ids and order), but
the history comes from the raw detections (``add_raw_positions``), so it has no
smoothing look-ahead; the future (the target) stays the published smoothed one.
"""

import argparse
import os
import re
from pathlib import Path

import pandas as pd
import yaml

from src.data.fluid import add_raw_positions, find_files, load_trajectories
from src.data.windows import WindowConfig, build_windows, save_windows, track_positions, window_arrays

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", action="store_true", help="history from raw positions (windows_raw.npz)")
    args = parser.parse_args()
    cfg = WindowConfig.from_dict(yaml.safe_load(open(ROOT / "configs" / "data.yaml")))
    data_dir = Path(os.environ.get("FLUID_DIR", ROOT / "data" / "FLUID"))
    files = [p for p in find_files(data_dir, "*_Traj.csv") if re.match(r"^\d{8}_", p.name)]
    traj = load_trajectories(files)
    windows, positions = build_windows(traj, cfg)
    hist, fut = window_arrays(windows, positions, cfg)
    out = ROOT / "data" / "processed" / "windows"
    if args.raw:
        raw = track_positions(add_raw_positions(traj), windows["track_uid"].unique(), ("raw_x_m", "raw_y_m"))
        hist, _ = window_arrays(windows, raw, cfg)
        out = out.with_name("windows_raw")
    save_windows(out, windows, hist, fut)
    print(pd.crosstab(windows["intersection"], windows["split"]))
    print("->", out.with_suffix(".npz"))


if __name__ == "__main__":
    main()
