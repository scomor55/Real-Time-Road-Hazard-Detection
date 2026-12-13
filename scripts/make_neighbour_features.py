"""Nearest road users for every window, saved next to the windows.

Usage (from the repository root, after ``python -m scripts.make_windows``):
    python -m scripts.make_neighbour_features            # smoothed positions (development)
    python -m scripts.make_neighbour_features --raw      # raw positions (final check, see data/README.md)

Writes ``data/processed/neighbour_features[_raw].npz`` (window_id, features, names, k, radius_m).
"""

import argparse
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.fluid import add_raw_positions, find_files, load_trajectories
from src.data.neighbours import FEATURE_NAMES, neighbour_features

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", action="store_true", help="use raw positions instead of the smoothed ones")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["neighbours"]
    data_dir = Path(os.environ.get("FLUID_DIR", ROOT / "data" / "FLUID"))
    files = [p for p in find_files(data_dir, "*_Traj.csv") if re.match(r"^\d{8}_", p.name)]
    start = time.time()
    traj = load_trajectories(files)
    columns = ("cx_m", "cy_m")
    if args.raw:
        traj = add_raw_positions(traj)
        columns = ("raw_x_m", "raw_y_m")
    meta = pd.read_csv(ROOT / "data" / "processed" / "windows_meta.csv")
    feats = neighbour_features(meta, traj, cfg["k"], cfg["radius_m"], columns, cfg["velocity_lag_steps"])
    out = ROOT / "data" / "processed" / f"neighbour_features{'_raw' if args.raw else ''}.npz"
    np.savez_compressed(out, window_id=meta["window_id"].to_numpy(), features=feats, names=np.array(FEATURE_NAMES),
                        k=cfg["k"], radius_m=cfg["radius_m"])
    n_present = feats[..., 0].sum(1)
    print(f"{len(meta):,} windows, {time.time() - start:.0f} s")
    print("neighbours within radius per window:", pd.Series(n_present).describe().round(2).to_dict())
    print(pd.Series(n_present).groupby(meta["intersection"]).mean().round(2).rename("mean neighbours"))
    print("->", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
