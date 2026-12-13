"""Signal-state features for every window, saved next to the windows.

Usage (from the repository root, after ``python -m scripts.make_windows``):
    python -m scripts.make_signal_features

Writes ``data/processed/signal_features.npz``: window_id, features, names, and
``suspicious`` (windows in periods where the signal record is probably shifted;
found with the route file, so for evaluation only, never an input). Prints those
periods and how many approaches were set to "Unknown" by the start-position check.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.fluid import find_files, intersection_of, load_routes, load_signals, recording_name
from src.data.signals import (FEATURE_NAMES, checked_entry_directions, in_periods, signal_features, state_runs,
                              suspicious_signal_periods)

ROOT = Path(__file__).resolve().parents[1]


def entry_directions(data_dir: Path) -> pd.Series:
    """entry_direction per track_uid, checked against where the track starts (see checked_entry_directions)."""
    parts = []
    for p in find_files(data_dir, "*_Traj.csv"):
        if not re.match(r"^\d{8}_", p.name):
            continue
        d = (pd.read_csv(p, usecols=["id", "frame", "cx_m", "cy_m", "entry_direction"])
               .sort_values("frame").drop_duplicates("id"))       # first row of every track
        d["track_uid"] = recording_name(p) + "/" + d["id"].astype(str)
        d["intersection"] = intersection_of(p)
        parts.append(d)
    t = pd.concat(parts, ignore_index=True)
    checked = checked_entry_directions(t[["cx_m", "cy_m"]].to_numpy(float), t["entry_direction"].to_numpy(),
                                       t["intersection"].to_numpy())
    changed = checked != t["entry_direction"].to_numpy()
    print("approach set to Unknown (does not match the start position):")
    print(pd.Series(changed).groupby(t["intersection"]).agg(["sum", "mean"]).round(4).to_string())
    return pd.Series(checked, index=t["track_uid"].to_numpy())


def main() -> None:
    data_dir = Path(os.environ.get("FLUID_DIR", ROOT / "data" / "FLUID"))
    meta = pd.read_csv(ROOT / "data" / "processed" / "windows_meta.csv")
    windows = meta.assign(entry_direction=meta["track_uid"].map(entry_directions(data_dir)))
    runs = state_runs(load_signals(find_files(data_dir, "*_signal.csv")))
    suspicious = suspicious_signal_periods(load_routes(find_files(data_dir, "*_Route.csv")))
    print("Signal record probably shifted (s; evaluation filter only):")
    print(suspicious.round(0).to_string(index=False))
    features = signal_features(windows, runs)
    flagged = in_periods(windows, suspicious)
    out = ROOT / "data" / "processed" / "signal_features.npz"
    np.savez_compressed(out, window_id=meta["window_id"].to_numpy(), features=features, names=np.array(FEATURE_NAMES),
                        suspicious=flagged)
    known = features[:, 0].astype(bool)
    print(pd.crosstab(meta["intersection"], known, normalize="index").round(3).rename(columns={True: "known", False: "unknown"}))
    print("windows in suspicious periods:", pd.Series(flagged).groupby(meta["intersection"]).mean().round(3).to_dict())
    print("->", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
