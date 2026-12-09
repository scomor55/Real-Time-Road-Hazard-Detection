"""Signal-state features for every window, saved next to the windows.

Usage (from the repository root, after ``python -m scripts.make_windows``):
    python -m scripts.make_signal_features

Writes ``data/processed/signal_features.npz`` (window_id, features, names) and
prints the periods in which the signal record is marked unknown.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.fluid import find_files, load_routes, load_signals, recording_name
from src.data.signals import FEATURE_NAMES, signal_features, state_runs, suspicious_signal_periods

ROOT = Path(__file__).resolve().parents[1]


def entry_directions(data_dir: Path) -> pd.Series:
    """entry_direction per track_uid (where the track starts; constant along a track)."""
    parts = []
    for p in find_files(data_dir, "*_Traj.csv"):
        if not re.match(r"^\d{8}_", p.name):
            continue
        d = pd.read_csv(p, usecols=["id", "entry_direction"]).drop_duplicates("id")
        parts.append(pd.Series(d["entry_direction"].to_numpy(), index=recording_name(p) + "/" + d["id"].astype(str)))
    return pd.concat(parts)


def main() -> None:
    data_dir = Path(os.environ.get("FLUID_DIR", ROOT / "data" / "FLUID"))
    meta = pd.read_csv(ROOT / "data" / "processed" / "windows_meta.csv")
    windows = meta.assign(entry_direction=meta["track_uid"].map(entry_directions(data_dir)))
    runs = state_runs(load_signals(find_files(data_dir, "*_signal.csv")))
    suspicious = suspicious_signal_periods(load_routes(find_files(data_dir, "*_Route.csv")))
    print("Signal record marked unknown (s):")
    print(suspicious.round(0).to_string(index=False))
    features = signal_features(windows, runs, suspicious)
    out = ROOT / "data" / "processed" / "signal_features.npz"
    np.savez_compressed(out, window_id=meta["window_id"].to_numpy(), features=features, names=np.array(FEATURE_NAMES))
    known = features[:, 0].astype(bool)
    print(pd.crosstab(meta["intersection"], known, normalize="index").round(3).rename(columns={True: "known", False: "unknown"}))
    print("->", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
