"""Signal-state features for every window, using only what is known at the moment "now".

For the approach a road user comes from (``entry_direction``, where its track
starts) and for each signalised vehicle movement of that approach (straight,
left; right turns have no signal in FLUID):

* whether the movement has a signal at this intersection,
* its state now (green / yellow / red, one-hot),
* how long the state has lasted until now, in minutes (capped at 2), and whether
  that is known: the first state of a recording started before the video did, so
  its duration is only a lower bound (``elapsed_known`` = 0).

Not used: the time left until the next change (it would need the future part
of the signal record) and anything from the route file (computed from the whole
track). Pedestrians and road users from an unknown approach get no signal
features.

Periods in which the signal record is probably shifted against the video
(bursts of "red-light entries", see ``data/README.md``) are found with the
route file, which describes whole tracks, so they use the future. They are
therefore NOT an input: :func:`in_periods` gives a mask for evaluation only,
applied to every method in the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.spatial import cKDTree

from src.data.fluid import check_model_inputs

MOVEMENTS = ("s", "l")          # signalised vehicle movements of an approach
STATES = ("G", "y", "r")
PER_MOVEMENT = ("exists", "green", "yellow", "red", "elapsed_min", "elapsed_known")
FEATURE_NAMES = ["signal_known"] + [f"{m}_{f}" for m in MOVEMENTS for f in PER_MOVEMENT]
# columns the features are computed from: the track's entry_direction and the signal schedule
# (the signal file's "turn" is renamed to "movement": it names the signal, not where the track goes)
SOURCE_COLUMNS = ("entry_direction", "direction", "movement", "begin_time", "end_time", "state")
# columns of the route file used to judge the signal record (evaluation filter only, never inputs)
QUALITY_COLUMNS = ("in_state", "in_time")


def state_runs(signals: pd.DataFrame) -> pd.DataFrame:
    """One row per uninterrupted state of a movement: consecutive rows with the same state are merged."""
    s = signals.rename(columns={"turn": "movement"})
    s = s.sort_values(["recording", "direction", "movement", "begin_time"]).reset_index(drop=True)
    key = ["recording", "direction", "movement"]
    new_run = (s["state"] != s.groupby(key)["state"].shift()) | (s["begin_time"] != s.groupby(key)["end_time"].shift())
    s["run"] = new_run.groupby([s[k] for k in key]).cumsum()
    return (s.groupby(key + ["run"], as_index=False)
             .agg(state=("state", "first"), start=("begin_time", "min"), end=("end_time", "max"))
             .drop(columns="run"))


def suspicious_signal_periods(routes: pd.DataFrame, gap_s: float = 15, min_vehicles: int = 5,
                              margin_s: float = 60) -> pd.DataFrame:
    """Periods where the signal record is probably shifted: at least ``min_vehicles`` "red-light entries"
    less than ``gap_s`` apart (a whole platoon "on red" means the record is off, not the drivers), plus a margin.

    Same definition as in notebooks/fluid.ipynb. The route file is used here only to judge the quality of
    the signal record, never as a model input.
    """
    red = routes[routes["in_state"] == "r"].sort_values(["recording", "in_time"])
    burst = red.groupby("recording")["in_time"].diff().gt(gap_s).groupby(red["recording"]).cumsum()
    b = red.groupby([red["recording"], burst]).agg(start=("in_time", "min"), end=("in_time", "max"),
                                                    vehicles=("id", "size")).reset_index()
    b = b[b["vehicles"] >= min_vehicles]
    return pd.DataFrame({"recording": b["recording"], "start": b["start"] - margin_s, "end": b["end"] + margin_s,
                         "vehicles": b["vehicles"]}).reset_index(drop=True)


def in_periods(windows: pd.DataFrame, periods: pd.DataFrame) -> np.ndarray:
    """Mask of windows whose moment "now" lies in one of the periods (recording, start, end)."""
    rec, t = windows["recording"].to_numpy(), windows["t"].to_numpy(float)
    mask = np.zeros(len(windows), bool)
    for _, p in periods.iterrows():
        mask |= (rec == p["recording"]) & (t >= p["start"]) & (t <= p["end"])
    return mask


def checked_entry_directions(first_xy: np.ndarray, entry: np.ndarray, intersection: np.ndarray,
                             k: int = 15) -> np.ndarray:
    """``entry`` with "Unknown" where it does not match where the track starts.

    For every track the most common approach among the ``k`` tracks that start
    nearest to it (same intersection, itself left out) is compared with its own
    label. A mismatch usually means a track that starts in the middle of the
    intersection (an id switch), whose approach FLUID may have taken from the
    whole route; such tracks get no signal features.
    """
    out = entry.astype(object).copy()
    for name in np.unique(intersection):
        idx = np.flatnonzero((intersection == name) & np.isin(entry, ["N", "E", "S", "W"]))
        if len(idx) <= k:
            continue
        _, nn = cKDTree(first_xy[idx]).query(first_xy[idx], k=k + 1)
        labels = entry[idx][nn[:, 1:]]
        for j, row in zip(idx, labels):
            values, counts = np.unique(row, return_counts=True)
            if values[counts.argmax()] != entry[j]:
                out[j] = "Unknown"
    return out


def signal_features(windows: pd.DataFrame, runs: pd.DataFrame, max_elapsed_min: float = 2.0) -> np.ndarray:
    """Features (N, len(FEATURE_NAMES)) for windows with columns recording, t (time "now", s),
    entry_direction and group."""
    check_model_inputs(SOURCE_COLUMNS)
    n = len(windows)
    out = np.zeros((n, len(FEATURE_NAMES)), np.float32)
    rec = windows["recording"].to_numpy()
    t = windows["t"].to_numpy(float)
    approach = windows["entry_direction"].to_numpy()
    known = ((windows["group"].to_numpy() != "pedestrian") & np.isin(approach, ["N", "E", "S", "W"])
             & np.isin(rec, runs["recording"].unique()))
    out[:, 0] = known
    for m_i, m in enumerate(MOVEMENTS):
        col = 1 + len(PER_MOVEMENT) * m_i
        for (r, d), run in runs[runs["movement"] == m].groupby(["recording", "direction"]):
            idx = np.flatnonzero(known & (rec == r) & (approach == d))
            if not len(idx):
                continue
            run = run.sort_values("start")
            k = np.searchsorted(run["start"].to_numpy(), t[idx], side="right") - 1
            inside = (k >= 0) & (t[idx] < run["end"].to_numpy()[np.clip(k, 0, None)])
            idx, k = idx[inside], k[inside]
            state = run["state"].to_numpy()[k]
            out[idx, col] = 1
            for s_i, s in enumerate(STATES):
                out[idx, col + 1 + s_i] = state == s
            out[idx, col + 4] = np.minimum((t[idx] - run["start"].to_numpy()[k]) / 60, max_elapsed_min)
            out[idx, col + 5] = k > 0           # the first state began before the recording: duration unknown
    return out
