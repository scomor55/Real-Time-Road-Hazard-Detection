"""Signal-state features for every window, using only what is known at the moment "now".

For the approach a road user comes from (``entry_direction``, where its track
starts) and for each signalised vehicle movement of that approach (straight,
left; right turns have no signal in FLUID):

* whether the movement has a signal at this intersection,
* its state now (green / yellow / red, one-hot),
* how long the state has lasted until now, in minutes (capped at 2).

Not used: the time left until the next change (it would need the future part
of the signal record) and anything from the route file (computed from the whole
track). Pedestrians get no signal features. Periods in which the signal record
is shifted against the video (bursts of "red-light entries", see
``data/README.md``) are marked unknown instead of giving a wrong state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.fluid import check_model_inputs

MOVEMENTS = ("s", "l")          # signalised vehicle movements of an approach
STATES = ("G", "y", "r")
FEATURE_NAMES = ["signal_known"] + [f"{m}_{f}" for m in MOVEMENTS
                                    for f in ("exists", "green", "yellow", "red", "elapsed_min")]
# columns the features are computed from: the track's entry_direction and the signal schedule
# (the signal file's "turn" is renamed to "movement": it names the signal, not where the track goes)
SOURCE_COLUMNS = ("entry_direction", "direction", "movement", "begin_time", "end_time", "state")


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


def signal_features(windows: pd.DataFrame, runs: pd.DataFrame, suspicious: pd.DataFrame | None = None,
                    max_elapsed_min: float = 2.0) -> np.ndarray:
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
    if suspicious is not None:
        for _, p in suspicious.iterrows():
            known &= ~((rec == p["recording"]) & (t >= p["start"]) & (t <= p["end"]))
    out[:, 0] = known
    for m_i, m in enumerate(MOVEMENTS):
        col = 1 + 5 * m_i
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
    return out
