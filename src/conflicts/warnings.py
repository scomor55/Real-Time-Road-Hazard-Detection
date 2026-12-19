"""Early conflict warnings from predicted trajectories, and their evaluation.

At every decision frame, each road user with ``hist_steps`` frames of history
gets a predicted trajectory (any predictor with the shared interface:
history (N, hist_steps + 1, 2) -> future (N, fut_steps, 2), metres). For every
pair, the footprints are moved along the two predicted trajectories and the
*predicted conflict time* is the first future time at which they touch.
A warning is raised when that time is at most a warning horizon.

With a constant-velocity predictor this is the classic TTC from the current
state; with other predictors (constant acceleration, learned models) the
footprints follow curved or slowing trajectories.

Only the past is used at a decision frame: velocities and headings come from
the history, never from later frames. Warnings are evaluated against the
reference conflict events of :mod:`src.conflicts.ttc`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.conflicts.ttc import footprint_offsets

Predictor = Callable[[np.ndarray], np.ndarray]


@dataclass
class WarningConfig:
    """Parameters of warnings and their evaluation (see configs/warnings.yaml)."""

    fps: int = 10
    hist_steps: int = 20
    fut_steps: int = 50
    min_relative_speed_mps: float = 1.0
    speed_lag_steps: int = 5
    heading_min_speed_mps: float = 1.0
    min_warning_frames: int = 2
    merge_gap_s: float = 1.0
    max_lead_s: float = 5.0
    timely_lead_s: float = 2.0
    horizons_s: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    event_threshold_s: float = 2.0
    lenient_threshold_s: float = 3.0

    @classmethod
    def from_dict(cls, values: dict) -> "WarningConfig":
        values = dict(values)
        if "horizons_s" in values:
            values["horizons_s"] = tuple(values["horizons_s"])
        return cls(**{k: v for k, v in values.items() if k in cls.__dataclass_fields__})


def pair_key(a, b) -> tuple:
    """Order-independent key of a pair of track ids."""
    return (min(a, b), max(a, b))


def add_history_columns(agents: pd.DataFrame, cfg: WarningConfig) -> pd.DataFrame:
    """Add what a warning system knows at each frame, using only past frames.

    * ``has_history``: the previous ``hist_steps`` frames of this road user are present;
    * ``past_vx``, ``past_vy``: velocity over the last ``speed_lag_steps`` frames;
    * ``past_heading``: direction of that velocity, held while slower than
      ``heading_min_speed_mps``. A road user that has not moved yet takes the
      direction of its first movement (a detector sees the orientation of a
      standing vehicle, the trajectories do not).

    ``agents`` comes from :func:`src.conflicts.ttc.prepare_agents` (sorted by id, frame).
    """
    out = agents.sort_values(["id", "frame"]).reset_index(drop=True)
    g = out.groupby("id")
    h, lag = cfg.hist_steps, cfg.speed_lag_steps
    out["has_history"] = (out["frame"] - g["frame"].shift(h)) == h
    contiguous = (out["frame"] - g["frame"].shift(lag)) == lag
    out["past_vx"] = np.where(contiguous, (out["cx_m"] - g["cx_m"].shift(lag)) * cfg.fps / lag, np.nan)
    out["past_vy"] = np.where(contiguous, (out["cy_m"] - g["cy_m"].shift(lag)) * cfg.fps / lag, np.nan)
    moving = np.hypot(out["past_vx"], out["past_vy"]) >= cfg.heading_min_speed_mps
    out["past_heading"] = np.where(moving, np.arctan2(out["past_vy"], out["past_vx"]), np.nan)
    out["past_heading"] = out.groupby("id")["past_heading"].transform(lambda s: s.ffill().bfill()).fillna(0.0)
    return out


def path_headings(now: np.ndarray, pred: np.ndarray, heading_now: np.ndarray, min_step_m: float) -> np.ndarray:
    """Heading (N, fut_steps) along predicted trajectories.

    The heading at a step is the direction of the predicted displacement; steps
    shorter than ``min_step_m`` keep the previous heading (starting from ``heading_now``).
    """
    path = np.concatenate([now[:, None, :], pred], axis=1)
    step = np.diff(path, axis=1)
    raw = np.arctan2(step[..., 1], step[..., 0])
    moving = np.hypot(step[..., 0], step[..., 1]) >= min_step_m
    heading = np.empty(raw.shape)
    last = heading_now.astype(float).copy()
    for k in range(raw.shape[1]):
        last = np.where(moving[:, k], raw[:, k], last)
        heading[:, k] = last
    return heading


def _centres(pos: np.ndarray, heading: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Footprint circle centres (..., C, 2) for positions (..., 2), headings (...) and offsets (N, C) broadcast on the first axis."""
    direction = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
    extra = (slice(None),) + (None,) * (pos.ndim - 2) + (slice(None), None)
    return pos[..., None, :] + offsets[extra] * direction[..., None, :]


def frame_predicted_conflicts(now: np.ndarray, heading_now: np.ndarray, velocity: np.ndarray, pred: np.ndarray,
                              length: np.ndarray, width: np.ndarray, cfg: WarningConfig) -> pd.DataFrame:
    """Predicted conflict time for every pair of road users at one decision frame.

    Parameters
    ----------
    now : (N, 2) current positions; heading_now : (N,) current headings (rad);
    velocity : (N, 2) current velocities (m/s), used only for the relative-speed filter;
    pred : (N, fut_steps, 2) predicted positions; length, width : (N,) footprint size (m).

    Returns rows (i, j, tau) with indices into the inputs and ``tau`` the first
    predicted time (s) at which the footprints touch. Pairs that already
    overlap, never touch within the prediction, or move together (relative
    speed below ``min_relative_speed_mps``) are left out.
    """
    n = len(now)
    if n < 2:
        return pd.DataFrame(columns=["i", "j", "tau"])
    i, j = np.triu_indices(n, k=1)
    rel_speed = np.hypot(*(velocity[j] - velocity[i]).T)
    reach = (length[i] + length[j]) / 2
    centre_dist = np.linalg.norm(pred[j] - pred[i], axis=-1)  # (pairs, fut_steps)
    candidate = (rel_speed >= cfg.min_relative_speed_mps) & (centre_dist.min(axis=1) <= reach)
    i, j = i[candidate], j[candidate]
    if len(i) == 0:
        return pd.DataFrame(columns=["i", "j", "tau"])

    offsets = [footprint_offsets(length[k], width[k]) for k in range(n)]
    off = np.full((n, max(len(o) for o in offsets)), np.nan)
    for k, o in enumerate(offsets):
        off[k, : len(o)] = o
    radius_sum = (width[i] + width[j]) / 2

    centres_now = _centres(now, heading_now, off)  # (N, C, 2)
    gap_now = np.nanmin(np.linalg.norm(centres_now[j][:, None] - centres_now[i][:, :, None], axis=-1).reshape(len(i), -1),
                        axis=1) - radius_sum
    heading = path_headings(now, pred, heading_now, cfg.heading_min_speed_mps / cfg.fps)
    centres = _centres(pred, heading, off)  # (N, fut_steps, C, 2)
    # Footprints can only touch at steps where the centres are closer than the two half-extents together,
    # so the circle distances are computed only there (same result, far less work in busy scenes).
    extent = np.maximum(length, width) / 2
    pair, step = np.nonzero(centre_dist[candidate] <= (extent[i] + extent[j])[:, None])
    d = np.linalg.norm(centres[j[pair], step][:, None, :, :] - centres[i[pair], step][:, :, None, :], axis=-1)
    touches = np.nanmin(d.reshape(len(pair), -1), axis=1) - radius_sum[pair] <= 0
    first = np.full(len(i), pred.shape[1])
    np.minimum.at(first, pair[touches], step[touches])
    keep = (first < pred.shape[1]) & (gap_now > 0)
    return pd.DataFrame({"i": i[keep], "j": j[keep], "tau": (first[keep] + 1) / cfg.fps})

def recording_predicted_conflicts(agents: pd.DataFrame, predictor: Predictor | np.ndarray, cfg: WarningConfig) -> pd.DataFrame:
    """Run a predictor and :func:`frame_predicted_conflicts` at every frame of one recording.

    ``agents`` comes from :func:`add_history_columns`. Only road users with a full
    history take part. ``predictor`` is either a function history -> future, or
    predictions computed beforehand for every row of ``agents`` (array
    (len(agents), fut_steps, 2), as from :func:`src.conflicts.model_warnings.model_predictions`),
    for models that need more than the history (e.g. the neighbours).
    Returns columns frame, id_1, id_2 (id_1 < id_2), tau.
    """
    pos = agents[["cx_m", "cy_m"]].to_numpy()
    steps = np.arange(-cfg.hist_steps, 1)
    eligible = agents[agents["has_history"] & agents["past_vx"].notna()]
    rows = []
    for frame_no, frame in eligible.groupby("frame", sort=True):
        if len(frame) < 2:
            continue
        idx = frame.index.to_numpy()
        hist = pos[idx[:, None] + steps]
        pred = predictor[idx] if isinstance(predictor, np.ndarray) else predictor(hist)
        found = frame_predicted_conflicts(
            now=hist[:, -1], heading_now=frame["past_heading"].to_numpy(),
            velocity=frame[["past_vx", "past_vy"]].to_numpy(), pred=pred,
            length=frame["length"].to_numpy(), width=frame["width"].to_numpy(), cfg=cfg,
        )
        if len(found):
            ids = frame["id"].to_numpy()
            a, b = ids[found["i"].to_numpy()], ids[found["j"].to_numpy()]
            rows.append(pd.DataFrame({"frame": frame_no, "id_1": np.minimum(a, b), "id_2": np.maximum(a, b),
                                      "tau": found["tau"].to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["frame", "id_1", "id_2", "tau"])


def warning_episodes(predicted: pd.DataFrame, horizon_s: float, cfg: WarningConfig) -> pd.DataFrame:
    """Warnings for one horizon: frames with ``tau <= horizon_s`` grouped into episodes per pair.

    Frames of one pair closer than ``merge_gap_s`` form one episode; an episode
    needs at least ``min_warning_frames`` frames. Returns id_1, id_2, start_frame, end_frame.
    """
    on = predicted[predicted["tau"] <= horizon_s].sort_values(["id_1", "id_2", "frame"])
    if on.empty:
        return pd.DataFrame(columns=["id_1", "id_2", "start_frame", "end_frame"])
    step = on.groupby(["id_1", "id_2"])["frame"].diff()
    on = on.assign(episode=(step.isna() | (step > cfg.merge_gap_s * cfg.fps)).cumsum())
    episodes = on.groupby("episode").agg(id_1=("id_1", "first"), id_2=("id_2", "first"),
                                         start_frame=("frame", "min"), end_frame=("frame", "max"),
                                         frames=("frame", "size"))
    episodes = episodes[episodes["frames"] >= cfg.min_warning_frames]
    return episodes.drop(columns="frames").reset_index(drop=True)


def match_warnings(episodes: pd.DataFrame, events: pd.DataFrame, lenient_events: pd.DataFrame,
                   artifact_pairs: set, cfg: WarningConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match warning episodes of one recording to reference events.

    * An event is **detected** when an episode of the same pair starts before
      its onset and is still on, or ended less than ``merge_gap_s`` before the
      onset. Lead time = onset minus the episode start (capped at ``max_lead_s``).
    * An episode is a **false alarm** when it belongs to no event of
      ``lenient_events`` (a looser threshold, so that a warning before a near
      conflict is not punished): it does not overlap any such event of the same
      pair, widened by ``max_lead_s`` before the onset and ``merge_gap_s`` after the end.
    * Pairs in ``artifact_pairs`` (tracking errors) are left out of both.

    Returns the events with ``detected`` and ``lead_s``, and the episodes with ``false_alarm``.
    """
    fps = cfg.fps
    keep = np.array([pair_key(a, b) not in artifact_pairs for a, b in zip(episodes["id_1"], episodes["id_2"])], dtype=bool)
    episodes = episodes.loc[keep] if len(episodes) else episodes  # a boolean array, so an empty list never selects columns
    by_pair: dict[tuple, list[tuple[int, int]]] = {}
    for e in episodes.itertuples():
        by_pair.setdefault(pair_key(e.id_1, e.id_2), []).append((e.start_frame, e.end_frame))

    leads = []
    for ev in events.itertuples():
        starts = [s for s, end in by_pair.get(pair_key(ev.id_1, ev.id_2), [])
                  if s < ev.onset_frame and end >= ev.onset_frame - cfg.merge_gap_s * fps]
        leads.append(min((ev.onset_frame - min(starts)) / fps, cfg.max_lead_s) if starts else np.nan)
    events = events.assign(lead_s=leads, detected=~np.isnan(leads))

    # an episode belongs to a lenient event when it overlaps [onset - max_lead, end + merge_gap]
    lenient: dict[tuple, list[tuple[float, float]]] = {}
    for ev in lenient_events.itertuples():
        lenient.setdefault(pair_key(ev.id_1, ev.id_2), []).append(
            (ev.onset_frame - cfg.max_lead_s * fps, ev.end_frame + cfg.merge_gap_s * fps))
    false_alarm = [
        not any(start <= hi and end >= lo for lo, hi in lenient.get(pair_key(a, b), []))
        for a, b, start, end in zip(episodes["id_1"], episodes["id_2"], episodes["start_frame"], episodes["end_frame"])
    ]
    return events, episodes.assign(false_alarm=false_alarm)


def warnable(events: pd.DataFrame, agents: pd.DataFrame) -> pd.Series:
    """Events that a warning could precede at all.

    True when both road users already have a full history one frame before the
    onset. In the other events one of them entered the view less than
    ``hist_steps`` (plus the trimmed edge) before the conflict, so no method
    working on this camera could warn in time. ``agents`` comes from
    :func:`add_history_columns`.
    """
    first = agents[agents["has_history"]].groupby("id")["frame"].min()
    last_needed = events["onset_frame"] - 1
    return (events["id_1"].map(first) <= last_needed) & (events["id_2"].map(first) <= last_needed)


def operating_point(curve: pd.DataFrame) -> float:
    """Horizon used for the final numbers: the shortest one with the highest recall.

    ``curve`` has one row per horizon (columns horizon_s, recall), measured on the
    development recordings. A longer horizon would only add false alarms there.
    """
    best = curve["recall"].max()
    return float(curve.loc[curve["recall"] >= best - 1e-9, "horizon_s"].min())


def warning_metrics(events: pd.DataFrame, episodes: pd.DataFrame, hours: float, cfg: WarningConfig) -> dict:
    """Summary of matched warnings: detection, lead time and false alarms per hour."""
    n = len(events)
    detected = events["detected"].sum() if n else 0
    timely = (events["lead_s"] >= cfg.timely_lead_s).sum() if n else 0
    false_alarms = int(episodes["false_alarm"].sum()) if len(episodes) else 0
    return {
        "events": n,
        "detected": int(detected),
        "recall": detected / n if n else np.nan,
        "timely": int(timely),
        "timely_recall": timely / n if n else np.nan,
        "median_lead_s": float(events["lead_s"].median()) if detected else np.nan,
        "warnings": len(episodes),
        "false_alarms": false_alarms,
        "false_alarms_per_h": false_alarms / hours if hours else np.nan,
    }
