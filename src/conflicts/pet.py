"""Conflicts judged by their outcome: post-encroachment time (PET), on actual and on predicted paths.

Two road users cross the same spot one after the other; PET is the time from
the moment the first leaves the spot to the moment the second reaches it. On
the actual trajectories this needs no prediction, unlike time-to-collision,
which assumes a constant velocity. The warning uses the same rule on the
predicted paths, so an exact prediction finds exactly the actual conflicts.

Definition and protocol: docs/warnings_outcome.md; parameters: configs/pet.yaml.
Footprints are the circles of :mod:`src.conflicts.ttc`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.conflicts.ttc import MOTOR_VEHICLES, footprint_offsets
from src.conflicts.warnings import Predictor, WarningConfig


@dataclass
class PetConfig:
    """Parameters of the PET definition (see configs/pet.yaml)."""

    pet_event_s: float = 2.0
    pet_lenient_s: float = 3.0
    crossing_min_deg: float = 30.0
    crossing_max_deg: float = 150.0
    min_speed_mps: float = 1.0
    motor_vehicle_required: bool = True
    horizons_s: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5)
    useful_lead_s: float = 1.0
    bootstrap_block_s: float = 60.0
    sensitivity_pet_event_s: tuple[float, ...] = (1.0, 1.5, 3.0)
    fixed_horizon_s: float = 3.0
    fps: int = 10

    @classmethod
    def from_dict(cls, values: dict) -> "PetConfig":
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
        return cls(**{k: v for k, v in values.items() if k in cls.__dataclass_fields__})


def _offsets(length: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Circle offsets (N, C) of every footprint, NaN-padded."""
    rows = [footprint_offsets(a, b) for a, b in zip(length, width)]
    out = np.full((len(rows), max(len(r) for r in rows)), np.nan)
    for k, r in enumerate(rows):
        out[k, : len(r)] = r
    return out


def _touch(pos_a, dir_a, off_a, r_a, pos_b, dir_b, off_b, r_b, chunk: int = 200_000) -> np.ndarray:
    """True where footprint A (K, 2 / K, C) touches footprint B, row by row."""
    out = np.zeros(len(pos_a), bool)
    for s in range(0, len(pos_a), chunk):
        e = slice(s, s + chunk)
        a = pos_a[e, None, :] + off_a[e, :, None] * dir_a[e, None, :]
        b = pos_b[e, None, :] + off_b[e, :, None] * dir_b[e, None, :]
        d2 = ((a[:, :, None, :] - b[:, None, :, :]) ** 2).sum(-1)
        out[e] = np.nanmin(d2.reshape(len(d2), -1), axis=1) <= (r_a[e] + r_b[e]) ** 2
    return out


def _crossing(dir_a: np.ndarray, dir_b: np.ndarray, cfg: PetConfig) -> np.ndarray:
    """True where two unit directions (..., 2) cross at an angle inside the configured limits."""
    cos = (dir_a * dir_b).sum(-1)
    return (cos <= np.cos(np.radians(cfg.crossing_min_deg))) & (cos >= np.cos(np.radians(cfg.crossing_max_deg)))


def actual_crossings(agents: pd.DataFrame, cfg: PetConfig, max_pet_s: float | None = None) -> pd.DataFrame:
    """Every pair of one recording that crossed the same spot within ``max_pet_s`` (default: the largest one needed).

    ``agents`` comes from :func:`src.conflicts.ttc.prepare_agents`. One row per
    pair, at its smallest PET: id_1 < id_2, first_id, onset_frame (the first road
    user leaves the spot), end_frame (the second reaches it), pet, angle_deg,
    speeds and position of the spot.
    """
    max_pet_s = max_pet_s or max(cfg.pet_lenient_s, cfg.pet_event_s, *cfg.sensitivity_pet_event_s)
    max_lag = int(round(max_pet_s * cfg.fps))
    a = agents.sort_values(["frame", "id"], kind="stable")
    speed = np.hypot(a["vx"], a["vy"]).to_numpy()
    a, speed = a[speed >= cfg.min_speed_mps], speed[speed >= cfg.min_speed_mps]
    if a.empty:
        return pd.DataFrame(columns=["id_1", "id_2", "first_id", "onset_frame", "end_frame", "pet", "angle_deg",
                                     "speed_first", "speed_second", "x", "y"])
    frame, ids = a["frame"].to_numpy(), a["id"].to_numpy()
    pos = a[["cx_m", "cy_m"]].to_numpy()
    direction = a[["vx", "vy"]].to_numpy() / speed[:, None]
    length, width = a["length"].to_numpy(), a["width"].to_numpy()
    extent = np.maximum(length, width) / 2
    motor = a["type"].isin(MOTOR_VEHICLES).to_numpy()
    off = _offsets(length, width)

    frames = np.unique(frame)
    start = np.searchsorted(frame, frames, "left")
    stop = np.searchsorted(frame, frames, "right")
    last = np.searchsorted(frame, frames + max_lag, "right")
    found = []
    for s, e, l in zip(start, stop, last):
        i, j = np.arange(s, e), np.arange(s, l)
        near = ((pos[i, None] - pos[None, j]) ** 2).sum(-1) <= (extent[i, None] + extent[None, j]) ** 2
        near &= ids[i, None] != ids[None, j]
        if cfg.motor_vehicle_required:
            near &= motor[i, None] | motor[None, j]
        ii, jj = np.nonzero(near)
        ii, jj = i[ii], j[jj]
        ok = _crossing(direction[ii], direction[jj], cfg)
        found.append(np.stack([ii[ok], jj[ok]], axis=1))
    first, second = np.concatenate(found).T
    keep = _touch(pos[first], direction[first], off[first], width[first] / 2,
                  pos[second], direction[second], off[second], width[second] / 2)
    first, second = first[keep], second[keep]
    rows = pd.DataFrame({
        "id_1": np.minimum(ids[first], ids[second]), "id_2": np.maximum(ids[first], ids[second]),
        "first_id": ids[first], "onset_frame": frame[first], "end_frame": frame[second],
        "pet": (frame[second] - frame[first]) / cfg.fps,
        "angle_deg": np.degrees(np.arccos(np.clip((direction[first] * direction[second]).sum(1), -1, 1))),
        "speed_first": speed[first], "speed_second": speed[second],
        "x": (pos[first, 0] + pos[second, 0]) / 2, "y": (pos[first, 1] + pos[second, 1]) / 2,
    })
    rows = rows.sort_values(["id_1", "id_2", "pet", "onset_frame"], kind="stable")
    return rows.drop_duplicates(["id_1", "id_2"]).sort_values("onset_frame", kind="stable").reset_index(drop=True)


def frame_predicted_pet(now: np.ndarray, pred: np.ndarray, length: np.ndarray, width: np.ndarray, motor: np.ndarray,
                        cfg: PetConfig, max_pet_s: float) -> pd.DataFrame:
    """Predicted PET for every pair of road users at one decision frame.

    ``now`` (N, 2) and ``pred`` (N, fut_steps, 2) are the current and the
    predicted positions. Directions and speeds along the path are central
    differences over two steps, as for the actual trajectories. Returns rows
    (i, j, tau, pet): ``tau`` is the time from now at which the first of the two
    leaves the common spot, at the smallest predicted PET of the pair.
    """
    empty = pd.DataFrame({"i": np.empty(0, int), "j": np.empty(0, int), "tau": np.empty(0), "pet": np.empty(0)})
    n, steps = pred.shape[:2]
    if n < 2:
        return empty
    path = np.concatenate([now[:, None], pred], axis=1)
    vel = np.empty_like(pred)
    vel[:, :-1] = (path[:, 2:] - path[:, :-2]) * cfg.fps / 2
    vel[:, -1] = (path[:, -1] - path[:, -2]) * cfg.fps
    speed = np.linalg.norm(vel, axis=-1)
    moving = speed >= cfg.min_speed_mps
    direction = vel / np.maximum(speed, 1e-9)[..., None]
    extent = np.maximum(length, width) / 2

    # pairs whose paths come near each other at all (bounding boxes), then every pair of steps
    i, j = np.triu_indices(n, k=1)
    reach = extent[i] + extent[j]
    low, high = pred.min(axis=1), pred.max(axis=1)
    ok = ((low[i] - high[j] <= reach[:, None]) & (low[j] - high[i] <= reach[:, None])).all(axis=1)
    ok &= moving.any(axis=1)[i] & moving.any(axis=1)[j]
    if cfg.motor_vehicle_required:
        ok &= motor[i] | motor[j]
    i, j, reach = i[ok], j[ok], reach[ok]
    if len(i) == 0:
        return empty
    dx = pred[i, :, None, 0] - pred[j, None, :, 0]
    dy = pred[i, :, None, 1] - pred[j, None, :, 1]
    lag = np.abs(np.arange(steps)[:, None] - np.arange(steps)[None, :])
    near = (dx * dx + dy * dy <= (reach**2)[:, None, None]) & (lag <= int(round(max_pet_s * cfg.fps)))[None]
    near &= moving[i][:, :, None] & moving[j][:, None, :]
    p, a, b = np.nonzero(near)
    ia, jb = i[p], j[p]
    cross = _crossing(direction[ia, a], direction[jb, b], cfg)
    p, a, b, ia, jb = p[cross], a[cross], b[cross], ia[cross], jb[cross]
    if len(p) == 0:
        return empty
    off = _offsets(length, width)
    hit = _touch(pred[ia, a], direction[ia, a], off[ia], width[ia] / 2,
                 pred[jb, b], direction[jb, b], off[jb], width[jb] / 2)
    if not hit.any():
        return empty
    p, a, b = p[hit], a[hit], b[hit]
    order = np.lexsort((np.minimum(a, b), np.abs(a - b), p))
    p, a, b = p[order], a[order], b[order]
    first = np.unique(p, return_index=True)[1]
    p, a, b = p[first], a[first], b[first]
    return pd.DataFrame({"i": i[p], "j": j[p], "tau": (np.minimum(a, b) + 1) / cfg.fps, "pet": np.abs(a - b) / cfg.fps})


def recording_predicted_pet(agents: pd.DataFrame, predictor: Predictor | np.ndarray, cfg: PetConfig, wcfg: WarningConfig,
                            frames: tuple[int, int] | None = None) -> pd.DataFrame:
    """Predicted PET of every pair at every frame of one recording (same road users as the TTC warnings).

    ``agents`` comes from :func:`src.conflicts.warnings.add_history_columns`;
    ``predictor`` is a function history -> future, or predictions for every row.
    ``frames`` limits the decision frames (first, last). Returns frame, id_1,
    id_2 (id_1 < id_2), tau, pet, for PET up to the largest threshold needed.
    """
    max_pet_s = max(cfg.pet_event_s, *cfg.sensitivity_pet_event_s)
    pos = agents[["cx_m", "cy_m"]].to_numpy()
    steps = np.arange(-wcfg.hist_steps, 1)
    eligible = agents[agents["has_history"] & agents["past_vx"].notna()]
    if frames is not None:
        eligible = eligible[eligible["frame"].between(*frames)]
    motor = agents["type"].isin(MOTOR_VEHICLES).to_numpy()
    length, width, ids = agents["length"].to_numpy(), agents["width"].to_numpy(), agents["id"].to_numpy()
    rows = []
    for frame_no, idx in eligible.groupby("frame", sort=True).indices.items():
        if len(idx) < 2:
            continue
        idx = eligible.index.to_numpy()[idx]
        hist = pos[idx[:, None] + steps]
        pred = predictor[idx] if isinstance(predictor, np.ndarray) else predictor(hist)
        found = frame_predicted_pet(hist[:, -1], pred, length[idx], width[idx], motor[idx], cfg, max_pet_s)
        if len(found):
            a, b = ids[idx][found["i"].to_numpy()], ids[idx][found["j"].to_numpy()]
            rows.append(pd.DataFrame({"frame": frame_no, "id_1": np.minimum(a, b), "id_2": np.maximum(a, b),
                                      "tau": found["tau"].to_numpy(), "pet": found["pet"].to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["frame", "id_1", "id_2", "tau", "pet"])


def f1_score(detected: float, events: float, true_warnings: float, warnings: float) -> float:
    """F1 of recall (conflicts warned) and precision (warnings that were not false alarms); 0 if nothing is right."""
    recall = detected / events if events else 0.0
    precision = true_warnings / warnings if warnings else 0.0
    return 2 * recall * precision / (recall + precision) if recall + precision else 0.0


def block_counts(events: pd.DataFrame, episodes: pd.DataFrame, block_frames: int, useful_lead_s: float) -> pd.DataFrame:
    """Counts per block of time (``recording``, block): what the bootstrap resamples.

    ``events`` (with detected, lead_s) and ``episodes`` (with false_alarm) come from
    :func:`src.conflicts.warnings.match_warnings`, with a ``recording`` column.
    """
    e = events.assign(block=events["onset_frame"] // block_frames, events=1, detected=events["detected"].astype(int),
                      useful=(events["lead_s"] >= useful_lead_s).astype(int))
    w = episodes.assign(block=episodes["start_frame"] // block_frames, warnings=1,
                        true_warnings=(~episodes["false_alarm"].astype(bool)).astype(int))
    key = ["recording", "block"]
    return (e.groupby(key)[["events", "detected", "useful"]].sum()
            .join(w.groupby(key)[["warnings", "true_warnings"]].sum(), how="outer").fillna(0).astype(int))


def scores(counts: pd.DataFrame | np.ndarray) -> dict:
    """Recall, precision, F1 and the share warned in time from summed counts (columns of :func:`block_counts`)."""
    events, detected, useful, warnings, true = np.asarray(counts, float).sum(axis=0)
    return {"recall": detected / events if events else np.nan, "precision": true / warnings if warnings else np.nan,
            "f1": f1_score(detected, events, true, warnings), "useful_recall": useful / events if events else np.nan}


def bootstrap_difference(model: list[pd.DataFrame], reference: pd.DataFrame, blocks: pd.MultiIndex, n_boot: int = 2000,
                         seed: int = 0, level: float = 0.95) -> pd.DataFrame:
    """Scores of the model (mean over seeds) minus the reference, with intervals from resampled blocks.

    ``model`` holds one table of :func:`block_counts` per seed. ``blocks`` lists
    every block of the recordings, also those without conflicts or warnings. The
    same blocks are drawn for both methods.
    """
    tables = [t.reindex(blocks, fill_value=0).to_numpy(float) for t in model]
    ref = reference.reindex(blocks, fill_value=0).to_numpy(float)

    def difference(pick):
        a = pd.DataFrame([scores(t[pick]) for t in tables]).mean()
        return a - pd.Series(scores(ref[pick]))

    rng = np.random.default_rng(seed)
    n = len(blocks)
    draws = pd.DataFrame([difference(rng.integers(0, n, n)) for _ in range(n_boot)])
    q = (1 - level) / 2
    return pd.DataFrame({"difference": difference(np.arange(n)), "low": draws.quantile(q), "high": draws.quantile(1 - q)})
