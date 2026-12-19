"""Warnings frame by frame, the way a live system would run them.

The evaluation code (:mod:`src.conflicts.warnings`, :mod:`src.conflicts.model_warnings`)
works on a whole recording at once, which is fast but says nothing about the
time a live system has per frame. :class:`LiveWarner` gets only the detections
of the current frame and keeps what it needs from earlier frames itself:

1. ``update``: (optional) causal smoothing of the raw detection (Holt, as in
   :mod:`src.data.smoothing`) and the last ``hist_steps + 1`` positions of
   every road user;
2. ``neighbours``: the ``k`` nearest road users within ``radius_m`` of every
   road user that takes part, with the same features as in training
   (:func:`src.data.neighbours.neighbour_features`);
3. ``model``: the model inputs (:func:`src.training.data.model_data`) and one
   batched forward pass for all road users that take part;
4. ``conflicts``: predicted conflict times for all pairs
   (:func:`src.conflicts.warnings.frame_predicted_conflicts`).

:meth:`LiveWarner.step` returns the predicted conflicts of the frame and the
time of each stage. With smoothing off and the same road users taking part,
the predictions are the same as those of :func:`src.conflicts.model_warnings.model_predictions`
(checked in ``tests/test_live.py``).
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from src.conflicts.warnings import WarningConfig, frame_predicted_conflicts
from src.data.fluid import CLASS_GROUPS
from src.data.neighbours import NEIGHBOUR_GROUPS
from src.models.build import build_net
from src.models.frames import from_frame
from src.training.data import model_data
from src.training.train import load_checkpoint, predict

STAGES = ("update", "neighbours", "model", "conflicts")
GROUP_INDEX = {g: i for i, g in enumerate(NEIGHBOUR_GROUPS)}


class LiveWarner:
    """Model predictions and predicted conflicts, one frame at a time.

    Parameters
    ----------
    checkpoint : weights of a model with context ``[]`` or ``["neighbours"]``.
    cfg : warning settings (history length, speed lag, filters of pairs).
    k, radius_m, neighbour_lag : neighbour features, as in training.
    smoothing : ``None`` to use the positions as given, or ``{"alpha": .., "beta": ..}``
        to smooth raw detections with Holt's filter first.
    """

    def __init__(self, checkpoint: Path, cfg: WarningConfig, k: int = 8, radius_m: float = 50.0,
                 neighbour_lag: int = 5, smoothing: dict | None = None):
        self.model, self.settings = load_checkpoint(Path(checkpoint), build_net)
        context = self.settings.get("context", [])
        if set(context) - {"neighbours"}:
            raise ValueError(f"context {context} is not supported in the warning loop")
        self.use_neighbours = "neighbours" in context
        self.cfg, self.k, self.radius_m, self.neighbour_lag = cfg, k, radius_m, neighbour_lag
        self.smoothing = smoothing
        self.memory = cfg.hist_steps + 1
        self.tracks: dict = {}      # uid -> last frames and positions, filter state, last heading

    def _update(self, frame: int, uid: np.ndarray, xy: np.ndarray, real: np.ndarray) -> np.ndarray:
        """Store the current position of every detected road user; returns the positions used."""
        out = np.empty_like(xy, dtype=float)
        a, b = (self.smoothing or {}).get("alpha"), (self.smoothing or {}).get("beta")
        for n, u in enumerate(uid):
            t = self.tracks.get(u)
            if t is None:
                t = self.tracks[u] = {"frames": deque(maxlen=self.memory), "pos": deque(maxlen=self.memory),
                                      "level": xy[n].astype(float), "trend": np.zeros(2), "heading": None}
            elif self.smoothing is not None:
                predicted = t["level"] + t["trend"]
                if real[n]:
                    level = a * xy[n] + (1 - a) * predicted
                    t["trend"] = b * (level - t["level"]) + (1 - b) * t["trend"]
                    t["level"] = level
                else:
                    t["level"] = predicted
            p = t["level"] if self.smoothing is not None else xy[n].astype(float)
            t["frames"].append(frame)
            t["pos"].append(p)
            out[n] = p
        return out

    def _velocity(self, t: dict, lag: int) -> np.ndarray:
        """Velocity from the position ``lag`` rows back (the first row of the track at its start)."""
        frames, pos = t["frames"], t["pos"]
        back = min(lag, len(frames) - 1)
        dt = (frames[-1] - frames[-1 - back]) / self.cfg.fps
        return (pos[-1] - pos[-1 - back]) / dt if dt > 0 else np.zeros(2)

    def _neighbours(self, me: np.ndarray, pos: np.ndarray, vel: np.ndarray, group: np.ndarray) -> np.ndarray:
        """Features (len(me), k, 8) of the nearest road users, as :func:`src.data.neighbours.neighbour_features`."""
        out = np.zeros((len(me), self.k, 3 + 2 + len(NEIGHBOUR_GROUPS)), np.float32)
        if len(pos) < 2:
            return out
        d = np.linalg.norm(pos[me][:, None, :] - pos[None, :, :], axis=-1)
        d[np.arange(len(me)), me] = np.inf
        d[d > self.radius_m] = np.inf
        nearest = np.argsort(d, axis=1)[:, : self.k]
        dist = np.take_along_axis(d, nearest, axis=1)
        present = np.isfinite(dist)
        sel = np.where(present, nearest, 0)
        feats = np.concatenate([present[..., None], pos[sel], vel[sel],
                                np.stack([group[sel] == i for i in range(len(NEIGHBOUR_GROUPS))], -1)], -1)
        feats[~present] = 0
        out[:, : feats.shape[1]] = feats
        return out

    def step(self, frame: int, detections: pd.DataFrame, takes_part: np.ndarray | None = None
             ) -> tuple[pd.DataFrame, dict, np.ndarray, np.ndarray]:
        """Process one frame.

        ``detections`` holds every road user seen in this frame: ``track_uid``,
        ``x``, ``y``, ``type``, ``length``, ``width`` (footprint, m) and, with
        smoothing, ``real`` (a detection, not an interpolated row). By default
        every road user with ``hist_steps`` frames of history takes part;
        ``takes_part`` (bool per detection) narrows that down.

        Returns the predicted conflicts (``i``, ``j`` into ``detections``, ``tau``),
        the time of each stage in milliseconds, the indices of the road users
        that took part and their predictions (n, fut_steps, 2).
        """
        ms = {}
        t0 = time.perf_counter()
        det = detections.sort_values("track_uid", kind="stable")   # same order of ties as the training features
        order = det.index.to_numpy()
        uid = det["track_uid"].to_numpy()
        real = det["real"].to_numpy(bool) if "real" in det else np.ones(len(det), bool)
        pos = self._update(frame, uid, det[["x", "y"]].to_numpy(float), real)
        if frame % 50 == 0:                                         # forget road users gone for a while
            self.tracks = {u: t for u, t in self.tracks.items() if frame - t["frames"][-1] <= self.memory}
        tracks = [self.tracks[u] for u in uid]
        full = np.array([len(t["frames"]) == self.memory and t["frames"][-1] - t["frames"][0] == self.cfg.hist_steps
                         for t in tracks], bool)
        if takes_part is not None:
            full &= pd.Series(np.asarray(takes_part, bool), index=detections.index).loc[order].to_numpy()
        me = np.flatnonzero(full)
        speed_v = np.array([self._velocity(tracks[n], self.cfg.speed_lag_steps) for n in me]).reshape(-1, 2)
        for n, v in zip(me, speed_v):                               # heading held while slow
            if np.hypot(*v) >= self.cfg.heading_min_speed_mps:
                tracks[n]["heading"] = float(np.arctan2(v[1], v[0]))
        ms["update"] = (time.perf_counter() - t0) * 1e3

        empty = pd.DataFrame(columns=["i", "j", "tau"])
        if len(me) == 0:
            ms.update(neighbours=0.0, model=0.0, conflicts=0.0)
            return empty, ms, order[me], np.zeros((0, self.cfg.fut_steps, 2))

        t0 = time.perf_counter()
        hist = np.stack([np.array(tracks[n]["pos"]) for n in me])
        meta = pd.DataFrame({"type": det["type"].to_numpy()[me]})
        neighbours = None
        if self.use_neighbours:
            vel = np.array([self._velocity(t, self.neighbour_lag) for t in tracks])
            group = np.array([GROUP_INDEX.get(CLASS_GROUPS.get(ty), -1) for ty in det["type"]])
            neighbours = self._neighbours(me, pos, vel, group)
        ms["neighbours"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        s = self.settings
        d = model_data(meta, hist, np.zeros((len(me), s["fut_steps"], 2)), s["frame"], s["heading_lag_steps"],
                       s["min_heading_displacement_m"], s["model"], None, neighbours)
        pred = from_frame(predict(self.model, d["x"]), d["origin"], d["angle"])
        ms["model"] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        heading = np.array([tracks[n]["heading"] if tracks[n]["heading"] is not None else 0.0 for n in me])
        found = frame_predicted_conflicts(now=hist[:, -1], heading_now=heading, velocity=speed_v, pred=pred,
                                          length=det["length"].to_numpy(float)[me], width=det["width"].to_numpy(float)[me],
                                          cfg=self.cfg)
        ms["conflicts"] = (time.perf_counter() - t0) * 1e3
        if len(found):
            found = found.assign(i=order[me][found["i"].to_numpy(int)], j=order[me][found["j"].to_numpy(int)])
        return found, ms, order[me], pred
