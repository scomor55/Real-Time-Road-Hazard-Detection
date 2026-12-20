"""Closed loop: simulated traffic → predictions → red-light-runner detection → signal hold.

At every frame (10 per second):

1. the signal controller and the vehicles move one step (:mod:`src.simulation.traffic`);
2. the positions of all vehicles go to the predictor, which sees only these
   positions, as a camera above the intersection would deliver them:
   the chosen model through the live loop (:class:`src.conflicts.live.LiveWarner`),
   or constant velocity as the physics baseline;
3. :func:`detect_runners` checks every vehicle before its stop line whose signal
   is yellow or red: if its predicted path crosses the stop line only *after*
   red, it is a predicted red-light runner;
4. the controller is then asked to keep every direction red
   (:meth:`SignalController.set_hold`) while a runner is predicted, and, once a
   runner has crossed its stop line, until it is past every path that crosses its
   own. The request is renewed every frame, so the hold ends as soon as no runner
   is predicted any more (for example because the vehicle brakes after all).

:func:`run` returns, frame by frame, the signal states, the vehicles, the
predictions and the decisions, and :func:`summary` the numbers of a run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.conflicts.ttc import footprint_offsets
from src.simulation.layout import Layout
from src.simulation.traffic import Pedestrian, SignalController, Vehicle

FPS = 10


@dataclass
class Decision:
    t: float
    uid: str
    movement: str
    crossing_in_s: float          # predicted time until the front crosses the stop line
    red_in_s: float               # time until its signal is red
    clear_in_s: float             # predicted time until it has left the intersection


def constant_velocity_paths(hist: np.ndarray, fut_steps: int = 50, lag: int = 5) -> np.ndarray:
    """Constant-velocity prediction (n, fut_steps, 2) from histories (n, 21, 2); velocity over the last ``lag`` steps."""
    v = (hist[:, -1] - hist[:, -1 - lag]) / lag
    return hist[:, -1, None, :] + v[:, None, :] * np.arange(1, fut_steps + 1)[None, :, None]


def detect_runners(t: float, vehicles: list, preds: dict, layout: Layout, signals: SignalController,
                   horizon_s: float = 5.0, enter_margin_m: float = 1.0) -> list:
    """Predicted red-light runners: vehicles before the stop line, with yellow or red, whose predicted path
    crosses it (by more than ``enter_margin_m``) after red and before their next green."""
    found = []
    for veh in vehicles:
        if veh.uid not in preds or isinstance(veh, Pedestrian):
            continue
        lane = layout.lanes[veh.movement]
        front = veh.s + veh.length / 2
        if front >= lane.stop_s:
            continue
        group = layout.group_of(veh.movement)
        if signals.state(group) == "G":
            continue
        red_in = signals.time_to_red(group)
        s_pred = lane.project(preds[veh.uid]) + veh.length / 2              # front of the vehicle along its lane
        steps = np.flatnonzero(s_pred >= lane.stop_s + enter_margin_m)               # really enters, not only creeps
        if len(steps) == 0:
            continue                                                         # predicted to stop
        crossing = (steps[0] + 1) / FPS
        if crossing <= red_in or crossing >= signals.time_to_green(group):
            continue                                                         # enters on yellow or on its next green: legal
        rear = s_pred - veh.length
        out = np.flatnonzero(rear >= lane.exit_s)
        clear = (out[0] + 1) / FPS if len(out) else horizon_s
        found.append(Decision(t, veh.uid, veh.movement, crossing, red_in, clear))
    return found


def detect_pedestrians(t: float, pedestrians: list, preds: dict, layout: Layout, signals: SignalController,
                       horizon_s: float = 5.0, look_s: float = 3.0) -> list:
    """Pedestrians who are, or are predicted to be, in a vehicle lane when that lane gets green.

    For every vehicle movement that crosses the pedestrian's crosswalk and is red now with green due within
    ``horizon_s``: the pedestrian is flagged if their current position, or a predicted one in the ``look_s``
    seconds after that green starts, lies on the part of the crosswalk the movement uses.
    """
    found = []
    for ped in pedestrians:
        cw = layout.lanes[ped.movement]
        if ped.uid not in preds or not 0.0 < ped.s < cw.length:
            continue
        s_pred = cw.project(preds[ped.uid])
        for mv, (a, b) in layout.crossing_ranges[ped.movement].items():
            group = layout.group_of(mv)
            if signals.state(group) == "G":
                continue
            green_in = signals.time_to_green(group)
            if green_in > horizon_s:
                continue
            k0, k1 = int(green_in * FPS), int((green_in + look_s) * FPS)
            window = np.r_[ped.s, s_pred[k0:k1]]
            if ((window >= a) & (window <= b)).any():
                leave = np.flatnonzero(s_pred > b)
                found.append(Decision(t, ped.uid, ped.movement, 0.0, green_in,
                                      (leave[0] + 1) / FPS if len(leave) else horizon_s))
                break
    return found


def _leader(veh: Vehicle, vehicles: list) -> Vehicle | None:
    ahead = [o for o in vehicles if o.movement == veh.movement and o.s > veh.s]
    return min(ahead, key=lambda o: o.s) if ahead else None


def run(layout: Layout, vehicles: list, signals: SignalController, duration_s: float, predictor: str = "model",
        warner=None, control: bool = True, noise_m: float = 0.0, seed: int = 0, arrivals=(), keep_frames: bool = True) -> dict:
    """Simulate ``duration_s`` seconds.

    ``predictor``: ``"model"`` (needs ``warner``, a :class:`~src.conflicts.live.LiveWarner`) or ``"cv"``.
    ``control``: whether detections are allowed to hold the signal (``False`` = today's fixed-time plan,
    the detections are still recorded). ``noise_m``: standard deviation of position noise of the "camera".
    ``arrivals``: (time, vehicle) pairs; a vehicle enters at the start of its lane at that time, or as soon
    as there is room. ``keep_frames=False`` keeps only the signal stages (long runs).
    """
    vehicles = list(vehicles)
    waiting = sorted(arrivals, key=lambda a: a[0])
    rng = np.random.default_rng(seed)
    frames, decisions = [], []
    history: dict = {}
    active: set = set()           # predicted runners: before the line, or over it and not yet past the crossing paths
    entries: list = []            # every vehicle crossing its stop line, with its signal state at that moment
    for k in range(int(round(duration_s * FPS))):
        t = k / FPS
        signals.step(1 / FPS)
        while waiting and waiting[0][0] <= signals.t:
            new = waiting[0][1]
            last = min((o.s for o in vehicles if o.movement == new.movement), default=np.inf)
            if last - new.s < new.length + 8.0:
                break                                                   # no room yet: enters a little later
            vehicles.append(waiting.pop(0)[1])
        vehicles = [v for v in vehicles if v.s < layout.lanes[v.movement].length - 1]
        for veh in sorted(vehicles, key=lambda o: -o.s):
            lane = layout.lanes[veh.movement]
            state = signals.state(layout.group_of(veh.movement))
            before = veh.s + veh.length / 2 < lane.stop_s
            veh.step(1 / FPS, lane, state, signals.t, _leader(veh, vehicles))
            if before and veh.s + veh.length / 2 >= lane.stop_s:
                entries.append({"t": signals.t, "uid": veh.uid, "movement": veh.movement, "state": state,
                                "flagged": veh.uid in active})
        rows = []
        for veh in vehicles:
            lane = layout.lanes[veh.movement]
            if veh.s > lane.length - 1:
                continue
            xy, heading = lane.at(veh.s)
            xy = xy + rng.normal(0, noise_m, 2) if noise_m else xy
            rows.append({"track_uid": veh.uid, "x": xy[0], "y": xy[1], "heading": float(heading), "type": veh.type,
                         "length": veh.length, "width": veh.width, "speed": veh.v, "movement": veh.movement, "s": veh.s})
            history.setdefault(veh.uid, []).append(xy)
        det = pd.DataFrame(rows, columns=["track_uid", "x", "y", "heading", "type", "length", "width", "speed",
                                          "movement", "s"])
        preds = {}
        if det.empty:
            frames.append({"t": signals.t, "phase": signals.phase, "stage": signals.stage, "runners": [],
                           **({"signals": {g: signals.state(g) for g in set(layout.groups.values())}, "vehicles": det,
                               "preds": {}} if keep_frames else {})})
            continue
        if predictor == "model":
            _, _, idx, pred = warner.step(k, det[["track_uid", "x", "y", "type", "length", "width"]])
            preds = {det.at[i, "track_uid"]: p for i, p in zip(idx, pred)}
        else:
            ready = [u for u in det["track_uid"] if len(history[u]) >= 21]
            if ready:
                hist = np.stack([np.array(history[u][-21:]) for u in ready])
                preds = dict(zip(ready, constant_velocity_paths(hist)))
        found = detect_runners(signals.t, [v for v in vehicles if v.uid in preds], preds, layout, signals)
        found += detect_pedestrians(signals.t, [v for v in vehicles if isinstance(v, Pedestrian)], preds, layout, signals)
        decisions.extend(found)
        by_uid = {v.uid: v for v in vehicles}
        now = {d.uid for d in found}
        active = now | {u for u in active                                  # runners that went over the line stay
                        if u in by_uid and not isinstance(by_uid[u], Pedestrian)
                        and by_uid[u].s + by_uid[u].length / 2 >= layout.lanes[by_uid[u].movement].stop_s
                        and by_uid[u].s - by_uid[u].length / 2 < layout.clear_s[by_uid[u].movement]}
        if control:
            signals.set_hold(signals.t + 1.0 / FPS + 1e-6 if active else None)
        frame = {"t": signals.t, "phase": signals.phase, "stage": signals.stage, "runners": sorted(active)}
        if keep_frames:
            frame.update(signals={g: signals.state(g) for g in set(layout.groups.values())}, vehicles=det, preds=preds)
        frames.append(frame)
    return {"frames": frames, "decisions": pd.DataFrame([d.__dict__ for d in decisions]), "signals": signals,
            "entries": pd.DataFrame(entries, columns=["t", "uid", "movement", "state", "flagged"])}


def footprint_gap(a: pd.Series, b: pd.Series) -> float:
    """Smallest distance (m) between the footprints (rows of circles) of two vehicles; 0 or less = contact."""
    def circles(r):
        off = footprint_offsets(r["length"], r["width"])
        c, s = np.cos(r["heading"]), np.sin(r["heading"])
        return np.c_[r["x"] + off * c, r["y"] + off * s]
    d = np.linalg.norm(circles(a)[:, None] - circles(b)[None], axis=-1).min()
    return float(d - (a["width"] + b["width"]) / 2)


def line_crossings(result: dict) -> dict:
    """Time at which every vehicle's front crossed its stop line."""
    e = result["entries"]
    return dict(zip(e["uid"], e["t"]))


def summary(result: dict, layout: Layout, runner: str | None = None, other: str | None = None) -> dict:
    """Numbers of a run: the hold, when the runner was first flagged, and how close it came to cross traffic."""
    frames, dec = result["frames"], result["decisions"]
    crossings = line_crossings(result)
    out = {"hold_s": round(sum(1 for f in frames if f["stage"] == "all-red") / FPS, 1)}
    if runner is not None:
        mine = dec[dec["uid"] == runner] if len(dec) else dec
        crossed = crossings.get(runner)
        out["runner_enters_s"] = round(crossed, 1) if crossed is not None else None
        out["flagged_before_line_s"] = (round(crossed - mine["t"].min(), 1)
                                        if crossed is not None and len(mine) else None)
        gaps = []
        for f in frames:
            v = f["vehicles"].set_index("track_uid")
            if runner not in v.index:
                continue
            me = v.loc[runner]
            others = v[v["movement"].isin(layout.conflicts[me["movement"]])]
            gaps += [footprint_gap(me, o) for _, o in others.iterrows()]
        out["closest_gap_m"] = round(min(gaps), 2) if gaps else None
    if other is not None:
        out["cross_car_enters_s"] = round(crossings[other], 1) if other in crossings else None
    return out


def pedestrian_summary(result: dict, layout: Layout, pedestrian: str, car: str) -> dict:
    """Numbers of a pedestrian scenario: when the pedestrian was first flagged, the hold, when they reached the
    far curb, the closest gap to ``car`` and when the car crossed its stop line."""
    frames, dec = result["frames"], result["decisions"]
    mine = dec[dec["uid"] == pedestrian] if len(dec) else dec
    gaps, done = [], None
    for f in frames:
        v = f["vehicles"].set_index("track_uid")
        if pedestrian in v.index and car in v.index:
            gaps.append(footprint_gap(v.loc[pedestrian], v.loc[car]))
        if pedestrian in v.index:
            done = f["t"]                                               # the last frame they are on the crossing
    crossed = line_crossings(result).get(car)
    return {"hold_s": round(sum(1 for f in frames if f["stage"] == "all-red") / FPS, 1),
            "flagged_at_s": round(float(mine["t"].min()), 1) if len(mine) else None,
            "pedestrian_across_s": round(done, 1) if done is not None else None,
            "closest_gap_m": round(min(gaps), 2) if gaps else None,
            "car_enters_s": round(crossed, 1) if crossed is not None else None}
