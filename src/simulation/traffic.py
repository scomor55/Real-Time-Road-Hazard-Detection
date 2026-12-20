"""Signal controller and vehicles of the intersection simulator.

* :class:`SignalController`: the fixed-time plan of TI (two phases, green and
  yellow, no all-red), plus the one thing the warning system may do: **hold all
  directions on red** before the next phase starts, for as long as it asks
  (``set_hold``, renewed every frame), up to ``max_hold_s``.
* :class:`Vehicle`: moves along a lane centre line with the Intelligent Driver
  Model (Treiber et al., 2000): it keeps its desired speed, follows the vehicle
  ahead and stops at the stop line when its signal is red. At the start of
  yellow it decides once whether to stop (if it can with a deceleration up to
  ``stop_decel_mps2``) or to go on. A ``runs_red`` vehicle ignores the signal.
  Vehicles waiting at red start ``reaction_s`` after their green.

Drivers in the simulator do not react to a red-light runner by themselves; this
is the worst case, and shows what the signal hold alone does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class SignalController:
    """Fixed-time plan with an optional all-red hold between phases."""

    def __init__(self, phases: list, start_phase: int = 0, start_in_phase_s: float = 0.0, max_hold_s: float = 5.0):
        self.phases = phases
        self.max_hold_s = max_hold_s
        self.phase = start_phase
        self.stage = "green"                 # green | yellow | all-red
        self.t_in_stage = start_in_phase_s
        self.t = 0.0
        self.hold_until = -np.inf            # requested by the warning system (absolute time), renewed every frame
        self.held_s = 0.0                    # all-red time added so far in this change
        self.log: list = []                  # (time, phase, stage)
        self._normalise()

    def _normalise(self):
        p = self.phases[self.phase]
        if self.stage == "green" and self.t_in_stage >= p["green_s"]:
            self.stage, self.t_in_stage = "yellow", self.t_in_stage - p["green_s"]
        if self.stage == "yellow" and self.t_in_stage >= p["yellow_s"]:
            self.stage, self.t_in_stage = "all-red", self.t_in_stage - p["yellow_s"]

    def state(self, group: tuple) -> str:
        """``G``, ``y`` or ``r`` for a signal group (approach, turn)."""
        if self.stage == "all-red" or group not in self.phases[self.phase]["green"]:
            return "r"
        if group[1] == "p" and self.stage != "green":          # pedestrian signals have no yellow (TI data: G and r only)
            return "r"
        return "G" if self.stage == "green" else "y"

    def time_to_red(self, group: tuple) -> float:
        """Seconds until the group turns red (0 if it is red now)."""
        if self.state(group) == "r":
            return 0.0
        p = self.phases[self.phase]
        if self.stage == "green":
            return p["green_s"] - self.t_in_stage + p["yellow_s"]
        return p["yellow_s"] - self.t_in_stage

    def time_to_green(self, group: tuple) -> float:
        """Seconds until the group turns green again at the earliest (0 if green now; holds can only make it later)."""
        if self.state(group) == "G":
            return 0.0
        p = self.phases[self.phase]
        if self.stage == "green":
            wait = p["green_s"] - self.t_in_stage + p["yellow_s"]
        elif self.stage == "yellow":
            wait = p["yellow_s"] - self.t_in_stage
        else:
            wait = 0.0
        k = (self.phase + 1) % len(self.phases)
        while group not in self.phases[k]["green"]:
            wait += self.phases[k]["green_s"] + self.phases[k]["yellow_s"]
            k = (k + 1) % len(self.phases)
            if k == self.phase and group not in self.phases[k]["green"]:
                return np.inf
        return wait

    def set_hold(self, until_t: float | None) -> None:
        """Keep all directions red until ``until_t`` (absolute time) once the current phase has ended; ``None`` = no hold.

        The warning system calls this every frame, so a hold ends as soon as no runner is predicted any more.
        """
        self.hold_until = -np.inf if until_t is None else until_t

    def step(self, dt: float) -> None:
        self.t += dt
        self.t_in_stage += dt
        p = self.phases[self.phase]
        if self.stage == "green" and self.t_in_stage >= p["green_s"] - 1e-9:
            self.stage, self.t_in_stage = "yellow", self.t_in_stage - p["green_s"]
        elif self.stage == "yellow" and self.t_in_stage >= p["yellow_s"] - 1e-9:
            self.stage, self.t_in_stage, self.held_s = "all-red", 0.0, 0.0
        elif self.stage == "all-red":
            self.held_s += dt
        if self.stage == "all-red" and not (self.t < self.hold_until - 1e-9 and self.held_s < self.max_hold_s - 1e-9):
            self.phase = (self.phase + 1) % len(self.phases)          # next phase starts
            self.stage, self.t_in_stage = "green", 0.0
        self.log.append((round(self.t, 3), self.phase, self.stage))


@dataclass
class Vehicle:
    """One vehicle on one lane, moved with the Intelligent Driver Model."""

    uid: str
    movement: str
    s: float                              # arc length on the lane (m)
    v: float                              # speed (m/s)
    v0: float = 13.9                      # desired speed (m/s), 50 km/h
    runs_red: bool = False
    a_max: float = 1.5                    # IDM acceleration (m/s²)
    b_comf: float = 2.5                   # IDM comfortable deceleration (m/s²)
    headway_s: float = 1.2
    jam_gap_m: float = 2.0
    stop_decel_mps2: float = 3.5          # at the start of yellow: stops if it can with this deceleration
    perception_s: float = 1.0             # perception-reaction time before braking for yellow
    reaction_s: float = 1.0               # start-up delay after its green
    length: float = 4.6
    width: float = 1.9
    type: str = "car"
    decision: str | None = field(default=None)    # "stop" | "go", taken at the start of yellow
    green_since: float | None = field(default=None)

    def _target_gap(self, lane, state: str, t: float) -> float:
        """Distance to the place it must stop at (stop line), or inf if it may go."""
        to_line = lane.stop_s - self.s - self.length / 2
        if self.runs_red or to_line < -0.5:
            return np.inf
        if state == "G":
            if self.green_since is None:
                self.green_since = t
            if self.v < 0.5 and t - self.green_since < self.reaction_s:
                return max(to_line, 0.01)
            return np.inf
        self.green_since = None
        if state == "y":
            if self.decision is None:                                 # braking starts after the perception-reaction time
                need = self.v ** 2 / (2 * max(to_line - self.v * self.perception_s, 0.01))
                self.decision = "stop" if need <= self.stop_decel_mps2 else "go"
            return max(to_line, 0.01) if self.decision == "stop" else np.inf
        return max(to_line, 0.01) if self.decision != "go" else np.inf

    def step(self, dt: float, lane, state: str, t: float, leader: "Vehicle | None") -> None:
        if state == "G":
            self.decision = None
        gaps = [(self._target_gap(lane, state, t), 0.0)]
        if leader is not None:
            gaps.append((leader.s - self.s - (leader.length + self.length) / 2, leader.v))
        acc = self.a_max * (1 - (self.v / self.v0) ** 4)
        for gap, v_lead in gaps:
            if np.isfinite(gap):
                gap = max(gap, 0.01)
                s_star = self.jam_gap_m + max(0.0, self.v * self.headway_s
                                              + self.v * (self.v - v_lead) / (2 * np.sqrt(self.a_max * self.b_comf)))
                acc = min(acc, self.a_max * (1 - (self.v / self.v0) ** 4 - (s_star / gap) ** 2))
        acc = max(acc, -8.0)                                          # physical limit of braking
        self.v = max(0.0, self.v + acc * dt)
        self.s += self.v * dt


@dataclass
class Pedestrian:
    """A pedestrian walking along a crosswalk at a constant speed from ``start_t`` on (standing at the curb before)."""

    uid: str
    movement: str                         # the crosswalk, e.g. "P-W"
    s: float                              # distance walked from the far curb (m)
    walk_mps: float = 1.1
    start_t: float = 0.0
    length: float = 0.6
    width: float = 0.6
    type: str = "pedestrian"
    runs_red: bool = True                 # keeps walking whatever the signal shows
    v: float = 0.0

    def step(self, dt: float, lane, state: str, t: float, leader=None) -> None:
        self.v = self.walk_mps if t >= self.start_t and self.s < lane.length else 0.0
        self.s = min(self.s + self.v * dt, lane.length)
