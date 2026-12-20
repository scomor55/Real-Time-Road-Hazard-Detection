"""Test cases of the simulator, all on the TI layout.

Each scenario starts 36 s into the main-road phase (``E-W``, ``W-E``, ``W-N``
green), so the main road turns yellow at 4 s and red at 7 s, when the side road
(``N-E``, ``N-W``) gets green. The cross traffic is a car turning left from the
north arm (``N-E``), which crosses the westbound lane (``E-W``).

* **A, red-light runner:** a car on ``E-W`` keeps 50 km/h and enters 2.5 s after red;
  the ``N-E`` car arrives at its line 0.5 s after its green, at 36 km/h.
* **B, normal braking:** the same two cars, but the westbound driver brakes for the
  yellow, as nearly everyone does. A good system does not hold the signal here.
* **C, dilemma zone:** the westbound car comes at 60 km/h; at the start of yellow it is
  too close to stop comfortably and goes on, but too far to make it before red; it
  enters 0.2 s after red.
* **E, late pedestrian** (own start, see :func:`late_pedestrian`): a pedestrian steps onto
  the 21 m crossing over the west arm with 10 s of pedestrian green left and walks at
  1.2 m/s, so they are still in the eastbound lane when the main road gets green; an
  eastbound car arrives at its line 0.5 s into its green and does not see them.
* **D, ordinary traffic:** 10 minutes of random arrivals on every lane; drivers obey
  the signal, and only those caught in the dilemma zone enter on red. Holds for
  vehicles that then stop are false alarms, so this measures the cost.
"""

from __future__ import annotations

import numpy as np

from src.simulation.layout import Layout
from src.simulation.traffic import Pedestrian, Vehicle

START_IN_PHASE_S = 36.0    # main-road green has 4 s left: yellow at t = 4 s, red at t = 7 s
RED_AT_S = 7.0


def _arriving(layout: Layout, uid: str, movement: str, speed: float, line_at_s: float, **kw) -> Vehicle:
    """A vehicle that, at constant ``speed``, would reach its stop line at time ``line_at_s``."""
    lane = layout.lanes[movement]
    veh = Vehicle(uid, movement, 0.0, speed, v0=kw.pop("v0", speed), **kw)
    veh.s = lane.stop_s - veh.length / 2 - speed * line_at_s
    return veh


def red_light_runner(layout: Layout, after_red_s: float = 2.5) -> list:
    return [_arriving(layout, "westbound", "E-W", 13.9, RED_AT_S + after_red_s, runs_red=True),
            _arriving(layout, "left_turn", "N-E", 10.0, RED_AT_S + 0.5)]


def normal_braking(layout: Layout) -> list:
    vehicles = red_light_runner(layout)
    vehicles[0].runs_red = False
    return vehicles


def dilemma_zone(layout: Layout, after_red_s: float = 0.2) -> list:
    """Westbound car at 60 km/h that decides to go at the start of yellow (stopping would need more than
    3.5 m/s² after 1 s of reaction) but is too far away to make it before red."""
    return [_arriving(layout, "westbound", "E-W", 16.7, RED_AT_S + after_red_s),
            _arriving(layout, "left_turn", "N-E", 10.0, RED_AT_S + 0.5)]


PED_START_IN_PHASE_S = 10.0   # scenario E starts in the side-road phase: pedestrians red at 15 s, main road green at 18 s
MAIN_GREEN_AT_S = 18.0


def late_pedestrian(layout: Layout, walk_mps: float = 1.2, green_left_s: float = 10.0, car_after_green_s: float = 0.5) -> list:
    """Scenario E (signals start in phase 2 at ``PED_START_IN_PHASE_S``): a pedestrian starts across ``P-W`` when
    the pedestrian green has ``green_left_s`` left; an eastbound car (``W-E``) arrives at its stop line
    ``car_after_green_s`` after its green, at 50 km/h. The driver does not react to the pedestrian (hidden or
    inattentive): only the signal can protect them."""
    ped_red_at = MAIN_GREEN_AT_S - layout.phases[1]["yellow_s"]
    walker = Pedestrian("pedestrian", "P-W", 0.0, walk_mps=walk_mps, start_t=ped_red_at - green_left_s)
    return [walker, _arriving(layout, "eastbound", "W-E", 13.9, MAIN_GREEN_AT_S + car_after_green_s)]


SCENARIOS = {
    "A": ("Red-light runner", red_light_runner, "westbound"),
    "B": ("Normal braking for yellow", normal_braking, "westbound"),
    "C": ("Dilemma zone: goes on yellow, enters just after red", dilemma_zone, "westbound"),
}


def ordinary_traffic(layout: Layout, minutes: float = 10.0, seed: int = 0, per_hour=None) -> list:
    """Random arrivals (Poisson) on every lane; every driver obeys the signal. Returns (time, vehicle) pairs."""
    per_hour = per_hour or {"E-W": 500, "W-E": 500, "W-N": 80, "N-E": 150, "N-W": 100, "E-N": 80}
    rng = np.random.default_rng(seed)
    arrivals = []
    for movement, rate in per_hour.items():
        if movement not in layout.lanes:
            continue
        t = rng.exponential(3600 / rate)
        k = 0
        while t < minutes * 60:
            main = movement in ("E-W", "W-E")
            v0 = float(np.clip(rng.normal(13.0 if main else 9.0, 1.5), 6.0, 17.0))
            veh = Vehicle(f"{movement}-{k}", movement, 0.0, v0, v0=v0, stop_decel_mps2=float(rng.uniform(3.0, 4.0)))
            arrivals.append((float(t), veh))
            t += rng.exponential(3600 / rate)
            k += 1
    return arrivals
