"""Checks of the intersection simulator on a small made-up layout (no data and no model weights needed)."""

import numpy as np
import pytest

from src.simulation.layout import Lane, Layout
from src.simulation.loop import constant_velocity_paths, run, summary
from src.simulation.traffic import SignalController, Vehicle

PHASES = [{"green": [("E", "s")], "green_s": 20.0, "yellow_s": 3.0},
          {"green": [("N", "l")], "green_s": 15.0, "yellow_s": 3.0}]


def crossing_layout() -> Layout:
    """Westbound lane along y = 0 and a southbound lane along x = 0, crossing at the origin."""
    west = Lane(np.c_[np.linspace(200, -100, 301), np.zeros(301)], stop_s=190.0, exit_s=210.0)
    south = Lane(np.c_[np.zeros(301), np.linspace(200, -100, 301)], stop_s=190.0, exit_s=210.0)
    return Layout({"E-W": west, "N-E": south}, PHASES, {"E-W": ["N-E"], "N-E": ["E-W"]},
                  {"E-W": 202.0, "N-E": 202.0})


def test_lane_position_and_projection_agree():
    lane = crossing_layout().lanes["E-W"]
    xy, heading = lane.at(np.array([10.0, 150.5]))
    np.testing.assert_allclose(xy, [[190.0, 0.0], [49.5, 0.0]])
    np.testing.assert_allclose(heading, np.pi)
    np.testing.assert_allclose(lane.project(xy), [10.0, 150.5])


def test_signal_plan_and_hold():
    sig = SignalController(PHASES, 0, 18.0, max_hold_s=4.0)
    states = []
    for _ in range(80):                                    # 8 s
        sig.set_hold(sig.t + 0.15 if 4.5 <= sig.t < 6.5 else None)   # asked from 4.5 s, red at 5 s
        sig.step(0.1)
        states.append((round(sig.t, 1), sig.state(("E", "s")), sig.state(("N", "l")), sig.stage))
    at = {t: (e, n, st) for t, e, n, st in states}
    assert at[1.0][:2] == ("G", "r") and at[3.0][:2] == ("y", "r")
    assert at[5.5] == ("r", "r", "all-red")                # held: nobody has green
    assert at[7.0][:2] == ("r", "G")                       # released once the request stops


def test_hold_is_capped():
    sig = SignalController(PHASES, 0, 19.0, max_hold_s=2.0)
    for _ in range(100):
        sig.set_hold(sig.t + 10.0)
        sig.step(0.1)
    held = [s for _, _, s in sig.log].count("all-red")
    assert held == pytest.approx(20, abs=1)


def test_driver_stops_for_red_and_goes_on_green():
    layout = crossing_layout()
    lane = layout.lanes["E-W"]
    sig = SignalController(PHASES, 1, 0.0)                 # E-W red for the first 18 s
    car = Vehicle("c", "E-W", 100.0, 12.0, v0=12.0)
    for k in range(300):
        sig.step(0.1)
        car.step(0.1, lane, sig.state(("E", "s")), sig.t, None)
        if sig.t < 17.0:
            assert car.s + car.length / 2 <= lane.stop_s + 0.05
    assert car.s > lane.stop_s + 20                        # went on after its green


def test_constant_velocity_paths():
    hist = np.c_[np.arange(21.0), np.zeros(21)][None]       # 1 m per step along x
    pred = constant_velocity_paths(hist, fut_steps=5)
    np.testing.assert_allclose(pred[0, :, 0], [21, 22, 23, 24, 25])


def scenario(runs_red: bool):
    """A westbound car reaching its line 2 s after red at 14 m/s; a southbound car arriving as its light turns green."""
    layout = crossing_layout()
    red_at = 5.0                                           # start 18 s into phase 1: yellow at 2 s, red at 5 s
    west = Vehicle("west", "E-W", 0.0, 14.0, v0=14.0, runs_red=runs_red)
    west.s = layout.lanes["E-W"].stop_s - west.length / 2 - 14.0 * (red_at + 2.0)
    south = Vehicle("south", "N-E", 0.0, 9.0, v0=9.0)
    south.s = layout.lanes["N-E"].stop_s - south.length / 2 - 9.0 * (red_at + 0.3)
    return layout, [west, south], SignalController(PHASES, 0, 18.0)


def test_hold_prevents_the_collision_with_a_runner():
    layout, vehicles, sig = scenario(runs_red=True)
    without = summary(run(layout, vehicles, sig, 14.0, "cv", control=False), layout, "west", "south")
    layout, vehicles, sig = scenario(runs_red=True)
    with_hold = summary(run(layout, vehicles, sig, 14.0, "cv", control=True), layout, "west", "south")
    assert without["closest_gap_m"] <= 0 and without["hold_s"] == 0
    assert with_hold["flagged_before_line_s"] >= 2.0
    assert with_hold["hold_s"] > 0 and with_hold["closest_gap_m"] > 3
    assert with_hold["cross_car_enters_s"] > without["cross_car_enters_s"]


def test_no_runner_no_collision_and_stop_line_respected():
    layout, vehicles, sig = scenario(runs_red=False)
    res = run(layout, vehicles, sig, 14.0, "cv", control=True)
    e = res["entries"]
    assert not ((e["uid"] == "west") & (e["state"] == "r")).any()
    assert summary(res, layout, "west", "south")["runner_enters_s"] is None


def crosswalk_layout() -> Layout:
    """Westbound lane along y = 0 (stop line at x = 10) and a crosswalk across it at x = 5, from y = 10 to y = -10."""
    phases = [{"green": [("E", "s")], "green_s": 20.0, "yellow_s": 3.0},
              {"green": [("N", "l"), ("N", "p")], "green_s": 15.0, "yellow_s": 3.0}]
    west = Lane(np.c_[np.linspace(200, -100, 301), np.zeros(301)], stop_s=190.0, exit_s=210.0)
    walk = Lane(np.c_[np.full(41, 5.0), np.linspace(10, -10, 41)], stop_s=0.0, exit_s=20.0)
    return Layout({"E-W": west, "P": walk}, phases, {"E-W": ["P"], "P": ["E-W"]}, {"E-W": 202.0, "P": 20.0},
                  groups={"E-W": ("E", "s"), "P": ("N", "p")}, crossing_ranges={"P": {"E-W": (7.8, 12.2)}})


def test_hold_protects_a_pedestrian_still_on_the_crossing():
    from src.simulation.loop import pedestrian_summary
    from src.simulation.traffic import Pedestrian

    def go(control):
        layout = crosswalk_layout()
        lane = layout.lanes["E-W"]
        car = Vehicle("car", "E-W", lane.stop_s - 2.3 - 13.9 * 8.5, 13.9, v0=13.9)   # at its line 0.5 s into its green
        walker = Pedestrian("ped", "P", 0.0, walk_mps=1.2, start_t=2.5)            # pedestrian red at 5 s, cars green at 8 s
        sig = SignalController(layout.phases, 1, 10.0)
        assert sig.state(("N", "p")) == "G"
        res = run(layout, [walker, car], sig, 16.0, "cv", control=control)
        return res, pedestrian_summary(res, layout, "ped", "car")

    res, without = go(False)
    assert without["hold_s"] == 0 and without["closest_gap_m"] <= 0
    res, with_hold = go(True)
    assert with_hold["flagged_at_s"] <= 4.0                    # before the cars' green
    assert 0 < with_hold["hold_s"] <= 5.0 and with_hold["closest_gap_m"] > 2
    assert with_hold["car_enters_s"] > without["car_enters_s"]
    assert not (res["entries"]["state"] == "r").any()           # the car waited for its green
