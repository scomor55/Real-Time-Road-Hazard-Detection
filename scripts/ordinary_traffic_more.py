"""Ordinary traffic of notebook 15 (3 simulations of 10 minutes) with two more predictors.

Notebook 15 compares constant velocity with the first training of the chosen model. This script adds
constant acceleration with stop (the settings chosen on validation) and the model's other two trainings,
and writes ``results/simulation/ordinary_traffic_more.csv`` in the same columns. It takes about 5 minutes.

    python -m scripts.ordinary_traffic_more
"""

import json
from pathlib import Path

import pandas as pd
import torch
import yaml

import src.simulation.loop as loop
from src.baselines.physics import constant_acceleration
from src.conflicts.live import LiveWarner
from src.conflicts.warnings import WarningConfig
from src.simulation.layout import load_layout
from src.simulation.scenarios import ordinary_traffic
from src.simulation.traffic import SignalController

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def one_run(layout, seed, predictor, warner):
    res = loop.run(layout, [], SignalController(layout.phases, 0, 0.0), 600.0, predictor, warner, True,
                   arrivals=ordinary_traffic(layout, 10.0, seed), keep_frames=False)
    stages = [f["stage"] for f in res["frames"]]
    e = res["entries"]
    return {"vehicles": len(e), "entered on red": int((e["state"] == "r").sum()),
            "of them flagged": int(((e["state"] == "r") & e["flagged"]).sum()),
            "holds": sum(1 for a, b in zip(stages, stages[1:]) if a != "all-red" and b == "all-red"),
            "hold time (s)": stages.count("all-red") / 10}


def main():
    torch.set_num_threads(1)
    layout = load_layout(RESULTS / "simulation" / "ti_layout.json")
    wcfg = WarningConfig.from_dict(yaml.safe_load(open(ROOT / "configs" / "warnings.yaml")))
    ca = json.loads((RESULTS / "final" / "settings.json").read_text())["physics"]["CA + stop"]
    cv_paths = loop.constant_velocity_paths
    rows = []
    for seed in (0, 1, 2):          # constant acceleration with stop takes the place of constant velocity in the loop
        loop.constant_velocity_paths = lambda hist, fut_steps=50, lag=5: constant_acceleration(hist, fut_steps, **ca)
        try:
            rows.append({"seed": seed, "predictor": "constant acceleration with stop", **one_run(layout, seed, "cv", None)})
        finally:
            loop.constant_velocity_paths = cv_paths
    for k in (1, 2):
        warner_file = RESULTS / "final_models" / "gru_neighbours" / f"seed{k}.pt"
        for seed in (0, 1, 2):
            rows.append({"seed": seed, "predictor": f"chosen model, seed {k}",
                         **one_run(layout, seed, "model", LiveWarner(warner_file, wcfg))})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "simulation" / "ordinary_traffic_more.csv", index=False)
    print(table.groupby("predictor", sort=False)["hold time (s)"].sum().mul(2).rename("hold time per hour (s)"))


if __name__ == "__main__":
    main()
