"""Table of all experiments (results/experiments/*.json) next to the physics baselines, on the same windows.

Usage (from the repository root):
    python -m scripts.summarize_experiments            # prints a markdown table, writes summary.csv

Main numbers: ADE up to 3 s on moving motor vehicles of the *report* half of
validation, mean ± standard deviation over the seeds (see scripts/train_model.py).
Experiments trained on FI only (``*_only-FI``) are reported on all TI validation
windows (``TI_full``), the intersection they have never seen.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.train_model import PROTOCOLS, VALIDATION_BLOCK_S, load_train_val
from src.baselines.physics import constant_acceleration, constant_velocity, speed
from src.data.windows import validation_half
from src.evaluation.metrics import displacement_errors, metrics, moving_motor_vehicles

ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROTOCOLS["split-val"][0]
COLUMNS = ["ADE_3s_m", "err_1s_m", "err_3s_m", "err_5s_m", "miss_3s_%"]


def physics_rows() -> list[dict]:
    """CV and CA + stop (settings chosen earlier) on the same report half and on TI validation."""
    meta, hist, fut = load_train_val(ROOT / "data" / "processed" / "windows")
    bcfg = yaml.safe_load(open(ROOT / "configs" / "baselines.yaml"))
    moving = moving_motor_vehicles(meta, speed(hist, bcfg["moving_speed_lag_steps"]), bcfg["moving_min_speed_mps"])
    report = (validation_half(meta, VALIDATION_BLOCK_S) == "report") & moving
    ti_full = (meta["split"] == "val").to_numpy() & moving & (meta["intersection"] == "TI").to_numpy()
    rows = []
    for name, pred in [("CV (velocity 0.1 s)", constant_velocity(hist, fut.shape[1], velocity_lag=1)),
                       ("CA + stop (velocity 0.5 s, acceleration 1.0 s)",
                        constant_acceleration(hist, fut.shape[1], velocity_lag=5, acceleration_lag=10, stop=True))]:
        e = displacement_errors(pred, fut)
        row = {"experiment": name, "seeds": 0, "parameters": 0}
        for col, v in metrics(e[report]).items():
            row[col] = v
        for part in ("TI", "FI"):
            row[f"ADE_3s_{part}"] = metrics(e[report & (meta["intersection"] == part).to_numpy()])["ADE_3s_m"]
        row["ADE_3s_TI_full"] = metrics(e[ti_full])["ADE_3s_m"]
        rows.append(row)
    return rows


def experiment_row(path: Path) -> dict:
    s = json.loads(path.read_text())
    unseen = path.stem.endswith("_only-FI")
    key = "TI_full" if unseen else "all"
    row = {"experiment": path.stem, "seeds": len(s["runs"]), "parameters": s["parameters"],
           "epochs": np.mean([r["epochs"] for r in s["runs"]]),
           "best_epoch": np.mean([r["best_epoch"] for r in s["runs"]]),
           "minutes": np.sum([r["minutes"] for r in s["runs"]])}
    for col in COLUMNS:
        v = np.array([r["validation"][key][col] for r in s["runs"]])
        row[col] = v.mean()
        if col == "ADE_3s_m":
            row["spread_m"] = v.std(ddof=1) if len(v) > 1 else np.nan
    for part in ("TI", "FI", "TI_full"):
        if part in s["runs"][0]["validation"]:
            row[f"ADE_3s_{part}"] = np.mean([r["validation"][part]["ADE_3s_m"] for r in s["runs"]])
    if "minADE_3s_m" in s["runs"][0]["validation"]["all"]:
        row["minADE_3s_m"] = np.mean([r["validation"]["all"]["minADE_3s_m"] for r in s["runs"]])
    return row


def main() -> None:
    rows = physics_rows() + [experiment_row(p) for p in sorted(RESULTS.glob("*.json"))]
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "summary.csv", index=False, float_format="%.4f")
    show = table.copy()
    show["ADE 3 s"] = [f"{a:.3f}" + ("" if pd.isna(s) else f" ± {s:.3f}") for a, s in zip(show["ADE_3s_m"], show.get("spread_m"))]
    cols = ["experiment", "ADE 3 s", "err_1s_m", "err_5s_m", "miss_3s_%", "ADE_3s_TI", "ADE_3s_FI", "ADE_3s_TI_full",
            "parameters", "epochs", "minutes"] + (["minADE_3s_m"] if "minADE_3s_m" in show else [])
    print(show[[c for c in cols if c in show]].to_markdown(index=False, floatfmt=".3f"))
    print("->", (RESULTS / "summary.csv").relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
