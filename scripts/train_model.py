"""Train the MLP with every seed and report it on validation.

Only the train and validation windows are loaded; the test sets stay untouched
until the final model is chosen.

Usage (from the repository root, after ``python -m scripts.make_windows``):
    python -m scripts.train_model                   # settings from configs/models.yaml
    python -m scripts.train_model --frame global    # same model, another coordinate frame
    python -m scripts.train_model --train-on FI     # train (and stop early) on FI only; TI validation is then
                                                    # an intersection the model has never seen

Writes checkpoints to ``checkpoints/<name>/seed<k>.pt`` and a summary
(settings, learning curves, validation metrics per seed) to
``results/models/<name>.json``, where the name is ``mlp_<frame>`` (plus
``_only-<intersections>`` with ``--train-on``).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.baselines.physics import speed
from src.data.windows import load_windows
from src.evaluation.metrics import displacement_errors, metrics, moving_motor_vehicles
from src.models.mlp import MLP, n_parameters
from src.training.data import model_data
from src.training.train import Normaliser, Scaled, TrainConfig, fit, predict, save_checkpoint, set_seed

ROOT = Path(__file__).resolve().parents[1]


def load_train_val(windows_path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Train and validation windows only."""
    meta, hist, fut = load_windows(windows_path)
    keep = meta["split"].isin(["train", "val"]).to_numpy()
    return meta[keep].reset_index(drop=True), hist[keep], fut[keep]


def validation_report(meta: pd.DataFrame, pred: np.ndarray, fut: np.ndarray, moving: np.ndarray) -> dict:
    """Metrics on moving motor vehicles of validation: all of it, and per intersection."""
    errors = displacement_errors(pred, fut)
    out = {"all": metrics(errors[moving])}
    for name in sorted(meta["intersection"].unique()):
        part = moving & (meta["intersection"] == name).to_numpy()
        out[name] = metrics(errors[part])
    return {k: {m: float(v) for m, v in d.items()} for k, d in out.items()}


def build_net(settings: dict) -> MLP:
    return MLP(settings["n_inputs"], settings["fut_steps"], tuple(settings["hidden"]))


def run(frame: str | None = None, seeds=None, device: str | None = None, train_on=None, log=print) -> dict:
    """Train one model with every seed. ``train_on``: intersections for training and early stopping (default all)."""
    tcfg = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))
    mcfg, train_settings = tcfg["mlp"], tcfg["training"]
    bcfg = yaml.safe_load(open(ROOT / "configs" / "baselines.yaml"))
    frame = frame or mcfg["frame"]
    seeds = seeds if seeds is not None else train_settings["seeds"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    meta, hist, fut = load_train_val(ROOT / "data" / "processed" / "windows")
    data = model_data(meta, hist, fut, frame, mcfg["heading_lag_steps"], mcfg["min_heading_displacement_m"])
    is_train = (meta["split"] == "train").to_numpy()
    is_val = (meta["split"] == "val").to_numpy()
    moving = moving_motor_vehicles(meta, speed(hist, bcfg["moving_speed_lag_steps"]), bcfg["moving_min_speed_mps"])
    name = f"mlp_{frame}"
    if train_on:
        used = meta["intersection"].isin(train_on).to_numpy()
        is_train = is_train & used
        name += "_only-" + "-".join(train_on)
    else:
        used = np.ones(len(meta), bool)
    sel = is_val & moving & used                # windows of the selection metric (early stopping)
    log(f"frame {frame}: {is_train.sum():,} train windows, {sel.sum():,} validation windows "
        f"(moving motor vehicles), {data['x'].shape[1]} inputs, device {device}")

    norm = Normaliser.fit(data["x"][is_train], data["y"][is_train], data["n_position_columns"])
    settings = {"model": "mlp", "frame": frame, "train_on": list(train_on) if train_on else "all",
                "hidden": list(mcfg["hidden"]), "n_inputs": int(data["x"].shape[1]),
                "fut_steps": int(data["y"].shape[1]), "heading_lag_steps": mcfg["heading_lag_steps"],
                "min_heading_displacement_m": mcfg["min_heading_displacement_m"]}
    runs = []
    for seed in seeds:
        cfg = TrainConfig.from_dict({**train_settings, "seed": seed})
        set_seed(seed)
        model = Scaled(build_net(settings), norm)
        start = time.time()
        history = fit(model, data["x"][is_train], data["y"][is_train], data["x"][sel], data["y"][sel],
                      cfg, device=device, log=log)
        minutes = (time.time() - start) / 60
        model.cpu()
        save_checkpoint(ROOT / "checkpoints" / name / f"seed{seed}.pt", model, norm, settings)
        pred = predict(model, data["x"][is_val])
        report = validation_report(meta[is_val].reset_index(drop=True), pred, data["y"][is_val], moving[is_val])
        best = min(history, key=lambda r: r["val_ADE_3s_m"])
        runs.append({"seed": seed, "best_epoch": best["epoch"], "epochs": len(history), "minutes": minutes,
                     "history": history, "validation": report})
        log(f"seed {seed}: best epoch {best['epoch']}, validation ADE 3 s {report['all']['ADE_3s_m']:.3f} m, "
            f"{minutes:.1f} min")

    summary = {"settings": settings, "training": train_settings, "device": device,
               "parameters": n_parameters(model), "train_windows": int(is_train.sum()), "runs": runs}
    out = ROOT / "results" / "models" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    log(f"-> {out.relative_to(ROOT).as_posix()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frame", choices=["global", "relative", "agent"])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--train-on", nargs="+", choices=["TI", "FI"])
    args = parser.parse_args()
    run(args.frame, args.seeds, args.device, args.train_on)


if __name__ == "__main__":
    main()
