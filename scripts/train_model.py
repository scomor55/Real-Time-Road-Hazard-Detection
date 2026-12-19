"""Train one experiment from configs/models.yaml with every seed and report it on validation.

Only the train and validation windows are loaded; the test sets stay untouched
until the final model is chosen.

Usage (from the repository root, after ``python -m scripts.make_windows`` and,
for models with context, ``python -m scripts.make_signal_features`` /
``python -m scripts.make_neighbour_features``):
    python -m scripts.train_model                          # the default MLP (experiment mlp_agent)
    python -m scripts.train_model --experiment gru         # any named experiment
    python -m scripts.train_model --experiment gru --train-on FI   # train (and stop early) on FI only;
                                                           # TI validation is then an intersection never seen
    python -m scripts.train_model --list                   # names of all experiments

Protocol (from 9 December): validation is cut into 60 s blocks that alternate
between a *stop* half (early stopping, learning-rate schedule) and a *report*
half (the numbers used to compare models), see
:func:`src.data.windows.validation_half`. Writes checkpoints to
``checkpoints/experiments/<name>/seed<k>.pt`` and a summary (settings, learning
curves, validation metrics per seed) to ``results/experiments/<name>.json``,
where the name is the experiment's (plus ``_only-<intersections>`` with
``--train-on``). The 6 December runs (``run(frame)``, notebook 07) used the
whole validation for both and stay in ``results/models/`` and ``checkpoints/<name>/``. Environment: ``TRAIN_THREADS``
(CPU threads, default 6) and ``TRAIN_PAUSE_S`` (pause between seeds, default 20 s,
so that a laptop can cool down).
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.baselines.physics import speed
from src.data.windows import load_windows, validation_half
from src.evaluation.metrics import displacement_errors, metrics, moving_motor_vehicles
from src.models.build import build_net
from src.models.mlp import n_parameters
from src.training.data import load_context, model_data
from src.training.train import (Normaliser, Scaled, TrainConfig, best_epoch, fit, most_likely, predict_modes,
                                save_checkpoint, set_seed, set_threads)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CONTEXT_FILES = {"signal": "signal_features.npz", "neighbours": "neighbour_features.npz"}
PROTOCOLS = {  # where results and checkpoints go
    "full-val": (ROOT / "results" / "models", ROOT / "checkpoints"),
    "split-val": (ROOT / "results" / "experiments", ROOT / "checkpoints" / "experiments"),
}
VALIDATION_BLOCK_S = 60.0


def load_train_val(windows_path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Train and validation windows only."""
    meta, hist, fut = load_windows(windows_path)
    keep = meta["split"].isin(["train", "val"]).to_numpy()
    return meta[keep].reset_index(drop=True), hist[keep], fut[keep]


def experiment_settings(name: str) -> tuple[dict, dict]:
    """Model settings and training settings of a named experiment (defaults + its changes)."""
    cfg = yaml.safe_load(open(ROOT / "configs" / "models.yaml"))
    if name not in cfg["experiments"]:
        raise KeyError(f"unknown experiment {name!r}; see configs/models.yaml")
    change = cfg["experiments"][name] or {}
    return {**cfg["mlp"], **change.get("model", {})}, {**cfg["training"], **change.get("training", {})}


def context_arrays(model_settings: dict, window_ids: np.ndarray, suffix: str = "") -> dict:
    """Context features named in the settings, in the order of ``window_ids``.

    ``suffix`` selects another version of the files (``"_raw"``: built from raw positions).
    """
    out = {}
    for name in model_settings.get("context", []):
        path = PROCESSED / CONTEXT_FILES[name]
        if suffix and name == "neighbours":
            path = path.with_name(path.stem + suffix + path.suffix)
        out[name] = load_context(path, window_ids)
    return out


def inputs_for(meta, hist, fut, settings: dict, context: dict) -> dict:
    """Model data for any experiment (same frame, layout and context as in training)."""
    return model_data(meta, hist, fut, settings["frame"], settings["heading_lag_steps"],
                      settings["min_heading_displacement_m"], settings["model"],
                      context.get("signal"), context.get("neighbours"))


def validation_report(meta: pd.DataFrame, pred: np.ndarray, fut: np.ndarray, moving: np.ndarray,
                      report: np.ndarray | None = None) -> dict:
    """Metrics on moving motor vehicles of validation: all of it, and per intersection.

    With ``report`` (mask of the report half) the main numbers are on that half,
    and ``<intersection>_full`` holds both halves (useful for an intersection
    that was not used for early stopping).
    """
    errors = displacement_errors(pred, fut)
    keep = np.ones(len(meta), bool) if report is None else report
    out = {"all": metrics(errors[moving & keep])}
    for name in sorted(meta["intersection"].unique()):
        part = moving & (meta["intersection"] == name).to_numpy()
        out[name] = metrics(errors[part & keep])
        if report is not None:
            out[f"{name}_full"] = metrics(errors[part])
    return {k: {m: float(v) for m, v in d.items()} for k, d in out.items()}


def run(frame: str | None = None, seeds=None, device: str | None = None, train_on=None, log=print,
        experiment: str | None = None, protocol: str | None = None) -> dict:
    """Train one experiment with every seed.

    ``experiment``: a name from configs/models.yaml (default ``mlp_<frame>``, so
    ``run("global")`` still trains the MLP in the global frame). ``train_on``:
    intersections for training and early stopping (default all). ``protocol``:
    ``split-val`` (default for named experiments) or ``full-val`` (6 December, default for ``run(frame)``).
    """
    protocol = protocol or ("full-val" if experiment is None else "split-val")
    results_dir, checkpoints_dir = PROTOCOLS[protocol]
    experiment = experiment or f"mlp_{frame or 'agent'}"
    mcfg, train_settings = experiment_settings(experiment)
    bcfg = yaml.safe_load(open(ROOT / "configs" / "baselines.yaml"))
    seeds = seeds if seeds is not None else train_settings["seeds"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    threads = set_threads()
    pause_s = float(os.environ.get("TRAIN_PAUSE_S", 20))

    raw = mcfg.get("history", "smoothed") == "raw"
    meta, hist, fut = load_train_val(PROCESSED / ("windows_raw" if raw else "windows"))
    context = context_arrays(mcfg, meta["window_id"].to_numpy(), "_raw" if raw else "")
    data = inputs_for(meta, hist, fut, mcfg, context)
    del context
    # labels (moving or not) always from the smoothed history: raw and smoothed runs select the same windows
    label_hist = load_train_val(PROCESSED / "windows")[1] if raw else hist
    is_train = (meta["split"] == "train").to_numpy()
    is_val = (meta["split"] == "val").to_numpy()
    moving = moving_motor_vehicles(meta, speed(label_hist, bcfg["moving_speed_lag_steps"]),
                                   bcfg["moving_min_speed_mps"])
    del label_hist
    name = experiment
    if train_on:
        used = meta["intersection"].isin(train_on).to_numpy()
        is_train = is_train & used
        name += "_only-" + "-".join(train_on)
    else:
        used = np.ones(len(meta), bool)
    half = validation_half(meta, VALIDATION_BLOCK_S)
    report = (half == "report") if protocol == "split-val" else is_val
    stop = (half == "stop") if protocol == "split-val" else is_val
    sel = stop & moving & used                  # windows of the selection metric (early stopping)
    log(f"{name}: {is_train.sum():,} train windows, {sel.sum():,} validation windows "
        f"(moving motor vehicles, {protocol}), {data['x'].shape[1]} inputs, device {device}, {threads} threads")

    norm = Normaliser.fit(data["x"][is_train], data["y"][is_train], data["scaled"])
    settings = {**{k: v for k, v in mcfg.items()}, "experiment": experiment,
                "train_on": list(train_on) if train_on else "all",
                "n_inputs": int(data["x"].shape[1]), "fut_steps": int(data["y"].shape[1]), "layout": data["layout"]}
    settings["hidden"] = list(settings["hidden"])
    x_train, y_train = data["x"][is_train], data["y"][is_train]
    x_sel, y_sel = data["x"][sel], data["y"][sel]
    runs = []
    same = json.loads(json.dumps({"settings": settings, "training": train_settings, "protocol": protocol}))
    trained = False
    for k, seed in enumerate(seeds):
        # a seed that finished before an interruption (same settings) is not trained again
        done = checkpoints_dir / name / f"seed{seed}.json"
        if done.exists() and done.with_suffix(".pt").exists():
            saved = json.loads(done.read_text())
            weights = hashlib.sha256(done.with_suffix(".pt").read_bytes()).hexdigest()
            if {key: saved.get(key) for key in same} == same and saved.get("checkpoint_sha256") == weights:
                runs.append(saved["run"])
                log(f"seed {seed}: already trained ({done.name}), validation ADE 3 s "
                    f"{saved['run']['validation']['all']['ADE_3s_m']:.3f} m")
                continue
        done.unlink(missing_ok=True)            # this seed is trained again: its old record must not survive
        if trained and pause_s > 0:
            time.sleep(pause_s)
        trained = True
        cfg = TrainConfig.from_dict({**train_settings, "seed": seed})
        set_seed(seed)
        model = Scaled(build_net(settings), norm)
        start = time.time()
        history = fit(model, x_train, y_train, x_sel, y_sel, cfg, device=device, log=log)
        minutes = (time.time() - start) / 60
        model.cpu()
        save_checkpoint(checkpoints_dir / name / f"seed{seed}.pt", model, norm, settings)
        trajs, probs = predict_modes(model, data["x"][is_val])
        pred = most_likely(trajs, probs)
        rep_v = report[is_val] if protocol == "split-val" else None
        result = validation_report(meta[is_val].reset_index(drop=True), pred, data["y"][is_val], moving[is_val], rep_v)
        if trajs.shape[1] > 1:                  # several futures: also the best of them (minADE) and mode use
            err = np.linalg.norm(trajs - data["y"][is_val][:, None], axis=-1)[:, :, :30].mean(-1)
            mv = moving[is_val] & (rep_v if rep_v is not None else True)
            result["all"]["minADE_3s_m"] = float(err[mv].min(1).mean())
            result["all"]["mode_share"] = np.bincount(probs[mv].argmax(1), minlength=trajs.shape[1]).tolist()
        best = best_epoch(history)
        runs.append({"seed": seed, "best_epoch": best["epoch"], "epochs": len(history), "minutes": minutes,
                     "history": history, "validation": result})
        weights = hashlib.sha256(done.with_suffix(".pt").read_bytes()).hexdigest()
        done.write_text(json.dumps({**same, "checkpoint_sha256": weights, "run": runs[-1]}, indent=1))
        log(f"seed {seed}: best epoch {best['epoch']}, validation ADE 3 s {result['all']['ADE_3s_m']:.3f} m, "
            f"{minutes:.1f} min")

    summary = {"settings": settings, "training": train_settings, "protocol": protocol,
               "validation_block_s": VALIDATION_BLOCK_S if protocol == "split-val" else None,
               "device": device, "threads": threads,
               "parameters": n_parameters(build_net(settings)), "train_windows": int(is_train.sum()), "runs": runs}
    out = results_dir / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    key = "all"
    if train_on and "TI" not in train_on:       # TI never used: both validation halves of TI count
        key = "TI_full" if protocol == "split-val" else "TI"
    ade = np.array([r["validation"][key]["ADE_3s_m"] for r in runs])
    log(f"-> {out.relative_to(ROOT).as_posix()}: ADE 3 s ({key}) {ade.mean():.3f} ± "
        f"{ade.std(ddof=1) if len(ade) > 1 else float('nan'):.3f} m")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", help="name from configs/models.yaml (default mlp_agent)")
    parser.add_argument("--frame", choices=["global", "relative", "agent"], help="shortcut for mlp_<frame>")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--train-on", nargs="+", choices=["TI", "FI"])
    parser.add_argument("--list", action="store_true", help="print the experiment names and exit")
    args = parser.parse_args()
    if args.list:
        print("\n".join(yaml.safe_load(open(ROOT / "configs" / "models.yaml"))["experiments"]))
        return
    run(args.frame, args.seeds, args.device, args.train_on, experiment=args.experiment)


if __name__ == "__main__":
    main()
