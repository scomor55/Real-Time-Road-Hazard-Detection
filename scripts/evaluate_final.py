"""Final evaluation: chosen models and physics baselines on validation (report half), test A and test B.

The test sets are opened only with ``--confirm-test``: they are measured once,
after the model has been chosen on validation (rule in the README).

Usage (from the repository root):
    python -m scripts.evaluate_final --experiments mlp_wide gru --chosen gru            # validation only
    python -m scripts.evaluate_final --experiments mlp_wide gru --chosen gru --confirm-test
    python -m scripts.evaluate_final ... --history raw --confirm-test     # history from raw positions

For every method and split: metrics (mean over seeds and their spread),
95 % intervals with two resampling units (60 s blocks of a recording, and road
users), the paired difference against CA + stop, errors by subgroup, and the
speed of the models. Predictions of the chosen model (seed 0) and of the
baselines are saved in the shared format (``preds/``) for the conflict warnings.
Writes ``results/final[_raw]/`` with ``--confirm-test`` (refuses if the tests were already measured there,
or if a test run started there and did not finish), otherwise ``results/final_val[_raw]/``. Also written:
the paired difference of the chosen model against every other method (``paired_vs_chosen.csv``), the ADE
of every moving motor vehicle window (``window_ade.npz``, mean over seeds) and the SHA-256 of every
checkpoint that was measured (in ``settings.json``).
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from scripts.train_model import CONTEXT_FILES, PROCESSED, VALIDATION_BLOCK_S
from src.baselines.physics import constant_acceleration, constant_velocity, speed
from src.data.fluid import find_files, load_routes
from src.data.windows import load_windows, validation_half
from src.evaluation.bootstrap import cluster_bootstrap, paired_difference, time_block_clusters, window_ade
from src.evaluation.metrics import displacement_errors, metrics, moving_motor_vehicles
from src.evaluation.predictions import save_predictions
from src.evaluation.subgroups import evaluation_labels, subgroup_metrics
from src.models.build import build_net
from src.models.frames import from_frame
from src.models.mlp import n_parameters
from src.training.data import load_context, model_data
from src.training.train import load_checkpoint, predict, set_threads

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints" / "experiments"
BASELINES = {"CV": dict(velocity_lag=1), "CA + stop": dict(velocity_lag=5, acceleration_lag=10, stop=True)}
REFERENCE = "CA + stop"


def choose_physics(hist: np.ndarray, fut: np.ndarray, mask: np.ndarray) -> dict:
    """Settings of CV and CA + stop chosen again on the given validation windows (used with raw history,
    where noise makes longer velocity periods better). Same grid idea as in notebook 02."""
    chosen = {}
    cv = {lag: metrics(displacement_errors(constant_velocity(hist[mask], fut.shape[1], velocity_lag=lag), fut[mask]))["ADE_3s_m"]
          for lag in (1, 2, 3, 5, 10)}
    chosen["CV"] = dict(velocity_lag=min(cv, key=cv.get))
    ca = {(v, a): metrics(displacement_errors(constant_acceleration(hist[mask], fut.shape[1], velocity_lag=v,
                                                                     acceleration_lag=a, stop=True), fut[mask]))["ADE_3s_m"]
          for v in (3, 5, 10) for a in (10, 15, 19) if v + a <= hist.shape[1] - 1}   # both velocities inside 2 s
    v, a = min(ca, key=ca.get)
    chosen["CA + stop"] = dict(velocity_lag=v, acceleration_lag=a, stop=True)
    print("physics settings chosen on validation:", chosen, flush=True)
    return chosen


def physics(name: str, hist: np.ndarray, fut_steps: int) -> np.ndarray:
    kw = BASELINES[name]
    if "acceleration_lag" in kw:
        return constant_acceleration(hist, fut_steps, **kw)
    return constant_velocity(hist, fut_steps, **kw)


_RAW_HIST: dict = {}


def raw_history(window_ids: np.ndarray) -> np.ndarray:
    """History from raw positions for the given windows (windows_raw.npz, loaded once)."""
    if not _RAW_HIST:
        arrays = np.load(PROCESSED / "windows_raw.npz")
        _RAW_HIST["index"] = pd.Series(np.arange(len(arrays["window_id"])), index=arrays["window_id"])
        _RAW_HIST["hist"] = arrays["hist"]
    return _RAW_HIST["hist"][_RAW_HIST["index"].loc[window_ids].to_numpy()]


def experiment_predictions(name: str, meta, hist, fut, raw: bool) -> tuple[list[np.ndarray], dict]:
    """Predictions (intersection coordinates) of every seed of an experiment, and facts about the model.

    A model trained on raw history (setting ``history: raw``) always gets raw history and raw neighbours;
    the others get the history of the run (``--history``).
    """
    paths = sorted((CHECKPOINTS / name).glob("seed*.pt"))
    if not paths:
        raise FileNotFoundError(f"no checkpoints for {name} in {CHECKPOINTS / name}")
    settings = torch.load(paths[0], map_location="cpu", weights_only=False)["settings"]
    if settings.get("history", "smoothed") == "raw" and not raw:
        hist, raw = raw_history(meta["window_id"].to_numpy()), True
    context = {}
    for c in settings.get("context", []):
        path = PROCESSED / CONTEXT_FILES[c]
        if raw and c == "neighbours":
            path = path.with_name(path.stem + "_raw" + path.suffix)
        context[c] = load_context(path, meta["window_id"].to_numpy())
    d = model_data(meta, hist, fut, settings["frame"], settings["heading_lag_steps"],
                   settings["min_heading_displacement_m"], settings["model"],
                   context.get("signal"), context.get("neighbours"))
    preds, facts = [], {}
    for path in paths:
        model, _ = load_checkpoint(path, build_net)
        preds.append(from_frame(predict(model, d["x"]), d["origin"], d["angle"]))
        facts = {"parameters": n_parameters(model), "seeds": len(paths), **speed_of(model, d["x"])}
    trained = settings.get("history", "smoothed")
    facts["input"] = trained if trained == "raw" or not raw else "trained smoothed, raw input"
    return preds, facts


def speed_of(model, x: np.ndarray) -> dict:
    """Milliseconds per window: in batches of 1,024 windows, and one window at a time (latency)."""
    with torch.no_grad():
        xb = torch.as_tensor(x[:8192])
        model(xb[:1024])
        start = time.perf_counter()
        for i in range(0, len(xb), 1024):
            model(xb[i:i + 1024])
        batch_ms = 1000 * (time.perf_counter() - start) / len(xb)
        start = time.perf_counter()
        for i in range(200):
            model(xb[i:i + 1])
        single_ms = 1000 * (time.perf_counter() - start) / 200
    return {"ms_per_window_batch": batch_ms, "ms_single_window": single_ms}


def evaluate_split(split: str, meta, hist, fut, experiments: list[str], raw: bool, routes,
                   chosen: str | None, suspicious: np.ndarray, seen_in_training: np.ndarray,
                   label_hist: np.ndarray) -> dict:
    """Everything for one split; returns the summary rows.

    ``label_hist``: the smoothed history, used only for the evaluation labels (moving, situation), so that
    results with raw and with smoothed history are on exactly the same windows.
    """
    bcfg = yaml.safe_load(open(ROOT / "configs" / "baselines.yaml"))
    moving = moving_motor_vehicles(meta, speed(label_hist, bcfg["moving_speed_lag_steps"]), bcfg["moving_min_speed_mps"])
    labels = evaluation_labels(meta, label_hist, fut, routes)
    errors, facts = {}, {}
    for name in BASELINES:
        pred = physics(name, hist, fut.shape[1])
        errors[name] = [displacement_errors(pred, fut).astype(np.float32)]
        save_predictions(ROOT / "preds", f"{name.replace(' + ', '_').replace(' ', '_').lower()}"
                         f"{'_raw' if raw else ''}", split, meta["window_id"].to_numpy(), pred)
        facts[name] = {"parameters": 0, "seeds": 1, "input": "raw" if raw else "smoothed"}
    for name in experiments:
        preds, facts[name] = experiment_predictions(name, meta, hist, fut, raw)
        errors[name] = [displacement_errors(p, fut).astype(np.float32) for p in preds]
        if name == chosen:
            save_predictions(ROOT / "preds", f"{name}_seed0{'_raw' if raw else ''}", split,
                             meta["window_id"].to_numpy(), preds[0])
        del preds

    blocks = time_block_clusters(meta)
    tracks = meta["track_uid"].to_numpy()
    subsets = {"moving motor vehicles": moving}
    if suspicious[moving].any():
        subsets["moving motor vehicles, record not shifted"] = moving & ~suspicious
    if seen_in_training[moving].any():
        subsets["moving motor vehicles, road users not in training"] = moving & ~seen_in_training
    # secondary measures of the signal hypothesis (README rules 12 and 16): vehicles that start from standstill
    # (picked by the future), and all vehicles that stand now (start or stay)
    motor = (labels["group"] == "motor vehicle").to_numpy()
    for name, situ in [("motor vehicles starting from standstill", ["starting from standstill"]),
                       ("motor vehicles standing now", ["starting from standstill", "standing"])]:
        mask = motor & labels["situation"].isin(situ).to_numpy()
        if mask.any():
            subsets[name] = mask
    rows, paired, paired_chosen = [], [], []
    window_values = {"window_id": meta["window_id"].to_numpy()[moving]}
    for subset, mask in subsets.items():
        ref = window_ade(errors[REFERENCE][0][mask])
        chosen_values = np.mean([window_ade(e[mask]) for e in errors[chosen]], axis=0) if chosen in errors else None
        for name, errs in errors.items():
            per_seed = [metrics(e[mask]) for e in errs]
            row = {"split": split, "subset": subset, "method": name, **facts[name]}
            for col in per_seed[0]:
                v = np.array([m[col] for m in per_seed], float)
                row[col] = v.mean()
                if col == "ADE_3s_m" and len(v) > 1:
                    row["seed_spread_m"] = v.std(ddof=1)
            values = np.mean([window_ade(e[mask]) for e in errs], axis=0)
            if subset == "moving motor vehicles":
                window_values[name] = values.astype(np.float32)
            for unit, clusters in [("block", blocks[mask]), ("road_user", tracks[mask])]:
                ci = cluster_bootstrap(values, clusters)
                row[f"ci_low_{unit}"], row[f"ci_high_{unit}"], row[f"clusters_{unit}"] = ci["low"], ci["high"], ci["clusters"]
            rows.append(row)
            if name != REFERENCE:
                for unit, clusters in [("block", blocks[mask]), ("road_user", tracks[mask])]:
                    d = paired_difference(values, ref, clusters)
                    paired.append({"split": split, "subset": subset, "method": name, "unit": unit, **d})
            if chosen_values is not None and name != chosen:      # chosen - other (negative: chosen is better)
                for unit, clusters in [("block", blocks[mask]), ("road_user", tracks[mask])]:
                    d = paired_difference(chosen_values, values, clusters)
                    paired_chosen.append({"split": split, "subset": subset, "chosen": chosen, "method": name,
                                          "unit": unit, **d})

    sub = []
    for by, mask in [("situation", (labels["group"] == "motor vehicle").to_numpy()), ("manoeuvre", moving),
                     ("group", (labels["situation"] == "moving").to_numpy()), ("intersection", moving)]:
        for name, errs in errors.items():
            t = pd.concat([subgroup_metrics(e, labels, by, mask) for e in errs]).groupby(by, as_index=False).mean(numeric_only=True)
            sub.append(t.rename(columns={by: "subgroup"}).assign(split=split, by=by, method=name))
    return {"rows": rows, "paired": paired, "paired_chosen": paired_chosen, "subgroups": sub,
            "window_ade": window_values}


def checkpoint_hashes(experiments: list[str]) -> dict:
    """SHA-256 of every checkpoint that is measured, so the tested weights can be checked later."""
    out = {}
    for name in experiments:
        for path in sorted((CHECKPOINTS / name).glob("seed*.pt")):
            out[f"{name}/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def uncommitted_code() -> list[str]:
    """Changed or new files under scripts/, src/ and configs/ (the code that produces the numbers)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "configs"], cwd=ROOT,
                             capture_output=True, text=True).stdout
    except OSError:
        return ["git not available"]
    return [line for line in out.splitlines() if line.strip() and "__pycache__" not in line]


def export_model(name: str) -> Path:
    """Copy the chosen model's checkpoints (all seeds) and settings to results/final_models/<name>/ (kept in git)."""
    import shutil
    out = ROOT / "results" / "final_models" / name
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted((CHECKPOINTS / name).glob("seed*.pt")):
        shutil.copy2(path, out / path.name)
    settings = torch.load(out / "seed0.pt", map_location="cpu", weights_only=False)["settings"]
    (out / "settings.json").write_text(json.dumps(settings, indent=1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--chosen", help="the model chosen on validation (its predictions are saved)")
    parser.add_argument("--history", choices=["smoothed", "raw"], default="smoothed")
    parser.add_argument("--confirm-test", action="store_true", help="also measure test A and test B (once!)")
    args = parser.parse_args()
    args.experiments = list(dict.fromkeys(args.experiments))         # each experiment once
    if args.chosen and args.chosen not in args.experiments:
        parser.error(f"--chosen {args.chosen} is not in --experiments")
    set_threads()
    raw = args.history == "raw"
    # validation-only runs never touch results/final*: the record of the single test opening stays as it was
    out_dir = ROOT / "results" / (("final" if args.confirm_test else "final_val") + ("_raw" if raw else ""))
    if args.confirm_test:
        if not args.chosen:
            parser.error("--confirm-test needs --chosen: the model is chosen on validation before the test is opened")
        done = out_dir / "settings.json"
        if done.exists() and json.loads(done.read_text()).get("tests"):
            raise SystemExit(f"{done.relative_to(ROOT).as_posix()} says the tests were already measured or a test run "
                             f"started there ({json.loads(done.read_text()).get('date')}); refusing to measure them again")
        dirty = uncommitted_code()
        if dirty:
            raise SystemExit("commit the code first, the test record must name the exact code: " + ", ".join(dirty))
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = checkpoint_hashes(args.experiments)
    record = {"experiments": args.experiments, "chosen": args.chosen, "history": args.history,
              "git_head": git_head(), "uncommitted_code": uncommitted_code(), "checkpoint_sha256": hashes}
    meta, hist, fut = load_windows(PROCESSED / ("windows_raw" if raw else "windows"))
    half = validation_half(meta, VALIDATION_BLOCK_S)
    label_hist = load_windows(PROCESSED / "windows")[1] if raw else hist
    if raw:
        bcfg = yaml.safe_load(open(ROOT / "configs" / "baselines.yaml"))
        stop = (half == "stop") & moving_motor_vehicles(meta, speed(label_hist, bcfg["moving_speed_lag_steps"]),
                                                         bcfg["moving_min_speed_mps"])
        BASELINES.update(choose_physics(hist, fut, stop))      # chosen on the stop half, reported on the others
    splits = {"val (report half)": half == "report"}
    if args.confirm_test:
        splits.update({"test A": (meta["split"] == "test").to_numpy(), "test B": (meta["split"] == "test_b").to_numpy()})
    data_dir = Path(os.environ.get("FLUID_DIR", ROOT / "data" / "FLUID"))
    routes = load_routes(find_files(data_dir, "*_Route.csv"))
    sig = np.load(PROCESSED / "signal_features.npz")
    suspicious = pd.Series(sig["suspicious"], index=sig["window_id"]).reindex(meta["window_id"]).to_numpy(bool)
    seen = meta["track_uid"].isin(meta.loc[meta["split"] == "train", "track_uid"]).to_numpy()
    rows, paired, paired_chosen, sub, window_values = [], [], [], [], {}
    for split, mask in splits.items():
        if split.startswith("test") and args.confirm_test and not (out_dir / "settings.json").exists():
            # written before the first test window is predicted: a crashed run cannot be repeated quietly
            record["started"] = time.strftime("%Y-%m-%d %H:%M")
            (out_dir / "settings.json").write_text(json.dumps({**record, "physics": BASELINES, "tests": "started",
                                                               "date": record["started"]}, indent=1))
        print(f"{split}: {mask.sum():,} windows", flush=True)
        idx = np.flatnonzero(mask)
        r = evaluate_split(split.split(" ")[0] if split.startswith("val") else split.replace(" ", "_"),
                           meta.iloc[idx].reset_index(drop=True), hist[idx], fut[idx], args.experiments, raw, routes,
                           args.chosen, suspicious[idx], seen[idx], label_hist[idx])
        rows += r["rows"]
        paired += r["paired"]
        paired_chosen += r["paired_chosen"]
        sub += r["subgroups"]
        window_values.update({f"{split.split(' ')[0] if split.startswith('val') else split.replace(' ', '_')}/{k}": v
                              for k, v in r["window_ade"].items()})
        del r
        # written after every split, so a crash in a later split keeps the earlier ones
        summary = pd.DataFrame(rows)
        summary.to_csv(out_dir / "summary.csv", index=False, float_format="%.4f")
        pd.DataFrame(paired).to_csv(out_dir / "paired_vs_ca_stop.csv", index=False, float_format="%.4f")
        pd.DataFrame(paired_chosen).to_csv(out_dir / "paired_vs_chosen.csv", index=False, float_format="%.4f")
        pd.concat(sub).to_csv(out_dir / "subgroups.csv", index=False, float_format="%.4f")
        np.savez_compressed(out_dir / "window_ade.npz", **window_values)
    (out_dir / "settings.json").write_text(json.dumps({**record, "physics": BASELINES, "tests": args.confirm_test,
                                                       "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    if args.chosen and args.confirm_test and not raw:
        export_model(args.chosen)
    main_rows = summary[summary["subset"] == "moving motor vehicles"]
    print(main_rows.pivot(index="method", columns="split", values="ADE_3s_m").round(3).to_string())
    print("->", out_dir.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
