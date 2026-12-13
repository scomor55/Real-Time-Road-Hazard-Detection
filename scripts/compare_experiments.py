"""Apply the selection rule: is an experiment better than a reference, on the validation report half?

Rule (README, "Choosing a model"): a difference counts only if

1. it is larger than twice the spread between seeds, taking the larger of the two
   spreads (standard deviation over 3 seeds, ddof = 1), and
2. the 95 % interval of the paired difference excludes 0, with 60 s blocks of a
   recording as the resampling unit (errors averaged over seeds per window,
   the same resamples for both methods).

Otherwise the simpler model wins. Only validation windows are loaded.

Usage (from the repository root):
    python -m scripts.compare_experiments --reference mlp_plateau --experiments gru lstm cnn transformer
    python -m scripts.compare_experiments --reference "CA + stop" --experiments mlp_neighbours_only-FI --subset TI_full

``--subset report`` (default): moving motor vehicles of the report half. ``TI_full``:
moving motor vehicles of all TI validation windows (for models trained on FI only).
Writes ``results/experiments/compare_vs_<reference>.csv``.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.evaluate_final import BASELINES, experiment_predictions, physics
from scripts.train_model import PROCESSED, VALIDATION_BLOCK_S, load_train_val
from src.baselines.physics import speed
from src.data.windows import validation_half
from src.evaluation.bootstrap import paired_difference, time_block_clusters, window_ade
from src.evaluation.metrics import displacement_errors, moving_motor_vehicles
from src.training.train import set_threads

ROOT = Path(__file__).resolve().parents[1]


def seed_window_ades(name: str, meta, hist, fut) -> np.ndarray:
    """ADE up to 3 s of every window, one row per seed (physics: one row)."""
    if name in BASELINES:
        return window_ade(displacement_errors(physics(name, hist, fut.shape[1]), fut))[None]
    preds, _ = experiment_predictions(name, meta, hist, fut, raw=False)
    return np.stack([window_ade(displacement_errors(p, fut)) for p in preds])


def compare(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, n_boot: int = 2000) -> dict:
    """Rule applied to seed x window ADE arrays ``a`` (candidate) and ``b`` (reference)."""
    mean_a, mean_b = a.mean(1), b.mean(1)                      # ADE of every seed
    sd = lambda m: float(np.std(m, ddof=1)) if len(m) > 1 else 0.0
    sd_a, sd_b = sd(mean_a), sd(mean_b)
    d = paired_difference(a.mean(0), b.mean(0), clusters, n_boot=n_boot)
    per_block = pd.Series(a.mean(0) - b.mean(0)).groupby(pd.factorize(clusters)[0]).mean()
    diff = float(mean_a.mean() - mean_b.mean())
    threshold = 2 * max(sd_a, sd_b)
    excludes_0 = d["diff_high"] < 0 or d["diff_low"] > 0
    if abs(diff) > threshold and excludes_0:
        verdict = "better" if diff < 0 else "worse"
    else:
        verdict = "not recognised"
    return {"ADE_3s_m": float(mean_a.mean()), "sd_m": sd_a, "reference_ADE_3s_m": float(mean_b.mean()),
            "reference_sd_m": sd_b, "diff_m": diff, "two_max_sd_m": threshold,
            "diff_low_block": d["diff_low"], "diff_high_block": d["diff_high"],
            "blocks_better": f"{int((per_block < 0).sum())}/{len(per_block)}", "verdict": verdict}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", required=True, help="experiment name, or CV / 'CA + stop'")
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--subset", choices=["report", "TI_full"], default="report")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    set_threads()
    bcfg = yaml.safe_load(open(ROOT / "configs" / "baselines.yaml"))
    meta, hist, fut = load_train_val(PROCESSED / "windows")
    moving = moving_motor_vehicles(meta, speed(hist, bcfg["moving_speed_lag_steps"]), bcfg["moving_min_speed_mps"])
    if args.subset == "report":
        keep = moving & (validation_half(meta, VALIDATION_BLOCK_S) == "report")
    else:
        keep = moving & (meta["split"] == "val").to_numpy() & (meta["intersection"] == "TI").to_numpy()
    idx = np.flatnonzero(keep)
    meta, hist, fut = meta.iloc[idx].reset_index(drop=True), hist[idx], fut[idx]
    clusters = time_block_clusters(meta, VALIDATION_BLOCK_S)
    print(f"{args.subset}: {len(meta):,} windows, {pd.Series(clusters).nunique()} blocks of 60 s", flush=True)
    ref = seed_window_ades(args.reference, meta, hist, fut)
    rows = []
    for name in args.experiments:
        rows.append({"experiment": name, "reference": args.reference, "subset": args.subset,
                     **compare(seed_window_ades(name, meta, hist, fut), ref, clusters, args.n_boot)})
        print(f"{name}: {rows[-1]['diff_m']:+.4f} m, {rows[-1]['verdict']}", flush=True)
    table = pd.DataFrame(rows)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", args.reference).strip("_")
    suffix = "" if args.subset == "report" else f"_{args.subset}"
    out = ROOT / "results" / "experiments" / f"compare_vs_{slug}{suffix}.csv"
    if out.exists():                       # keep earlier comparisons with the same reference
        old = pd.read_csv(out)
        table = pd.concat([old[~old["experiment"].isin(table["experiment"])], table], ignore_index=True)
    table.to_csv(out, index=False, float_format="%.4f")
    print(table.drop(columns=["reference", "subset"]).round(4).to_string(index=False))
    print("->", out.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
