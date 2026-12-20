"""Does the chosen model really use its neighbours? A check on validation, not a choice.

The same trained weights are measured three times on the report half of validation (moving motor vehicles):
with the real neighbours, with no neighbours at all, and with the neighbours of a random other window. A model
that ignores its neighbours would not change. The second part looks at the attention: which entry gets the largest
weight, and where that road user is.

Usage (from the repository root, needs data/processed from make_windows and make_neighbour_features):
    python -m scripts.check_neighbours

Writes ``results/neighbour_check/errors.csv`` and ``results/neighbour_check/attention.csv``.
The test sets are not used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from scripts.train_model import CONTEXT_FILES, PROCESSED, VALIDATION_BLOCK_S
from src.baselines.physics import speed
from src.data.windows import load_windows, validation_half
from src.evaluation.bootstrap import window_ade
from src.evaluation.metrics import displacement_errors, moving_motor_vehicles
from src.models.build import build_net
from src.models.frames import from_frame
from src.training.data import NEIGHBOUR_POSITION_SCALE_M, load_context, model_data
from src.training.train import load_checkpoint, predict, set_threads

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "results" / "final_models" / "gru_neighbours"
OUT = ROOT / "results" / "neighbour_check"
SAME_LANE_M = 2.0      # at most this far to the side of the road user's own direction


@torch.no_grad()
def attention_weights(model, x: np.ndarray, batch_size: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Attention weights (N, 1 + K), first column "nobody", and neighbour positions (N, K, 2) in metres
    in the road user's own frame (x forward, y to the left)."""
    weights, positions = [], []
    for i in range(0, len(x), batch_size):
        xb = (torch.as_tensor(x[i:i + batch_size]) - model.x_mean) / model.x_std
        seq, _, nb = model.net.split(xb)
        _, w = model.net.neighbours(model.net.encode(seq), nb, return_weights=True)
        weights.append(w.numpy())
        positions.append(nb[..., 1:3].numpy() * NEIGHBOUR_POSITION_SCALE_M)
    return np.concatenate(weights), np.concatenate(positions)


def attention_summary(weights: np.ndarray, positions: np.ndarray) -> dict:
    """Where the entry with the largest weight is. Neighbours are sorted by distance, so index 1 is the nearest."""
    top = weights.argmax(1)
    somebody = top > 0
    pos = positions[np.flatnonzero(somebody), top[somebody] - 1]
    ahead = (pos[:, 0] > 0) & (np.abs(pos[:, 1]) < pos[:, 0])          # within 45 degrees of straight ahead
    same_lane = ahead & (np.abs(pos[:, 1]) <= SAME_LANE_M)
    n = max(somebody.sum(), 1)
    return {"windows": len(top), "somebody_%": 100 * somebody.mean(), "ahead_%_of_somebody": 100 * ahead.sum() / n,
            "same_lane_ahead_%_of_somebody": 100 * same_lane.sum() / n,
            "nearest_%_of_somebody": 100 * (top[somebody] == 1).sum() / n,
            "median_distance_ahead_m": float(np.median(np.linalg.norm(pos[ahead], axis=1))) if ahead.any() else np.nan}


def main() -> None:
    set_threads(4)
    bcfg = yaml.safe_load(open(ROOT / "configs" / "baselines.yaml"))
    meta, hist, fut = load_windows(PROCESSED / "windows")
    moving = moving_motor_vehicles(meta, speed(hist, bcfg["moving_speed_lag_steps"]), bcfg["moving_min_speed_mps"])
    idx = np.flatnonzero(moving & (validation_half(meta, VALIDATION_BLOCK_S) == "report"))
    meta, hist, fut = meta.iloc[idx].reset_index(drop=True), hist[idx], fut[idx]
    real = load_context(PROCESSED / CONTEXT_FILES["neighbours"], meta["window_id"].to_numpy())
    inputs = {"real neighbours": real, "no neighbours": np.zeros_like(real),
              "neighbours of a random other window": real[np.random.default_rng(0).permutation(len(real))]}
    errors, attention = [], []
    for path in sorted(WEIGHTS.glob("seed*.pt")):
        model, s = load_checkpoint(path, build_net)
        for name, neighbours in inputs.items():
            d = model_data(meta, hist, fut, s["frame"], s["heading_lag_steps"], s["min_heading_displacement_m"],
                           s["model"], None, neighbours)
            pred = from_frame(predict(model, d["x"]), d["origin"], d["angle"])
            errors.append({"neighbours": name, "seed": path.stem, "windows": len(meta),
                           "ADE_3s_m": window_ade(displacement_errors(pred, fut)).mean()})
            print(errors[-1], flush=True)
            if neighbours is real:
                attention.append({"seed": path.stem, **attention_summary(*attention_weights(model, d["x"]))})
                print(attention[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(errors).to_csv(OUT / "errors.csv", index=False, float_format="%.4f")
    pd.DataFrame(attention).to_csv(OUT / "attention.csv", index=False, float_format="%.2f")
    print(pd.DataFrame(errors).groupby("neighbours", sort=False)["ADE_3s_m"].agg(["mean", "std"]).round(4))
    print(pd.DataFrame(attention).drop(columns="seed").mean().round(2))


if __name__ == "__main__":
    main()
