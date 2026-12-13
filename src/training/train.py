"""Shared training code for the learned models (PyTorch).

* fixed seed for every source of randomness (initial weights, order of examples);
* loss: average Euclidean distance between predicted and true positions over all 50 future steps;
  for models with several alternative futures ("modes"), winner-takes-all: only
  the alternative closest to the truth is pulled towards it, and the scores
  learn which alternative was closest (cross-entropy);
* optional learning-rate schedule: halve the rate when validation stops improving;
* early stopping on the validation metric used to compare methods
  (ADE up to 3 s on moving motor vehicles, of the most likely mode); the weights of the best epoch are kept;
* a limit on CPU threads (``TRAIN_THREADS``, default 6), so a laptop does not run at full load;
* checkpoints hold the weights, the normalisation and the settings, so a model
  can be loaded later without retraining.
"""

from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.evaluation.metrics import displacement_errors


@dataclass
class TrainConfig:
    learning_rate: float = 1e-3
    batch_size: int = 512
    max_epochs: int = 100
    patience: int = 6          # stop after this many epochs without a better validation ADE
    seed: int = 0
    lr_schedule: str = "none"  # "none" or "plateau" (halve the rate after lr_patience epochs without improvement)
    lr_patience: int = 2
    lr_factor: float = 0.5
    mode_loss_weight: float = 1.0   # weight of the mode-score loss (models with several futures)

    @classmethod
    def from_dict(cls, values: dict) -> "TrainConfig":
        return cls(**{k: values[k] for k in cls.__dataclass_fields__ if k in values})


def set_seed(seed: int) -> None:
    """Same seed, same initial weights and same order of examples."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_threads(default: int = 6) -> int:
    """Limit the CPU threads PyTorch uses (env ``TRAIN_THREADS``); returns the number set."""
    n = int(os.environ.get("TRAIN_THREADS", default))
    torch.set_num_threads(n)
    return n


def euclidean_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average distance in metres between predicted and true points (the ADE over all steps)."""
    return torch.sqrt(((pred - target) ** 2).sum(-1) + 1e-9).mean()


def winner_takes_all_loss(trajs: torch.Tensor, logits: torch.Tensor, target: torch.Tensor,
                          mode_weight: float = 1.0) -> torch.Tensor:
    """Loss for K alternative futures (N, K, T, 2) with scores (N, K).

    Only the alternative with the smallest ADE is trained towards the truth, so
    the alternatives can specialise (e.g. straight on / turn left); the scores
    are trained to point at that alternative.
    """
    ade = torch.sqrt(((trajs - target[:, None]) ** 2).sum(-1) + 1e-9).mean(-1)   # (N, K)
    best = ade.argmin(1)
    return ade.gather(1, best[:, None]).mean() + mode_weight * nn.functional.cross_entropy(logits, best)


def loss_of(output, target: torch.Tensor, cfg: "TrainConfig") -> torch.Tensor:
    if isinstance(output, tuple):
        return winner_takes_all_loss(*output, target, cfg.mode_loss_weight)
    return euclidean_loss(output, target)


@dataclass
class Normaliser:
    """Scales inputs and outputs to numbers around 1, which makes training easier.

    History inputs: minus mean, divided by standard deviation (per column, from
    the training windows; a column that is constant, such as the point "now" in
    the agent frame, is only shifted); the other columns stay as they are. Outputs: minus the
    mean per step, divided by one common scale for x and y, so that distances
    keep their shape and the loss can be computed in metres.
    """

    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_scale: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, scaled) -> "Normaliser":
        """``scaled``: number of leading columns to standardise, or a boolean mask over the columns."""
        if np.isscalar(scaled):
            mask = np.zeros(x.shape[1], bool)
            mask[:int(scaled)] = True
        else:
            mask = np.asarray(scaled, bool)
        x_mean = np.zeros(x.shape[1], np.float32)
        x_std = np.ones(x.shape[1], np.float32)
        cols = np.flatnonzero(mask)
        x_mean[cols] = x[:, cols].mean(0)
        std = x[:, cols].std(0)
        x_std[cols] = np.where(std > 1e-3, std + 1e-6, 1.0)
        y_mean = y.mean(0).astype(np.float32)
        return cls(x_mean, x_std, y_mean, float((y - y_mean).std()))

    def inputs(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.x_mean) / self.x_std).astype(np.float32)

    def to_dict(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "Normaliser":
        return cls(np.asarray(d["x_mean"], np.float32), np.asarray(d["x_std"], np.float32),
                   np.asarray(d["y_mean"], np.float32), float(d["y_scale"]))


class Scaled(nn.Module):
    """Wraps a network so that it takes raw inputs and returns positions in metres."""

    def __init__(self, net: nn.Module, norm: Normaliser):
        super().__init__()
        self.net = net
        self.register_buffer("x_mean", torch.as_tensor(norm.x_mean))
        self.register_buffer("x_std", torch.as_tensor(norm.x_std))
        self.register_buffer("y_mean", torch.as_tensor(norm.y_mean))
        self.y_scale = norm.y_scale

    def forward(self, x: torch.Tensor):
        out = self.net((x - self.x_mean) / self.x_std)
        if isinstance(out, tuple):                       # several futures and their scores
            return out[0] * self.y_scale + self.y_mean, out[1]
        return out * self.y_scale + self.y_mean


@torch.no_grad()
def predict_modes(model: nn.Module, x: np.ndarray, batch_size: int = 16384,
                  device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """All futures (N, K, fut_steps, 2) in metres and their probabilities (N, K); K = 1 for one-future models."""
    model.eval()
    trajs, probs = [], []
    for i in range(0, len(x), batch_size):
        out = model(torch.as_tensor(x[i:i + batch_size], device=device))
        if isinstance(out, tuple):
            trajs.append(out[0].cpu().numpy())
            probs.append(torch.softmax(out[1], 1).cpu().numpy())
        else:
            trajs.append(out[:, None].cpu().numpy())
            probs.append(np.ones((len(out), 1), np.float32))
    return np.concatenate(trajs).astype(np.float64), np.concatenate(probs).astype(np.float64)


def most_likely(trajs: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """The future with the highest probability (N, fut_steps, 2)."""
    return trajs[np.arange(len(trajs)), probs.argmax(1)]


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch_size: int = 16384, device: str = "cpu") -> np.ndarray:
    """Predictions (N, fut_steps, 2) in metres, in the frame of the inputs (the most likely future)."""
    return most_likely(*predict_modes(model, x, batch_size, device))


def ade_3s(pred: np.ndarray, fut: np.ndarray, fps: int = 10) -> float:
    return float(displacement_errors(pred, fut)[:, : 3 * fps].mean())


def fit(model: nn.Module, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
        cfg: TrainConfig, device: str = "cpu", log=print) -> list[dict]:
    """Train ``model`` (a :class:`Scaled` network) and keep the weights of the best validation epoch.

    Call :func:`set_seed` before creating the model, so that the initial weights
    are fixed too; the order of the examples comes from ``cfg.seed``. ``x_val``,
    ``y_val`` are the windows of the selection metric (moving motor vehicles of
    the validation split). Returns one row per epoch: training loss, validation
    ADE up to 3 s, the time it took and the learning rate.
    """
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    schedule = None
    if cfg.lr_schedule == "plateau":
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience, threshold=1e-4, threshold_mode="abs")
    xt = torch.as_tensor(x_train, device=device)
    yt = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    order = torch.Generator().manual_seed(cfg.seed)
    best, best_state, waited, history = np.inf, None, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        start = time.time()
        model.train()
        total, n = 0.0, 0
        for idx in torch.randperm(len(xt), generator=order).split(cfg.batch_size):
            idx = idx.to(device)
            loss = loss_of(model(xt[idx]), yt[idx], cfg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)
        val = ade_3s(predict(model, x_val, device=device), y_val)
        lr = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss_m": total / n, "val_ADE_3s_m": val,
                        "seconds": time.time() - start, "learning_rate": lr})
        if schedule is not None:
            schedule.step(val)
        improved = bool(np.isfinite(val) and val < best - 1e-4)
        history[-1]["improved"] = improved
        if improved:
            best, best_state, waited = val, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
        log(f"epoch {epoch:3d}  train loss {total / n:.3f}  val ADE 3 s {val:.3f} m  lr {lr:.1e}"
            f"{'  *' if improved else ''}  ({time.time() - start:.1f} s)")
        if waited >= cfg.patience:
            break
    if best_state is None:
        raise RuntimeError("validation ADE never became a finite number; training diverged")
    model.load_state_dict(best_state)
    return history


def best_epoch(history: list[dict]) -> dict:
    """The row of the epoch whose weights :func:`fit` kept (last improvement)."""
    return [r for r in history if r.get("improved", True)][-1]


def save_checkpoint(path: Path, model: Scaled, norm: Normaliser, settings: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "normaliser": norm.to_dict(), "settings": settings}, path)


def load_checkpoint(path: Path, build_net) -> tuple[Scaled, dict]:
    """Load a checkpoint; ``build_net(settings)`` must create the same network as in training."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = Scaled(build_net(ckpt["settings"]), Normaliser.from_dict(ckpt["normaliser"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["settings"]
