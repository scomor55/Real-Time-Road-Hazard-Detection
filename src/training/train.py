"""Shared training code for the learned models (PyTorch).

* fixed seed for every source of randomness (initial weights, order of examples);
* loss: average Euclidean distance between predicted and true positions over all 50 future steps;
* early stopping on the validation metric used to compare methods
  (ADE up to 3 s on moving motor vehicles); the weights of the best epoch are kept;
* checkpoints hold the weights, the normalisation and the settings, so a model
  can be loaded later without retraining.
"""

from __future__ import annotations

import copy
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

    @classmethod
    def from_dict(cls, values: dict) -> "TrainConfig":
        return cls(**{k: values[k] for k in cls.__dataclass_fields__ if k in values})


def set_seed(seed: int) -> None:
    """Same seed, same initial weights and same order of examples."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def euclidean_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average distance in metres between predicted and true points (the ADE over all steps)."""
    return torch.sqrt(((pred - target) ** 2).sum(-1) + 1e-9).mean()


@dataclass
class Normaliser:
    """Scales inputs and outputs to numbers around 1, which makes training easier.

    Position inputs: minus mean, divided by standard deviation (per column, from
    the training windows); the one-hot columns stay 0 / 1. Outputs: minus the
    mean per step, divided by one common scale for x and y, so that distances
    keep their shape and the loss can be computed in metres.
    """

    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_scale: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, n_position_columns: int) -> "Normaliser":
        x_mean = np.zeros(x.shape[1], np.float32)
        x_std = np.ones(x.shape[1], np.float32)
        x_mean[:n_position_columns] = x[:, :n_position_columns].mean(0)
        x_std[:n_position_columns] = x[:, :n_position_columns].std(0) + 1e-6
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.x_mean) / self.x_std) * self.y_scale + self.y_mean


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch_size: int = 16384, device: str = "cpu") -> np.ndarray:
    """Predictions (N, fut_steps, 2) in metres, in the frame of the inputs."""
    model.eval()
    out = [model(torch.as_tensor(x[i:i + batch_size], device=device)).cpu().numpy()
           for i in range(0, len(x), batch_size)]
    return np.concatenate(out).astype(np.float64)


def ade_3s(pred: np.ndarray, fut: np.ndarray, fps: int = 10) -> float:
    return float(displacement_errors(pred, fut)[:, : 3 * fps].mean())


def fit(model: nn.Module, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
        cfg: TrainConfig, device: str = "cpu", log=print) -> list[dict]:
    """Train ``model`` (a :class:`Scaled` network) and keep the weights of the best validation epoch.

    Call :func:`set_seed` before creating the model, so that the initial weights
    are fixed too; the order of the examples comes from ``cfg.seed``. ``x_val``, ``y_val`` are the windows of the selection metric (moving motor
    vehicles of the validation split). Returns one row per epoch: training loss,
    validation ADE up to 3 s and the time it took.
    """
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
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
            loss = euclidean_loss(model(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)
        val = ade_3s(predict(model, x_val, device=device), y_val)
        history.append({"epoch": epoch, "train_loss_m": total / n, "val_ADE_3s_m": val,
                        "seconds": time.time() - start})
        improved = val < best - 1e-4
        if improved:
            best, best_state, waited = val, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
        log(f"epoch {epoch:3d}  train loss {total / n:.3f} m  val ADE 3 s {val:.3f} m"
            f"{'  *' if improved else ''}  ({time.time() - start:.1f} s)")
        if waited >= cfg.patience:
            break
    model.load_state_dict(best_state)
    return history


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
