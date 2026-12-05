"""Saving and loading predictions in the shared format (see CONTRIBUTING.md)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_predictions(folder: Path, method: str, split: str, window_id: np.ndarray, pred: np.ndarray) -> Path:
    """Save predictions (N, fut_steps, 2) in metres as ``<folder>/<method>_<split>.npz``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{method}_{split}.npz"
    np.savez_compressed(path, pred=pred.astype(np.float32), window_id=np.asarray(window_id))
    return path


def load_predictions(folder: Path, method: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load predictions saved by :func:`save_predictions`; returns (window_id, pred)."""
    data = np.load(Path(folder) / f"{method}_{split}.npz")
    return data["window_id"], data["pred"]
