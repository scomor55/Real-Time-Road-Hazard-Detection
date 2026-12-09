"""One place that turns saved settings into a network (used for training and for loading checkpoints)."""

from __future__ import annotations

from torch import nn

from src.models.mlp import MLP
from src.models.sequence import SequenceNet

MODELS = ("mlp", "gru", "lstm", "cnn", "transformer", "flat")


def build_net(settings: dict) -> nn.Module:
    """Network described by ``settings`` (as written into every checkpoint and results file)."""
    model = settings["model"]
    hidden = tuple(settings["hidden"])
    dropout = float(settings.get("dropout", 0.0))
    modes = int(settings.get("modes", 1))
    if model == "mlp":
        return MLP(settings["n_inputs"], settings["fut_steps"], hidden, dropout, modes)
    if model in MODELS:
        layout = settings["layout"]
        return SequenceNet(model, layout["seq_shape"], layout["n_static"], layout.get("nb_shape"),
                           settings["size"], settings["layers"], hidden, dropout, settings["fut_steps"], modes,
                           settings.get("heads", 4))
    raise ValueError(f"unknown model {model!r}, expected one of {MODELS}")
