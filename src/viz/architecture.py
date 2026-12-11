"""Block diagram of a trajectory model, drawn from its saved settings (for the report and the poster)."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.viz.style import BLUE, INK, INK_2, SERIES, SURFACE

ENCODER_NAMES = {
    "mlp": "no separate encoder:\nthe points go straight into\nthe fully connected layers",
    "gru": "GRU over 21 steps\n(state after the last step)",
    "lstm": "LSTM over 21 steps\n(state after the last step)",
    "cnn": "causal 1D convolutions\n(dilation {dilations}; last step)",
    "transformer": "Transformer encoder\n(self-attention between steps)",
    "flat": "fully connected layer\nover the flattened history",
}


def _box(ax, x, y, w, h, text, color, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.2, edgecolor=color, facecolor=SURFACE))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK,
            fontweight="bold" if bold else "normal")


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, linewidth=1.1, color=INK_2))


def draw_architecture(settings: dict, title: str | None = None):
    """Figure with the inputs, encoder, context and head of the model described by ``settings``."""
    model = settings["model"]
    context = settings.get("context", []) or []
    modes = int(settings.get("modes", 1))
    hidden = " x ".join(str(h) for h in settings["hidden"])
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.set_xlim(0, 12.6)
    ax.axis("off")
    ax.grid(False)
    rows = {"history": 3.55, "type": 2.45}            # centre heights of the input rows
    if "signal" in context:
        rows["signal"] = 1.55
    if "neighbours" in context:
        rows["neighbours"] = 0.65
    lo = min(rows.values()) - 0.45
    ax.set_ylim(lo - 0.25, 4.4)

    hist_text = ("history, last 2 s: 21 points\nin the road user's own frame\n"
                 + ("(x, y) of 20 points, flattened" if model == "mlp" else "(x, y, dx, dy) per step"))
    _box(ax, 0.1, rows["history"] - 0.5, 2.9, 1.0, hist_text, SERIES[0])
    _box(ax, 0.1, rows["type"] - 0.35, 2.9, 0.7, "road-user type\n(one-hot, 8 classes)", SERIES[0])
    if "signal" in rows:
        _box(ax, 0.1, rows["signal"] - 0.35, 2.9, 0.7, "signal state now: straight, left\n(colour, time since it changed)",
             SERIES[2])
    if "neighbours" in rows:
        _box(ax, 0.1, rows["neighbours"] - 0.35, 2.9, 0.7, "8 nearest road users within 50 m\n(position, velocity, group)",
             SERIES[3])

    jx, jw = 7.0, 1.0
    _box(ax, jx, lo, jw, 4.05 - lo, "joined\nvector", INK_2)
    dilations = ", ".join(str(2 ** k) for k in range(int(settings.get("layers", 4))))
    _box(ax, 3.6, rows["history"] - 0.55, 2.9, 1.1, ENCODER_NAMES[model].format(dilations=dilations), BLUE, bold=True)
    _arrow(ax, (3.0, rows["history"]), (3.6, rows["history"]))
    _arrow(ax, (6.5, rows["history"]), (jx, rows["history"]))
    _arrow(ax, (3.0, rows["type"]), (jx, rows["type"]))
    if "signal" in rows:
        _arrow(ax, (3.0, rows["signal"]), (jx, rows["signal"]))
    if "neighbours" in rows:
        y = rows["neighbours"]
        if model == "mlp":
            _arrow(ax, (3.0, y), (jx, y))
        else:
            _box(ax, 3.6, y - 0.4, 2.9, 0.8, "attention to neighbours\n(query: our road user;\nplus a 'nobody' entry)",
                 SERIES[3])
            _arrow(ax, (3.0, y), (3.6, y))
            _arrow(ax, (6.5, y), (jx, y))
            _arrow(ax, (5.05, rows["history"] - 0.55), (5.05, y + 0.4))

    mid = (lo + 4.05) / 2
    head = f"{'MLP' if model == 'mlp' else 'head'}: fully connected\n{hidden}, ReLU" + (f"\ndropout {settings['dropout']}" if settings.get("dropout") else "")
    _box(ax, 8.5, mid - 0.6, 1.8, 1.2, head, BLUE)
    _arrow(ax, (jx + jw, mid), (8.5, mid))
    out = ("future 5 s:\n50 points (x, y)" if modes == 1 else f"{modes} possible futures\n(50 points each)\n+ probabilities")
    _box(ax, 10.75, mid - 0.6, 1.8, 1.2, out, SERIES[1], bold=True)
    _arrow(ax, (10.3, mid), (10.75, mid))
    ax.text(11.65, mid - 0.75, "rotated back to the\nintersection's coordinates", fontsize=7.5, color=INK_2,
            va="top", ha="center")
    ax.set_title(title or f"Model: {settings.get('experiment', model)}", loc="left")
    return fig
