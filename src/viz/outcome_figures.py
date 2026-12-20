"""Figures of the outcome-based warnings (notebook 16, report and poster), in English or Bosnian."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.viz.style import INK, INK_2, SERIES, TRACK_GREY, apply_style

GRU, CV, CA, EXACT = "GRU + neighbours", "CV (0.5 s)", "CA + stop", "actual future (check)"
COLOUR = {GRU: SERIES[0], CA: SERIES[1], CV: "#8a8883", EXACT: INK}      # the model is blue in every figure
TEXT = {
    "en": {GRU: "our model", CV: "constant velocity", CA: "constant acceleration with stop", EXACT: "perfect prediction (check)",
           "ttc": "Earlier rule: predicted footprints touch", "pet": "New rule: the same spot within 2 s (PET)",
           "x": "False alarms per hour (log scale)", "y": "Conflicts warned in advance", "diff": "Difference in F1, our model minus physics (95 % interval)",
           "FIDRT": "FIDRT (unseen intersection)", "A": "Test A (TI recording 2)", "pub": "published positions", "raw": "raw positions",
           "note": "Every point is one warning horizon. {n1} conflicts on the left, {n2} on the right. Model: mean of three seeds.",
           "early": "Conflicts warned at least 1 s ahead", "early_title": "Earlier warnings at the same number of false alarms (FIDRT)", "vs": "against "},
    "bs": {GRU: "naš model", CV: "konstantna brzina", CA: "konstantno ubrzanje sa zaustavljanjem", EXACT: "savršeno predviđanje (provjera)",
           "ttc": "Ranije pravilo: predviđeni sudar", "pet": "Novo pravilo: isto mjesto unutar 2 s (PET)",
           "x": "Lažni alarmi na sat (log skala)", "y": "Konflikti najavljeni unaprijed", "diff": "Razlika u F1, naš model minus fizika (95 % interval)",
           "FIDRT": "FIDRT (nepoznata raskrsnica)", "A": "Test A (TI, snimak 2)", "pub": "objavljene pozicije", "raw": "sirove pozicije",
           "note": "Svaka tačka je jedan horizont upozorenja. Lijevo {n1}, desno {n2} konflikata. Model: prosjek tri sjemena.",
           "early": "Konflikti najavljeni bar 1 s unaprijed", "early_title": "Ranija upozorenja uz isti broj lažnih alarma (FIDRT)", "vs": "prema: "},
}


def _family(table: pd.DataFrame) -> pd.Series:
    return table["method"].str.replace(r", seed\d$", "", regex=True)


def rule_curves(results: Path, lang: str = "en", part: str = "fidrt"):
    """Conflicts warned against false alarms per hour: the rule of notebook 11 and the PET rule side by side."""
    apply_style()
    t = TEXT[lang]
    ttc, pet = pd.read_csv(results / f"{part}_ttc_curve.csv"), pd.read_csv(results / f"{part}_pet_curve.csv")
    ttc["share"], pet["share"] = ttc["detected"] / ttc["of"], pet["recall"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    for ax, data, key in zip(axes, (ttc, pet), ("ttc", "pet")):
        mean = data.assign(family=_family(data)).groupby(["family", "horizon_s"])[["share", "false_alarms_per_h"]].mean().reset_index()
        for name in (EXACT, CA, CV, GRU):
            g = mean[(mean["family"] == name) & (mean["false_alarms_per_h"] > 0)]
            ax.plot(g["false_alarms_per_h"], g["share"], color=COLOUR[name], lw={GRU: 2.4, EXACT: 1.1}.get(name, 1.7), marker="o",
                    ms={GRU: 5, EXACT: 2.5}.get(name, 4), ls="--" if name == EXACT else "-", label=t[name], zorder=3 if name == GRU else 2)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.04)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "." if lang == "bs" else ",")))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f} %"))
        ax.set_title(t[key])
        ax.set_xlabel(t["x"])
    axes[0].set_ylabel(t["y"])
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.1, t["note"].format(n1=int(ttc["of"].iloc[0]), n2=int(pet["conflicts"].iloc[0])), fontsize=8, color=INK_2)
    fig.tight_layout()
    return fig


def early_curve(results: Path, lang: str = "en", part: str = "fidrt", level: float = 200, tag: str = ""):
    """Share of conflicts warned at least 1 s ahead against false alarms per hour, with the values at one level."""
    apply_style()
    t = TEXT[lang]
    fine = pd.read_csv(results / f"{part}_pet_curve_fine{tag}.csv")
    at = pd.read_csv(results / f"{part}_equal_alarms{tag}.csv")
    at = at[(at["score"] == "useful_recall") & (at["alarms_per_h"] == level)].set_index("reference")
    value = {GRU: at["model"].iloc[0], CV: at.loc[CV, "physics"], CA: at.loc[CA, "physics"]}
    mean = fine.assign(family=_family(fine)).groupby(["family", "horizon_s"])[["useful_recall", "false_alarms_per_h"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.axvline(level, color=INK, lw=0.9, ls=":")
    for name in (CA, CV, GRU):
        g = mean[mean["family"] == name]
        ax.plot(g["false_alarms_per_h"], g["useful_recall"], color=COLOUR[name], lw=2.6 if name == GRU else 1.8, label=t[name])
        inside = fine[(_family(fine) == name) & (fine["false_alarms_per_h"] <= level)]      # longest horizon within the level
        alarms = inside.sort_values("horizon_s").groupby("method")["false_alarms_per_h"].last().mean()
        ax.plot(alarms, value[name], "o", ms=9, color=COLOUR[name], mec="white", mew=1.5, zorder=4)
    for name, x, dy, side in ((GRU, 0.9, 0.05, "right"), (CV, 0.9, 0.05, "right"), (CA, 1.06, -0.03, "left")):
        ax.text(level * x, value[name] + dy, f"{100 * value[name]:.0f} %", ha=side, va="center", fontsize=11, fontweight="bold", color=COLOUR[name])
    ax.set_xscale("log")
    ax.set_xlim(30, 3000)
    ax.set_ylim(0, 0.8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "." if lang == "bs" else ",")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f} %"))
    ax.set_xlabel(t["x"])
    ax.set_ylabel(t["early"])
    ax.set_title(t["early_title"])
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def difference_plot(results: Path, lang: str = "en", setting: str = "chosen horizon"):
    """F1 of the model minus each physics method, with 60 s block intervals, on both tests and both position sources."""
    apply_style()
    t = TEXT[lang]
    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    y, ticks = 0, []
    for ref in (CV, CA):
        for part, name in (("fidrt", "FIDRT"), ("test_a", "A")):
            for tag, source in (("", "pub"), ("_raw", "raw")):
                d = pd.read_csv(results / f"{part}_pet_difference{tag}.csv")
                r = d[(d["score"] == "f1") & (d["setting"] == setting) & (d["reference"] == ref)].iloc[0]
                ax.plot([r["low"], r["high"]], [y, y], color=COLOUR[ref], lw=2.2, solid_capstyle="round")
                ax.plot(r["difference"], y, "o", ms=8, color=COLOUR[ref] if tag == "" else "white", mec=COLOUR[ref], mew=1.8)
                value = f"{r['difference']:+.2f}".replace("-", "−")
                ax.text(r["high"] + 0.012, y, value.replace(".", ",") if lang == "bs" else value, va="center", fontsize=8.5, color=INK_2)
                ticks.append((y, f"{t[name]}, {t[source]}"))
                y += 1
        ax.text(ax.get_xlim()[0], y - 4.55, t["vs"] + t[ref], fontsize=9.5, fontweight="bold", color=COLOUR[ref], va="bottom")
        y += 0.9
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks([a for a, _ in ticks], [b for _, b in ticks])
    ax.set_ylim(y - 0.7, -0.95)
    ax.set_xlim(-0.06, 0.56)
    for text in ax.texts:
        if text.get_fontweight() == "bold":
            text.set_x(0.008)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",") if lang == "bs" else f"{v:.1f}"))
    ax.set_xlabel(t["diff"])
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


EXAMPLE = {
    "en": {"title": ("Constant velocity: no warning", "Our model: warning"), "types": {}, "order": ("{} (passes first)", "{} (passes second)"),
           "past": "last 2 s", "pred": "predicted 5 s", "true": "what happened next", "spot": "crossed the same spot {pet} s apart"},
    "bs": {"title": ("Konstantna brzina: bez upozorenja", "Naš model: upozorenje"), "types": {"car": "auto", "van": "kombi", "truck": "kamion", "pedestrian": "pješak"},
           "order": ("{} (prolazi prvi)", "{} (prolazi drugi)"), "past": "zadnje 2 s", "pred": "predviđenih 5 s", "true": "šta se zatim desilo", "spot": "prošli isto mjesto u razmaku od {pet} s"},
}


def example_figure(case: dict, lang: str = "en", half_size_m: float = 24.0):
    """One conflict at the moment of the model's first warning: both predictions against what happened.

    ``case``: background (M, 2), spot (2,), centre (2,), pet, and for both road users, the one that passes
    first at index 0, types, ``past`` (P, 2), ``true`` (F, 2), ``pred`` (method -> (2, F, 2)), ``corners`` (4, 2).
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    apply_style()
    t = EXAMPLE[lang]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.1))
    colours = (SERIES[0], SERIES[1])
    for ax, name, title in zip(axes, (CV, GRU), t["title"]):
        ax.scatter(*case["background"].T, s=0.6, color=TRACK_GREY, alpha=0.55, lw=0, rasterized=True)
        for k in range(2):
            ax.plot(*case["true"][k].T, color=colours[k], lw=5, alpha=0.25, solid_capstyle="round")
            ax.plot(*case["past"][k].T, color=colours[k], lw=2)
            ax.plot(*case["pred"][name][k].T, color=colours[k], lw=2, ls=(0, (2, 1.4)))
            ax.add_patch(Polygon(case["corners"][k], closed=True, facecolor=colours[k], edgecolor=colours[k], lw=2.5, joinstyle="round", zorder=4))
        ax.plot(*case["spot"], "o", ms=13, mfc="none", mec="#d93a3a", mew=2, zorder=5)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(case["centre"][0] - half_size_m, case["centre"][0] + half_size_m)
        ax.set_ylim(case["centre"][1] - half_size_m, case["centre"][1] + half_size_m)
        ax.set_xticks([]), ax.set_yticks([])
        x0, y0 = case["centre"][0] + 0.5 * half_size_m, case["centre"][1] - 0.92 * half_size_m
        ax.plot([x0, x0 + 10], [y0, y0], color=INK_2, lw=1.5)
        ax.text(x0 + 5, y0 + 0.6, "10 m", ha="center", fontsize=8, color=INK_2)
    pet = f"{case['pet']:.1f}".replace(".", ",") if lang == "bs" else f"{case['pet']:.1f}"
    names = [order.format(t["types"].get(kind, kind)) for order, kind in zip(t["order"], case["types"])]
    handles = [Line2D([], [], color=colours[0], lw=6, label=names[0]), Line2D([], [], color=colours[1], lw=6, label=names[1]),
               Line2D([], [], color=INK_2, lw=2, label=t["past"]), Line2D([], [], color=INK_2, lw=2, ls=(0, (2, 1.4)), label=t["pred"]),
               Line2D([], [], color=INK_2, lw=5, alpha=0.25, label=t["true"]),
               Line2D([], [], color="none", marker="o", ms=10, mfc="none", mec="#d93a3a", mew=2, label=t["spot"].format(pet=pet))]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    return fig
