"""Warnings on development (FI validation part), test A and FIDRT: TTC-based and outcome-based (PET) evaluation.

Definition and protocol: docs/warnings_outcome.md, parameters: configs/pet.yaml, configs/warnings.yaml.

Usage (from the repository root, FLUID_DIR as for the other scripts):
    python -m scripts.evaluate_warnings --part dev            # predicts and chooses the horizon of every method
    python -m scripts.evaluate_warnings --part test_a fidrt   # needs the chosen horizons (horizons.json)
    python -m scripts.evaluate_warnings --history raw --part dev test_a fidrt   # the same from raw positions
    python -m scripts.evaluate_warnings --part test_a fidrt --equal-alarms      # methods at equal false alarms

Predicted conflicts are kept in data/processed/warnings/ (one file per recording
and method, reused when present), results in results/warnings_outcome/.
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines.physics import constant_acceleration, constant_velocity
from src.conflicts.model_warnings import eligible_rows, model_predictions
from src.conflicts.pet import (PetConfig, actual_crossings, block_counts, bootstrap_difference, recording_predicted_pet,
                               scores)
from src.conflicts.ttc import ConflictConfig, find_artifact_pairs, prepare_agents, reference_events
from src.conflicts.warnings import (WarningConfig, add_history_columns, match_warnings, pair_key,
                                    recording_predicted_conflicts, warnable, warning_episodes)
from src.data.fluid import add_raw_positions, find_files, load_trajectories

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "processed" / "warnings"
OUT = ROOT / "results" / "warnings_outcome"
MODELS = {"smoothed": ROOT / "results" / "final_models" / "gru_neighbours",
          "raw": ROOT / "results" / "final_models" / "gru_neighbours_raw"}
SEEDS = ["seed0", "seed1", "seed2"]
CV, CA = "CV (0.5 s)", "CA + stop"
METHODS = [CV, CA] + [f"GRU + neighbours, {s}" for s in SEEDS]
EXACT = "actual future (check)"                     # not a method: shows what each warning rule can find at best
ALARM_LEVELS = (100, 200, 400, 800)                 # false alarms per hour for the comparison at equal alarms
FINE_HORIZONS = np.round(np.arange(0.2, 4.95, 0.1), 1)
TTC_HORIZON = 2.5                                   # operating point of notebooks 04 and 11

WCFG = WarningConfig.from_dict(yaml.safe_load((ROOT / "configs" / "warnings.yaml").read_text(encoding="utf-8")))
PCFG = PetConfig.from_dict(yaml.safe_load((ROOT / "configs" / "pet.yaml").read_text(encoding="utf-8")))
CCFG = replace(ConflictConfig.from_dict(yaml.safe_load((ROOT / "configs" / "conflicts.yaml").read_text(encoding="utf-8"))),
               ttc_thresholds_s=(1.5, WCFG.event_threshold_s, WCFG.lenient_threshold_s))
DATA = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))


def recordings(part: str) -> list[Path]:
    """Trajectory files of a part: dev = FI, test_a = TI recording 2, fidrt = the recordings of test B."""
    files = [p for p in find_files(Path(os.environ.get("FLUID_DIR", ROOT / "data" / "FLUID")), "*_Traj.csv")
             if re.match(r"^\d{8}_", p.name)]
    names = {p: p.parents[1].name if p.parent.name == "traj" else p.parent.name for p in files}
    if part == "test_a":
        inter, rec = DATA["test_recording"].split("/")
        return [p for p in files if names[p] == inter and p.name == f"{rec}_Traj.csv"]
    keep = DATA["test_b_intersections"] if part == "fidrt" else ["FI"]
    return sorted(p for p in files if names[p] in keep)


def load(path: Path, part: str) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Trajectories and warning agents of one recording, and the first and last decision frame."""
    traj = load_trajectories([path])
    agents = prepare_agents(traj, CCFG)
    last = int(traj["frame"].max())
    first = int(traj["frame"].min())
    if part == "dev":                               # only the validation part; the history starts after its boundary
        boundary = int(np.ceil((1 - DATA["val_share"]) * last))
        agents, first = agents[agents["frame"] >= boundary], boundary
    return traj, add_history_columns(agents, WCFG), first, last


def with_raw_history(traj: pd.DataFrame, agents: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The same rows with raw positions: what a system sees without the look-ahead of the published smoothing."""
    raw = add_raw_positions(traj)
    raw = raw.assign(cx_m=raw["raw_x_m"], cy_m=raw["raw_y_m"])
    key = pd.MultiIndex.from_frame(raw[["id", "frame"]])
    row = key.get_indexer(pd.MultiIndex.from_frame(agents[["id", "frame"]]))
    assert (row >= 0).all()
    keep = agents.drop(columns=["has_history", "past_vx", "past_vy", "past_heading"])
    return raw, add_history_columns(keep.assign(cx_m=raw["cx_m"].to_numpy()[row], cy_m=raw["cy_m"].to_numpy()[row]), WCFG)


def actual_future(traj: pd.DataFrame, agents: pd.DataFrame) -> np.ndarray:
    """The actual next positions of every row of ``agents``; after the end of a track its last velocity goes on."""
    steps = WCFG.fut_steps
    out = np.empty((len(agents), steps, 2), np.float32)
    tracks = {i: (t["frame"].to_numpy(), t[["cx_m", "cy_m"]].to_numpy()) for i, t in traj.sort_values("frame").groupby("id")}
    for i, rows in agents.groupby("id").indices.items():
        frames, pos = tracks[i]
        velocity = (pos[-1] - pos[max(len(pos) - 6, 0)]) / max(min(len(pos) - 1, 5), 1)
        path = np.concatenate([pos, pos[-1] + velocity * np.arange(1, steps + 1)[:, None]])
        at = np.searchsorted(frames, agents["frame"].to_numpy()[rows])
        out[rows] = path[at[:, None] + np.arange(1, steps + 1)]
    return out


def cache_path(part: str, recording: str, kind: str) -> Path:
    return CACHE / part / f"{recording.replace('/', '_')}__{re.sub('[^A-Za-z0-9]+', '_', kind)}.pkl"


def stored(part: str, recording: str, method: str, history: str) -> Path:
    return cache_path(part, recording, method if history == "smoothed" else f"{history} {method}")


def reference(path: Path, part: str) -> str:
    """Reference of one recording: TTC events, actual crossings (PET), artifact pairs and its size."""
    start = time.time()
    traj, agents, first, last = load(path, part)
    recording = traj["recording"].iloc[0]
    out = cache_path(part, recording, "reference")
    if out.exists():
        return f"{recording}: reference ready"
    ref = reference_events(traj, CCFG, recording=recording)
    events = ref["events"]
    if len(events):
        events = events.assign(warnable=warnable(events, agents).to_numpy())
    arts = find_artifact_pairs(ref["gaps"], CCFG)
    artifacts = {pair_key(a, b) for a, b in zip(arts["id_1"], arts["id_2"])}
    crossings = actual_crossings(agents, PCFG)
    found = len(crossings)
    crossings = crossings[[pair_key(a, b) not in artifacts for a, b in zip(crossings["id_1"], crossings["id_2"])]]
    crossings = crossings.assign(recording=recording, warnable=warnable(crossings, agents).to_numpy())
    types = agents.drop_duplicates("id").set_index("id")["type"]
    crossings["type_1"], crossings["type_2"] = crossings["id_1"].map(types), crossings["id_2"].map(types)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"recording": recording, "first": first, "last": last, "events": events, "artifacts": artifacts,
                  "counts": ref["counts"], "crossings": crossings.reset_index(drop=True), "crossings_found": found,
                  "road_users": int(agents["id"].nunique()), "eligible": len(eligible_rows(agents)),
                  "max_in_view": int(agents.groupby("frame").size().max())}, out)
    return f"{recording}: {len(events)} TTC events, {len(crossings)} crossings in {time.time() - start:.0f} s"


def predict_method(path: Path, part: str, method: str, history: str) -> str:
    """Predicted conflicts of one method on one recording: footprints that touch (TTC rule) and predicted PET."""
    start = time.time()
    import torch
    torch.set_num_threads(1)
    traj, agents, _, _ = load(path, part)
    recording = traj["recording"].iloc[0]
    out = stored(part, recording, method, history)
    if out.exists():
        return f"{recording} | {method}: ready"
    if history == "raw":
        traj, agents = with_raw_history(traj, agents)
    if method == CV:
        predictor = partial(constant_velocity, fut_steps=WCFG.fut_steps, velocity_lag=5)
    elif method == CA:
        predictor = partial(constant_acceleration, fut_steps=WCFG.fut_steps, velocity_lag=5, acceleration_lag=10, stop=True)
    elif method == EXACT:
        predictor = actual_future(traj, agents)
    else:
        predictor = model_predictions(agents, traj, MODELS[history] / f"{method.split(', ')[1]}.pt")
    result = {"pet": recording_predicted_pet(agents, predictor, PCFG, WCFG)}
    if part != "dev":
        result["ttc"] = recording_predicted_conflicts(agents, predictor, WCFG)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(result, out)
    return f"{recording} | {method}: {time.time() - start:.0f} s"


def evaluate_pet(part: str, refs: list[dict], method: str, horizon: float, pet_s: float,
                 history: str) -> tuple[pd.DataFrame, dict]:
    """Block counts and summary of one method at one horizon and one PET threshold over the recordings of a part."""
    events, episodes = [], []
    for ref in refs:
        predicted = pd.read_pickle(stored(part, ref["recording"], method, history))["pet"]
        warned = warning_episodes(predicted[predicted["pet"] <= pet_s], horizon, WCFG)
        cross = ref["crossings"]
        main = cross[(cross["pet"] <= pet_s) & cross["warnable"]]
        lenient = cross[cross["pet"] <= max(pet_s, PCFG.pet_lenient_s)]
        m, w = match_warnings(warned, main, lenient, ref["artifacts"], WCFG)
        events.append(m.assign(recording=ref["recording"]))
        episodes.append(w.assign(recording=ref["recording"]))
    events, episodes = pd.concat(events, ignore_index=True), pd.concat(episodes, ignore_index=True)
    counts = block_counts(events, episodes, int(PCFG.bootstrap_block_s * WCFG.fps), PCFG.useful_lead_s)
    hours = sum(r["last"] - r["first"] for r in refs) / WCFG.fps / 3600
    s = scores(counts)
    return counts, {"method": method, "horizon_s": horizon, "pet_event_s": pet_s, "conflicts": len(events),
                    "detected": int(events["detected"].sum()), "warnings": len(episodes),
                    "false_alarms": int(episodes["false_alarm"].sum()), **s,
                    "false_alarms_per_h": episodes["false_alarm"].sum() / hours, "median_lead_s": events["lead_s"].median()}


def evaluate_ttc(part: str, refs: list[dict], history: str) -> pd.DataFrame:
    """The evaluation of notebook 11, unchanged, over all recordings of a part."""
    hours = sum(r["last"] - r["first"] for r in refs) / WCFG.fps / 3600
    rows = []
    for method in methods_of(history):
        for horizon in WCFG.horizons_s:
            matched, warned = [], []
            for ref in refs:
                ev = ref["events"]
                main = ev[(ev["threshold_s"] == WCFG.event_threshold_s) & ev["warnable"]]
                lenient = ev[ev["threshold_s"] == WCFG.lenient_threshold_s]
                episodes = warning_episodes(pd.read_pickle(stored(part, ref["recording"], method, history))["ttc"], horizon, WCFG)
                m, w = match_warnings(episodes, main, lenient, ref["artifacts"], WCFG)
                matched.append(m); warned.append(w)
            m, w = pd.concat(matched), pd.concat(warned)
            rows.append({"method": method, "horizon_s": horizon, "detected": int(m["detected"].sum()), "of": len(m),
                         "median_lead_s": m["lead_s"].median(), "warned_2s_ahead": int((m["lead_s"] >= WCFG.timely_lead_s).sum()),
                         "warnings": len(w), "false_alarms_per_h": w["false_alarm"].sum() / hours})
    return pd.DataFrame(rows)


def all_blocks(refs: list[dict]) -> pd.MultiIndex:
    size = int(PCFG.bootstrap_block_s * WCFG.fps)
    return pd.MultiIndex.from_tuples([(r["recording"], b) for r in refs for b in range(r["first"] // size, r["last"] // size + 1)],
                                     names=["recording", "block"])


def family(method: str) -> str:
    return "GRU + neighbours" if method.startswith("GRU") else method


def methods_of(history: str) -> list[str]:
    return METHODS + ([EXACT] if history == "smoothed" else [])


def compute(part: str, workers: int, history: str) -> list[dict]:
    files = recordings(part)
    print(f"{part}, {history} history: {len(files)} recordings", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(reference, p, part) for p in files]
        jobs += [pool.submit(predict_method, p, part, m, history) for m in methods_of(history) for p in files]
        for job in jobs:
            print("  ", job.result(), flush=True)
    return [pd.read_pickle(f) for f in sorted((CACHE / part).glob("*__reference.pkl"))]


def curve(part: str, refs: list[dict], history: str) -> pd.DataFrame:
    """All methods over all horizons at the main PET threshold."""
    out = pd.DataFrame([evaluate_pet(part, refs, m, h, PCFG.pet_event_s, history)[1]
                        for m in methods_of(history) for h in PCFG.horizons_s])
    out.insert(0, "family", out["method"].map(family))
    return out


def describe(part: str, refs: list[dict]) -> dict:
    cross = pd.concat([r["crossings"] for r in refs])
    return {"part": part, "recordings": len(refs), "minutes": round(sum(r["last"] - r["first"] for r in refs) / 600, 1),
            "road_users": sum(r["road_users"] for r in refs), "max_in_view": max(r["max_in_view"] for r in refs),
            **{f"pet_{t:g}s_warnable": int(((cross["pet"] <= t) & cross["warnable"]).sum()) for t in (1.0, 1.5, 2.0, 3.0)},
            "pet_2s_all": int((cross["pet"] <= 2).sum()), "artifact_crossings_removed": sum(r["crossings_found"] - len(r["crossings"]) for r in refs),
            **({f"ttc_{t:g}s_warnable": int(sum(((r["events"]["threshold_s"] == t) & r["events"]["warnable"]).sum() for r in refs))
                for t in (1.5, 2.0, 3.0)} if part != "dev" else {})}


def compare(part: str, refs: list[dict], horizon: dict, pet_s: float, history: str) -> tuple[list[dict], list[pd.DataFrame]]:
    """Scores of every method at its horizon, and the model minus each physics method with block intervals."""
    counts, rows, diffs = {}, [], []
    for m in METHODS:
        counts[m], row = evaluate_pet(part, refs, m, horizon[family(m)], pet_s, history)
        rows.append(row)
    for reference_name in (CV, CA):
        d = bootstrap_difference([counts[m] for m in METHODS if m.startswith("GRU")], counts[reference_name], all_blocks(refs))
        diffs.append(d.rename_axis("score").reset_index().assign(model="GRU + neighbours", reference=reference_name, pet_event_s=pet_s))
    return rows, diffs


def equal_alarms(part: str, refs: list[dict], history: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The methods at the same number of false alarms (added after the results, see docs/warnings_outcome.md).

    For every level of false alarms per hour each method gets its longest
    horizon (0.1 s grid) that stays within it. Returns the fine curves and the
    model minus each physics method at those horizons, with block intervals.
    """
    runs = {(m, h): evaluate_pet(part, refs, m, h, PCFG.pet_event_s, history) for m in METHODS for h in FINE_HORIZONS}
    fine = pd.DataFrame([row for _, row in runs.values()])
    out = []
    for level in ALARM_LEVELS:
        pick = {}
        for m in METHODS:
            inside = fine[(fine["method"] == m) & (fine["false_alarms_per_h"] <= level)]
            if len(inside):
                pick[m] = float(inside["horizon_s"].max())
        if len(pick) < len(METHODS):
            continue
        rows = fine.set_index(["method", "horizon_s"])
        for reference_name in (CV, CA):
            gru = [m for m in METHODS if m.startswith("GRU")]
            d = bootstrap_difference([runs[(m, pick[m])][0] for m in gru], runs[(reference_name, pick[reference_name])][0], all_blocks(refs))
            for score, r in d.iterrows():
                out.append({"alarms_per_h": level, "reference": reference_name, "score": score,
                            "model": np.mean([rows.loc[(m, pick[m]), score] for m in gru]),
                            "physics": rows.loc[(reference_name, pick[reference_name]), score], **r.to_dict(),
                            "model_horizon_s": np.mean([pick[m] for m in gru]), "physics_horizon_s": pick[reference_name]})
    return fine, pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", nargs="+", choices=["dev", "test_a", "fidrt"], required=True)
    parser.add_argument("--history", choices=["smoothed", "raw"], default="smoothed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--equal-alarms", action="store_true", help="only the comparison at equal false alarms (tests)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if args.history == "smoothed" else "_raw"
    chosen_path = OUT / f"horizons{tag}.json"
    for part in args.part:
        if part != "dev" and not chosen_path.exists():
            parser.error("the horizons are chosen on dev first: --part dev")
        refs = compute(part, args.workers, args.history)
        if args.equal_alarms:
            fine, at_level = equal_alarms(part, refs, args.history)
            fine.to_csv(OUT / f"{part}_pet_curve_fine{tag}.csv", index=False, float_format="%.4f")
            at_level.to_csv(OUT / f"{part}_equal_alarms{tag}.csv", index=False, float_format="%.4f")
            print(at_level[at_level["score"].isin(["f1", "recall", "useful_recall"])].round(3).to_string())
            continue
        if not tag:
            info = describe(part, refs)
            print(json.dumps(info, indent=1))
            (OUT / f"{part}_info.json").write_text(json.dumps(info, indent=1))
        c = curve(part, refs, args.history)
        c.to_csv(OUT / f"{part}_pet_curve{tag}.csv", index=False, float_format="%.4f")
        if part == "dev":
            f1 = c[c["method"] != EXACT].groupby(["family", "horizon_s"])["f1"].mean().round(6).reset_index()
            best = f1.sort_values(["family", "f1", "horizon_s"], ascending=[True, False, True]).drop_duplicates("family")
            chosen = dict(zip(best["family"], best["horizon_s"].astype(float)))
            chosen_path.write_text(json.dumps({"rule": "highest F1 on dev, ties to the shorter horizon", "horizon_s": chosen}, indent=1))
            print(c.groupby(["horizon_s", "family"])["f1"].mean().unstack().round(3).to_string())
            print("chosen horizons:", chosen)
            continue
        chosen = json.loads(chosen_path.read_text())["horizon_s"]
        fixed = {name: PCFG.fixed_horizon_s for name in chosen}
        rows, diffs = [], []
        for setting, horizon, pet_s in [("chosen horizon", chosen, PCFG.pet_event_s), ("fixed horizon", fixed, PCFG.pet_event_s),
                                        *(("sensitivity", chosen, p) for p in PCFG.sensitivity_pet_event_s)]:
            r, d = compare(part, refs, horizon, pet_s, args.history)
            rows += [{"setting": setting, **x} for x in r]
            diffs += [x.assign(setting=setting) for x in d]
        table, diffs = pd.DataFrame(rows), pd.concat(diffs, ignore_index=True)
        table.to_csv(OUT / f"{part}_pet{tag}.csv", index=False, float_format="%.4f")
        diffs.to_csv(OUT / f"{part}_pet_difference{tag}.csv", index=False, float_format="%.4f")
        ttc = evaluate_ttc(part, refs, args.history)
        ttc.to_csv(OUT / f"{part}_ttc_curve{tag}.csv", index=False, float_format="%.4f")
        show = ["setting", "method", "horizon_s", "conflicts", "detected", "warnings", "false_alarms", "recall", "precision", "f1",
                "useful_recall", "false_alarms_per_h", "median_lead_s"]
        print(table.loc[table["setting"] != "sensitivity", show].round(3).to_string())
        print(diffs[(diffs["setting"] != "sensitivity")].round(3).to_string())
        print(ttc[ttc["horizon_s"] == TTC_HORIZON].round(2).to_string())


if __name__ == "__main__":
    main()
