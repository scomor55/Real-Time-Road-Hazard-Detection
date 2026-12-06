"""Time-to-collision (TTC) and conflict events on road-user trajectories.

A road user is approximated by its footprint: circles of radius ``width / 2``
placed along its heading, so that the circles cover the length of the box.
TTC is the time until two footprints touch if both road users keep their
current velocity (constant-velocity extrapolation). It is computed for every
pair of road users in every frame; a *conflict event* is a run of frames in
which the TTC of one pair stays below a threshold.

All positions are in metres, velocities in m/s, angles in radians, time in s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MOTOR_VEHICLES = {"car", "van", "truck", "bus", "trailer"}
TWO_THREE_WHEELERS = {"moped", "tricycle"}


@dataclass
class ConflictConfig:
    """Parameters of the conflict definition (see configs/conflicts.yaml)."""

    ttc_thresholds_s: tuple[float, ...] = (1.0, 1.5, 2.0)
    main_threshold_s: float = 1.5
    ttc_max_s: float = 3.0
    min_relative_speed_mps: float = 1.0
    min_track_displacement_m: float = 5.0
    box_margin_m: float = 0.3
    max_speed_mps: float = 25.0
    edge_trim_s: float = 1.0
    artifact_overlap_m: float = 0.3
    merge_gap_s: float = 1.0
    min_event_frames: int = 2
    same_direction_max_deg: float = 30.0
    opposite_direction_min_deg: float = 150.0

    @classmethod
    def from_dict(cls, values: dict) -> "ConflictConfig":
        values = dict(values)
        values["ttc_thresholds_s"] = tuple(values.get("ttc_thresholds_s", cls.ttc_thresholds_s))
        return cls(**{k: v for k, v in values.items() if k in cls.__dataclass_fields__})


def footprint_offsets(length: float, width: float) -> np.ndarray:
    """Positions of the footprint circles along the heading, relative to the centre.

    Circles have radius ``width / 2`` and are spaced at most ``width / 2`` apart,
    from ``-(length - width) / 2`` to ``+(length - width) / 2``. The footprint
    therefore has the exact width and length of the box; only the corners are rounded.
    Returns a 1-D array of offsets in metres.
    """
    span = max(length - width, 0.0)
    if span == 0.0:
        return np.zeros(1)
    n = int(np.ceil(span / (width / 2))) + 1
    return np.linspace(-span / 2, span / 2, n)


def circles_ttc(p: np.ndarray, v: np.ndarray, radius_sum: np.ndarray) -> np.ndarray:
    """TTC for pairs of circles moving with constant velocity.

    Parameters
    ----------
    p : (..., 2) relative position of circle B with respect to circle A (m)
    v : (..., 2) relative velocity of B with respect to A (m/s)
    radius_sum : (...) sum of the two radii (m)

    Returns
    -------
    (...) time until the circles touch (s); ``inf`` if they never touch in the
    future, ``0`` if they already overlap.
    """
    a = np.einsum("...i,...i->...", v, v)
    b = 2 * np.einsum("...i,...i->...", p, v)
    c = np.einsum("...i,...i->...", p, p) - radius_sum**2
    disc = b**2 - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = (-b - np.sqrt(disc)) / (2 * a)
    ttc = np.where((a > 1e-9) & (disc >= 0) & (b < 0) & (tau > 0), tau, np.inf)
    return np.where(c <= 0, 0.0, ttc)


def prepare_agents(traj: pd.DataFrame, cfg: ConflictConfig, fps: float = 10.0) -> pd.DataFrame:
    """Select and annotate the road users used for conflict analysis.

    Drops parked road users (net displacement below ``min_track_displacement_m``),
    except pedestrians, and adds the columns used by :func:`frame_pairs_ttc`:

    * ``vx``, ``vy`` recomputed from positions (central difference over two frames).
      FLUID's own ``vx``/``vy``/``yaw`` are rotated relative to the real motion in
      about 1 % of moving rows (35-66 tracks per recording), so they are not used;
    * ``heading``: direction of motion, held at the last value while the road user
      moves slower than 1 m/s (direction of a nearly stopped object is noise);
    * rows faster than ``max_speed_mps`` (90 km/h) are dropped: in an urban
      intersection they are position jumps of the tracker, not real motion;
    * the first and last ``edge_trim_s`` of every track are dropped: road users
      enter and leave the view at the image border, where their box is cut, so
      the centre seems to brake hard in the last frames (a fake rear-end
      conflict with the follower) and to jump in the first ones;
    * footprint size ``length`` / ``width``: FLUID boxes are larger than the
      vehicles (median car box 5.2 x 2.5 m against about 4.7 x 1.85 m for a real
      car), so ``box_margin_m`` is removed from every side of the box.

    ``traj`` must contain one recording with FLUID columns
    (frame, id, type, cx_m, cy_m, length_med, width_med).
    """
    g = traj.sort_values("frame").groupby("id")
    disp = np.hypot(g["cx_m"].last() - g["cx_m"].first(), g["cy_m"].last() - g["cy_m"].first())
    types = g["type"].first()
    keep = disp.index[(disp >= cfg.min_track_displacement_m) | (types == "pedestrian")]
    agents = traj[traj["id"].isin(keep)].sort_values(["id", "frame"]).copy()
    g = agents.groupby("id")
    trim = cfg.edge_trim_s * fps
    agents = agents[(agents["frame"] >= g["frame"].transform("min") + trim)
                    & (agents["frame"] <= g["frame"].transform("max") - trim)]
    g = agents.groupby("id")
    dt = (g["frame"].shift(-1) - g["frame"].shift(1)) / fps
    agents["vx"] = ((g["cx_m"].shift(-1) - g["cx_m"].shift(1)) / dt)
    agents["vy"] = ((g["cy_m"].shift(-1) - g["cy_m"].shift(1)) / dt)
    agents[["vx", "vy"]] = agents.groupby("id")[["vx", "vy"]].transform(lambda c: c.ffill().bfill()).fillna(0.0)
    moving = np.hypot(agents["vx"], agents["vy"]) >= 1.0
    agents["heading"] = np.where(moving, np.arctan2(agents["vy"], agents["vx"]), np.nan)
    agents["heading"] = agents.groupby("id")["heading"].transform(lambda h: h.ffill().bfill()).fillna(0.0)
    agents = agents[np.hypot(agents["vx"], agents["vy"]) <= cfg.max_speed_mps]
    agents["length"] = (agents["length_med"] - 2 * cfg.box_margin_m).clip(lower=0.5)
    agents["width"] = (agents["width_med"] - 2 * cfg.box_margin_m).clip(lower=0.5)
    return agents


def frame_pairs_ttc(frame: pd.DataFrame, cfg: ConflictConfig) -> pd.DataFrame:
    """TTC for every pair of road users in one frame.

    Returns one row per pair whose TTC is at most ``ttc_max_s`` and whose
    relative speed is at least ``min_relative_speed_mps``, with columns
    id_1, id_2, ttc, overlap (footprints already touching), gap (current distance
    between footprints, m), rel_speed, heading_diff_deg, speed_1, speed_2,
    lateral_offset (sideways distance between the centres across the heading of
    road user 1), corridor (half the sum of the widths), x, y (midpoint).
    """
    n = len(frame)
    if n < 2:
        return pd.DataFrame()

    pos = frame[["cx_m", "cy_m"]].to_numpy()
    vel = frame[["vx", "vy"]].to_numpy()
    heading = frame["heading"].to_numpy()
    length = frame["length"].to_numpy()
    width = frame["width"].to_numpy()
    ids = frame["id"].to_numpy()

    i, j = np.triu_indices(n, k=1)
    rel_v = vel[j] - vel[i]
    rel_speed = np.hypot(rel_v[:, 0], rel_v[:, 1])
    dist = np.hypot(*(pos[j] - pos[i]).T)
    reach = (length[i] + length[j]) / 2  # the footprints cannot touch from farther than this
    candidate = (rel_speed >= cfg.min_relative_speed_mps) & (dist - reach <= rel_speed * cfg.ttc_max_s)
    i, j, rel_v, rel_speed = i[candidate], j[candidate], rel_v[candidate], rel_speed[candidate]
    if len(i) == 0:
        return pd.DataFrame()

    offsets = [footprint_offsets(length[k], width[k]) for k in range(n)]
    k_max = max(len(o) for o in offsets)
    off = np.full((n, k_max), np.nan)
    for k, o in enumerate(offsets):
        off[k, : len(o)] = o
    direction = np.stack([np.cos(heading), np.sin(heading)], axis=1)
    centres = pos[:, None, :] + off[:, :, None] * direction[:, None, :]  # (n, k_max, 2)

    rel_p = centres[j][:, None, :, :] - centres[i][:, :, None, :]  # (pairs, k, k, 2)
    radius_sum = ((width[i] + width[j]) / 2)[:, None, None]
    ttc_circles = circles_ttc(rel_p, rel_v[:, None, None, :], radius_sum)
    ttc_circles = np.where(np.isnan(rel_p[..., 0]), np.inf, ttc_circles)
    ttc = ttc_circles.reshape(len(i), -1).min(axis=1)
    gap = np.nanmin(np.linalg.norm(rel_p, axis=-1).reshape(len(i), -1), axis=1) - radius_sum[:, 0, 0]

    keep = ttc <= cfg.ttc_max_s
    i, j, ttc, rel_speed, gap = i[keep], j[keep], ttc[keep], rel_speed[keep], gap[keep]
    diff = np.abs(np.angle(np.exp(1j * (heading[j] - heading[i]))))
    speed = np.hypot(vel[:, 0], vel[:, 1])
    rel_pos = pos[j] - pos[i]
    lateral = np.abs(-np.sin(heading[i]) * rel_pos[:, 0] + np.cos(heading[i]) * rel_pos[:, 1])
    return pd.DataFrame(
        {
            "id_1": ids[i], "id_2": ids[j], "ttc": ttc, "overlap": ttc == 0.0, "gap": gap,
            "rel_speed": rel_speed, "heading_diff_deg": np.degrees(diff),
            "speed_1": speed[i], "speed_2": speed[j],
            "lateral_offset": lateral, "corridor": (width[i] + width[j]) / 2,
            "x": (pos[i, 0] + pos[j, 0]) / 2, "y": (pos[i, 1] + pos[j, 1]) / 2,
        }
    )


def recording_pairs_ttc(traj: pd.DataFrame, cfg: ConflictConfig) -> pd.DataFrame:
    """Run :func:`frame_pairs_ttc` on every frame of one recording."""
    agents = prepare_agents(traj, cfg)
    rows = []
    for frame_no, frame in agents.groupby("frame", sort=True):
        pairs = frame_pairs_ttc(frame, cfg)
        if len(pairs):
            pairs.insert(0, "frame", frame_no)
            rows.append(pairs)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def pair_category(type_1: str, type_2: str) -> str:
    """Name the kind of interaction: vehicle–vehicle, vehicle–two-wheeler, with pedestrian, other."""
    types = {type_1, type_2}
    if "pedestrian" in types:
        return "with pedestrian"
    if types <= MOTOR_VEHICLES:
        return "vehicle–vehicle"
    if types & MOTOR_VEHICLES and types & TWO_THREE_WHEELERS:
        return "vehicle–two-wheeler"
    return "two-wheeler–two-wheeler"


def conflict_type(heading_diff_deg: float, cfg: ConflictConfig) -> str:
    """Name the conflict by the angle between the two headings."""
    if heading_diff_deg <= cfg.same_direction_max_deg:
        return "same direction"
    if heading_diff_deg >= cfg.opposite_direction_min_deg:
        return "opposite direction"
    return "crossing"


def extract_events(pairs: pd.DataFrame, threshold_s: float, cfg: ConflictConfig,
                   artifact_pairs: pd.DataFrame | None = None, fps: float = 10.0) -> pd.DataFrame:
    """Group frames with TTC below ``threshold_s`` into conflict events.

    A frame counts when all of these hold:

    * TTC is below ``threshold_s`` and the footprints do not already overlap;
    * the pair is not in ``artifact_pairs`` (see :func:`find_artifact_pairs`).

    Frames of the same pair closer than ``merge_gap_s`` form one event, and an
    event needs at least ``min_event_frames`` frames (a single frame is noise).
    ``onset_frame`` is the first frame below the threshold: a warning must come before it.
    """
    key = ["id_1", "id_2"]
    data = pairs
    if artifact_pairs is not None and len(artifact_pairs):
        data = data.merge(artifact_pairs[key].assign(_art=True), on=key, how="left")
        data = data[data["_art"].isna()].drop(columns="_art")
    below = data[(data["ttc"] < threshold_s) & ~data["overlap"]].sort_values(key + ["frame"])
    if below.empty:
        return pd.DataFrame()
    step = below.groupby(key)["frame"].diff()
    below = below.assign(event=(step.isna() | (step > cfg.merge_gap_s * fps)).cumsum())
    size = below.groupby("event")["frame"].size()
    below = below[below["event"].isin(size.index[size >= cfg.min_event_frames])]
    if below.empty:
        return pd.DataFrame()
    at_min = below.loc[below.groupby("event")["ttc"].idxmin()].set_index("event")
    events = pd.DataFrame(
        {
            "id_1": at_min["id_1"], "id_2": at_min["id_2"],
            "onset_frame": below.groupby("event")["frame"].min(),
            "end_frame": below.groupby("event")["frame"].max(),
            "min_ttc_frame": at_min["frame"], "min_ttc": at_min["ttc"],
            "rel_speed": at_min["rel_speed"], "heading_diff_deg": at_min["heading_diff_deg"],
            "speed_1": at_min["speed_1"], "speed_2": at_min["speed_2"],
            "x": at_min["x"], "y": at_min["y"],
        }
    ).reset_index(drop=True)
    events["conflict_type"] = [conflict_type(d, cfg) for d in events["heading_diff_deg"]]
    events["threshold_s"] = threshold_s
    return events


def find_artifact_pairs(gap_pairs: pd.DataFrame, cfg: ConflictConfig) -> pd.DataFrame:
    """Pairs whose footprints overlap by more than ``artifact_overlap_m`` in some frame.

    Road users in the data did not collide, so such an overlap is a tracking error:
    one vehicle tracked twice, or a truck and its trailer as two tracks.
    ``gap_pairs`` comes from :func:`recording_pairs_gap`.
    """
    return gap_pairs.loc[gap_pairs["gap"] < -cfg.artifact_overlap_m, ["id_1", "id_2"]].drop_duplicates()


def footprint_centres(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Circle centres (n, k_max, 2) of every road user in a frame, NaN-padded, and radii (n,)."""
    pos = frame[["cx_m", "cy_m"]].to_numpy()
    heading = frame["heading"].to_numpy()
    length, width = frame["length"].to_numpy(), frame["width"].to_numpy()
    offsets = [footprint_offsets(length[k], width[k]) for k in range(len(frame))]
    off = np.full((len(frame), max(len(o) for o in offsets)), np.nan)
    for k, o in enumerate(offsets):
        off[k, : len(o)] = o
    direction = np.stack([np.cos(heading), np.sin(heading)], axis=1)
    return pos[:, None, :] + off[:, :, None] * direction[:, None, :], width / 2


def frame_pairs_gap(frame: pd.DataFrame, gap_max_m: float) -> pd.DataFrame:
    """Actual distance between footprints for every pair closer than ``gap_max_m`` in one frame.

    Returns columns id_1, id_2, gap (m, negative if the footprints overlap),
    rel_speed (m/s), heading_diff_deg, speed_1, speed_2, x, y, and
    lateral_offset (sideways distance between the centres, measured across the
    heading of road user 1) with corridor (half the sum of the two widths).
    """
    n = len(frame)
    if n < 2:
        return pd.DataFrame()
    pos = frame[["cx_m", "cy_m"]].to_numpy()
    vel = frame[["vx", "vy"]].to_numpy()
    heading = frame["heading"].to_numpy()
    length = frame["length"].to_numpy()
    ids = frame["id"].to_numpy()
    i, j = np.triu_indices(n, k=1)
    dist = np.hypot(*(pos[j] - pos[i]).T)
    near = dist <= (length[i] + length[j]) / 2 + gap_max_m
    i, j = i[near], j[near]
    if len(i) == 0:
        return pd.DataFrame()
    centres, radius = footprint_centres(frame)
    d = np.linalg.norm(centres[j][:, None, :, :] - centres[i][:, :, None, :], axis=-1)
    gap = np.nanmin(d.reshape(len(i), -1), axis=1) - (radius[i] + radius[j])
    keep = gap < gap_max_m
    i, j, gap = i[keep], j[keep], gap[keep]
    rel_v = vel[j] - vel[i]
    diff = np.abs(np.angle(np.exp(1j * (heading[j] - heading[i]))))
    speed = np.hypot(vel[:, 0], vel[:, 1])
    rel_p = pos[j] - pos[i]
    lateral = np.abs(-np.sin(heading[i]) * rel_p[:, 0] + np.cos(heading[i]) * rel_p[:, 1])
    width = frame["width"].to_numpy()
    return pd.DataFrame(
        {
            "id_1": ids[i], "id_2": ids[j], "gap": gap,
            "lateral_offset": lateral, "corridor": (width[i] + width[j]) / 2,
            "rel_speed": np.hypot(rel_v[:, 0], rel_v[:, 1]), "heading_diff_deg": np.degrees(diff),
            "speed_1": speed[i], "speed_2": speed[j],
            "x": (pos[i, 0] + pos[j, 0]) / 2, "y": (pos[i, 1] + pos[j, 1]) / 2,
        }
    )


def recording_pairs_gap(traj: pd.DataFrame, cfg: ConflictConfig, gap_max_m: float = 1.0) -> pd.DataFrame:
    """Run :func:`frame_pairs_gap` on every frame of one recording."""
    agents = prepare_agents(traj, cfg)
    rows = []
    for frame_no, frame in agents.groupby("frame", sort=True):
        pairs = frame_pairs_gap(frame, gap_max_m)
        if len(pairs):
            pairs.insert(0, "frame", frame_no)
            rows.append(pairs)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def closest_approach(agents: pd.DataFrame, id_1: int, id_2: int, start_frame: int, n_frames: int) -> dict:
    """Actual closest approach of two road users from ``start_frame`` over ``n_frames`` frames.

    ``agents`` comes from :func:`prepare_agents`. Returns the smallest gap between
    footprints (m), its frame, and the sideways offset between the centres at that
    frame, measured across the heading of road user 1 (m).
    """
    frames = range(start_frame, start_frame + n_frames + 1)
    a = agents[(agents["id"] == id_1) & agents["frame"].isin(frames)].set_index("frame")
    b = agents[(agents["id"] == id_2) & agents["frame"].isin(frames)].set_index("frame")
    common = a.index.intersection(b.index)
    best = {"actual_min_gap": np.inf, "closest_frame": np.nan, "closest_lateral_offset": np.nan}
    for f in common:
        both = pd.DataFrame([a.loc[f], b.loc[f]])
        centres, radius = footprint_centres(both)
        d = np.linalg.norm(centres[1][:, None, :] - centres[0][None, :, :], axis=-1)
        gap = np.nanmin(d) - radius.sum()
        if gap < best["actual_min_gap"]:
            rel = both[["cx_m", "cy_m"]].to_numpy()[1] - both[["cx_m", "cy_m"]].to_numpy()[0]
            h = both["heading"].to_numpy()[0]
            best = {"actual_min_gap": gap, "closest_frame": f,
                    "closest_lateral_offset": abs(-np.sin(h) * rel[0] + np.cos(h) * rel[1])}
    return best


def drop_passing(events: pd.DataFrame, agents: pd.DataFrame, cfg: ConflictConfig,
                 horizon_s: float = 3.0, fps: float = 10.0) -> pd.DataFrame:
    """Remove events in which the two road users only passed each other in neighbouring lanes.

    For every event the actual closest approach after the onset is found
    (:func:`closest_approach`). Road users moving in the same or opposite
    direction that are side by side at that moment with a sideways offset
    larger than half the sum of their widths were in different lanes: with
    slightly noisy headings constant-velocity TTC reports them as a conflict,
    but they never shared a path. Crossing movements are kept.
    Adds actual_min_gap, closest_frame and closest_lateral_offset to the events.
    """
    if events.empty:
        return events
    width = agents.groupby("id")["width"].first()
    extra = pd.DataFrame([
        closest_approach(agents, r.id_1, r.id_2, int(r.onset_frame), int(horizon_s * fps))
        for r in events.itertuples()
    ], index=events.index)
    out = pd.concat([events, extra], axis=1)
    corridor = (out["id_1"].map(width) + out["id_2"].map(width)) / 2
    passing = (out["conflict_type"] != "crossing") & (out["closest_lateral_offset"] >= corridor)
    out = out[~passing].reset_index(drop=True)
    out.attrs["passing_removed"] = int(passing.sum())
    return out


def reference_events(traj: pd.DataFrame, cfg: ConflictConfig, recording: str = "") -> dict:
    """Full pipeline for one recording: footprints, pair TTC, artifacts, events.

    Returns a dict with ``events`` (all thresholds in ``cfg.ttc_thresholds_s``,
    after removing artifacts and neighbouring-lane passing), ``pairs`` (TTC per
    pair and frame), ``gaps`` (pairs closer than 1 m) and ``counts`` (how many
    events each filtering step removed, per threshold).
    """
    agents = prepare_agents(traj, cfg)
    ttc_rows, gap_rows = [], []
    for frame_no, frame in agents.groupby("frame", sort=True):
        ttc_pairs, gap_pairs = frame_pairs_ttc(frame, cfg), frame_pairs_gap(frame, 1.0)
        if len(ttc_pairs):
            ttc_pairs.insert(0, "frame", frame_no)
            ttc_rows.append(ttc_pairs)
        if len(gap_pairs):
            gap_pairs.insert(0, "frame", frame_no)
            gap_rows.append(gap_pairs)
    pairs = pd.concat(ttc_rows, ignore_index=True) if ttc_rows else pd.DataFrame()
    gaps = pd.concat(gap_rows, ignore_index=True) if gap_rows else pd.DataFrame()
    artifacts = find_artifact_pairs(gaps, cfg) if len(gaps) else pd.DataFrame(columns=["id_1", "id_2"])

    types = traj.drop_duplicates("id").set_index("id")["type"]
    all_events, counts = [], []
    for threshold in cfg.ttc_thresholds_s:
        raw = extract_events(pairs, threshold, cfg)
        no_artifacts = extract_events(pairs, threshold, cfg, artifact_pairs=artifacts)
        events = drop_passing(no_artifacts, agents, cfg)
        counts.append({"recording": recording, "threshold_s": threshold, "raw": len(raw),
                       "after_artifacts": len(no_artifacts), "after_passing": len(events)})
        if events.empty:
            continue
        events.insert(0, "recording", recording)
        events["type_1"], events["type_2"] = events["id_1"].map(types), events["id_2"].map(types)
        events["category"] = [pair_category(a, b) for a, b in zip(events["type_1"], events["type_2"])]
        all_events.append(events)
    return {
        "events": pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame(),
        "pairs": pairs, "gaps": gaps, "artifact_pairs": len(artifacts),
        "counts": pd.DataFrame(counts),
    }
