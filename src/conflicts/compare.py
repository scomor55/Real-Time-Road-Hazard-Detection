"""Comparison of our conflict events with the conflicts annotated in FLUID."""

from __future__ import annotations

import pandas as pd


def _key(recording: str, a: int, b: int) -> tuple:
    return recording, min(a, b), max(a, b)


def match_annotations(events: pd.DataFrame, annotations: pd.DataFrame, window_frames: int = 30) -> tuple[pd.DataFrame, pd.Series]:
    """Match FLUID conflicts to our events.

    A FLUID conflict (recording, frame, id_1, id_2) is matched when we have an
    event for the same pair whose frames, widened by ``window_frames`` on both
    sides, contain the annotated frame.

    ``events`` comes from :func:`src.conflicts.ttc.reference_events`;
    ``annotations`` from :func:`src.data.fluid.load_conflicts`.
    Returns the annotations with a ``matched`` column, and for every event
    whether it appears among the annotations.
    """
    spans: dict[tuple, list[tuple[int, int]]] = {}
    for e in events.itertuples():
        spans.setdefault(_key(e.recording, e.id_1, e.id_2), []).append((e.onset_frame, e.end_frame))
    annotated: dict[tuple, list[int]] = {}
    for a in annotations.itertuples():
        annotated.setdefault(_key(a.recording, a.id_1, a.id_2), []).append(a.frame)

    matched = [
        any(start - window_frames <= a.frame <= end + window_frames
            for start, end in spans.get(_key(a.recording, a.id_1, a.id_2), []))
        for a in annotations.itertuples()
    ]
    in_annotations = pd.Series(
        [any(e.onset_frame - window_frames <= f <= e.end_frame + window_frames
             for f in annotated.get(_key(e.recording, e.id_1, e.id_2), []))
         for e in events.itertuples()],
        index=events.index,
    )
    return annotations.assign(matched=matched), in_annotations


def explain_unmatched(annotations: pd.DataFrame, pairs: pd.DataFrame, gaps: pd.DataFrame,
                      threshold_s: float, artifact_overlap_m: float = 0.3, window_frames: int = 30,
                      track_spans: pd.DataFrame | None = None, edge_frames: int = 10) -> pd.Series:
    """Reason why each unmatched FLUID conflict is not among our events.

    ``pairs`` and ``gaps`` are the concatenated outputs of
    :func:`src.conflicts.ttc.reference_events` with a ``recording`` column.
    ``track_spans`` (recording, id, first_frame, last_frame), if given, marks
    conflicts annotated within ``edge_frames`` of the start or end of a track,
    where our pipeline drops the frames (box cut by the image border).
    """
    near_edge = set()
    if track_spans is not None:
        spans = track_spans.set_index(["recording", "id"])
        for a in annotations.itertuples():
            for rid in (a.id_1, a.id_2):
                if (a.recording, rid) in spans.index:
                    first, last = spans.loc[(a.recording, rid), ["first_frame", "last_frame"]]
                    if a.frame < first + edge_frames or a.frame > last - edge_frames:
                        near_edge.add(a.Index)
    artifacts = {_key(r.recording, r.id_1, r.id_2) for r in gaps[gaps["gap"] < -artifact_overlap_m].itertuples()}
    reasons = {}
    for a in annotations[~annotations["matched"]].itertuples():
        near = pairs[
            (pairs["recording"] == a.recording)
            & pairs["id_1"].isin([a.id_1, a.id_2]) & pairs["id_2"].isin([a.id_1, a.id_2])
            & pairs["frame"].between(a.frame - window_frames, a.frame + window_frames)
            & ~pairs["overlap"]
        ]
        if _key(a.recording, a.id_1, a.id_2) in artifacts:
            reasons[a.Index] = "tracking error: footprints overlap"
        elif a.Index in near_edge:
            reasons[a.Index] = "at the start or end of a track (box cut by the image border)"
        elif near.empty:
            reasons[a.Index] = "no approach: TTC > 3 s or relative speed < 1 m/s"
        elif near["ttc"].min() >= threshold_s:
            reasons[a.Index] = f"our TTC >= {threshold_s:g} s"
        else:
            reasons[a.Index] = "passing in neighbouring lanes, or shorter than 2 frames"
    return pd.Series(reasons, name="reason")
