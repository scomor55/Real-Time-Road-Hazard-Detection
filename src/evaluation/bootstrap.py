"""Confidence intervals by bootstrapping road users.

Windows of the same road user overlap (6.5 of 7 s for neighbouring windows), so
they are not independent. Resampling single windows would give intervals that
are far too narrow. Instead whole road users (tracks) are resampled with
replacement, with all their windows (cluster bootstrap).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def window_ade(errors: np.ndarray, horizon_s: float = 3, fps: int = 10) -> np.ndarray:
    """ADE of every window up to ``horizon_s`` (N,)."""
    return errors[:, : int(horizon_s * fps)].mean(1)


def _resampled_sums(values: np.ndarray, clusters, n_boot: int, seed: int, chunk: int = 200):
    codes, _ = pd.factorize(np.asarray(clusters))
    k = codes.max() + 1
    sums = np.bincount(codes, weights=values, minlength=k)
    counts = np.bincount(codes, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    out_s, out_c = [], []
    for start in range(0, n_boot, chunk):
        w = rng.multinomial(k, np.full(k, 1 / k), size=min(chunk, n_boot - start)).astype(float)
        out_s.append(w @ sums)
        out_c.append(w @ counts)
    return np.concatenate(out_s), np.concatenate(out_c), sums.sum(), counts.sum()


def cluster_bootstrap(values: np.ndarray, clusters, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean of ``values`` over windows and its percentile interval, resampling whole clusters (road users)."""
    s, c, total, n = _resampled_sums(np.asarray(values, float), clusters, n_boot, seed)
    stats = s / c
    a = (1 - level) / 2
    return {"mean": total / n, "low": float(np.quantile(stats, a)), "high": float(np.quantile(stats, 1 - a)),
            "clusters": int(pd.Series(clusters).nunique()), "windows": int(n)}


def paired_difference(values_a: np.ndarray, values_b: np.ndarray, clusters, n_boot: int = 2000, seed: int = 0,
                      level: float = 0.95) -> dict:
    """Difference A - B on the same windows, with a road-user bootstrap interval.

    Also the relative difference (A - B) / B and the share of resamples in which
    A is not better than B (``share_a_not_better``; close to 0 means A is clearly better).
    """
    a_vals, b_vals = np.asarray(values_a, float), np.asarray(values_b, float)
    sa, c, ta, n = _resampled_sums(a_vals, clusters, n_boot, seed)
    sb, _, tb, _ = _resampled_sums(b_vals, clusters, n_boot, seed)   # same seed: same resamples
    diff, rel = (sa - sb) / c, (sa - sb) / sb
    q = (1 - level) / 2
    return {"mean_a": ta / n, "mean_b": tb / n, "diff": (ta - tb) / n,
            "diff_low": float(np.quantile(diff, q)), "diff_high": float(np.quantile(diff, 1 - q)),
            "relative": (ta - tb) / tb, "relative_low": float(np.quantile(rel, q)),
            "relative_high": float(np.quantile(rel, 1 - q)), "share_a_not_better": float((diff >= 0).mean()),
            "clusters": int(pd.Series(clusters).nunique()), "windows": int(n)}


def time_block_clusters(meta, block_s: float = 60.0) -> np.ndarray:
    """Cluster label per window: recording + block of ``block_s`` seconds of the moment "now".

    A coarser unit than the road user: road users in the same minute share the
    signal cycle and the traffic, and id switches split one vehicle into several
    tracks, so their errors are not independent either. Gives wider, more
    cautious intervals.
    """
    block = np.floor(meta["t"].to_numpy(float) / block_s).astype(int)
    return (meta["recording"].astype(str) + "#" + pd.Series(block, index=meta.index).astype(str)).to_numpy()
