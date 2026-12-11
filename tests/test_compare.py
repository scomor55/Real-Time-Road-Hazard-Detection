"""Selection rule (scripts/compare_experiments.py) on cases with a known answer."""

import numpy as np

from scripts.compare_experiments import compare


def _blocks(n_blocks=20, per_block=50):
    return np.repeat([f"rec#{k}" for k in range(n_blocks)], per_block)


def test_clear_improvement_is_recognised():
    rng = np.random.default_rng(0)
    clusters = _blocks()
    base = rng.uniform(0.5, 1.5, len(clusters))
    ref = np.stack([base + s for s in (0.000, 0.002, -0.002)])
    cand = np.stack([base - 0.05 + s for s in (0.000, 0.001, -0.001)])
    out = compare(cand, ref, clusters, n_boot=500)
    assert out["verdict"] == "better"
    assert out["diff_m"] < -0.04 and out["diff_high_block"] < 0


def test_difference_below_twice_the_larger_spread_is_not_recognised():
    rng = np.random.default_rng(1)
    clusters = _blocks()
    base = rng.uniform(0.5, 1.5, len(clusters))
    ref = np.stack([base + s for s in (0.00, 0.02, -0.02)])        # spread 0.02 -> threshold 0.04
    cand = np.stack([base - 0.03 + s for s in (0.0, 0.0005, -0.0005)])  # tiny spread, 0.03 better everywhere
    out = compare(cand, ref, clusters, n_boot=500)
    assert out["two_max_sd_m"] > abs(out["diff_m"])
    assert out["verdict"] == "not recognised"


def test_interval_containing_zero_is_not_recognised():
    rng = np.random.default_rng(2)
    clusters = _blocks()
    base = rng.uniform(0.5, 1.5, len(clusters))
    noise = np.repeat(rng.normal(0, 0.2, 20), 50)                    # block-level noise, mean difference ~0
    ref = np.stack([base] * 3)
    cand = np.stack([base + noise + 0.001 * k for k in range(3)])
    out = compare(cand, ref, clusters, n_boot=500)
    assert out["diff_low_block"] < 0 < out["diff_high_block"]
    assert out["verdict"] == "not recognised"


def test_physics_reference_has_no_spread():
    clusters = _blocks(5, 10)
    ref = np.ones((1, len(clusters)))
    cand = np.stack([np.full(len(clusters), 0.8 + s) for s in (0.0, 0.001, -0.001)])
    out = compare(cand, ref, clusters, n_boot=200)
    assert out["reference_sd_m"] == 0.0 and out["verdict"] == "better"
