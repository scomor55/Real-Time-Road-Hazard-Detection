"""Checks on the final evaluation that do not need the data."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.run([sys.executable, "-m", "scripts.evaluate_final", *args], cwd=ROOT,
                          capture_output=True, text=True)


def test_chosen_must_be_measured():
    # a typo in --chosen would use up the single test run without the chosen model's comparisons
    r = run("--experiments", "gru", "--chosen", "gru_typo")
    assert r.returncode == 2
    assert "is not in --experiments" in r.stderr


def test_test_run_needs_a_chosen_model():
    r = run("--experiments", "gru", "--confirm-test")
    assert r.returncode == 2
    assert "--confirm-test needs --chosen" in r.stderr
