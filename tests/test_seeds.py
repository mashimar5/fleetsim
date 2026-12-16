"""The multi-seed helpers behind the README's confidence intervals."""

from __future__ import annotations

import pandas as pd
import pytest

from conftest import BALANCED_FLEET
from fleetsim.experiment import paired_ci, run_seeds
from fleetsim.policy.batched import BatchedAssignment


def test_paired_ci_is_a_t_interval_on_the_differences():
    a = pd.DataFrame({"seed": [1, 2, 3, 4], "x": [10.0, 12.0, 11.0, 13.0]})
    b = pd.DataFrame({"seed": [1, 2, 3, 4], "x": [9.0, 11.5, 9.5, 12.0]})
    r = paired_ci(a, b, "x")
    assert r["diff"] == pytest.approx(-1.0)
    # differences -1, -0.5, -1.5, -1: sd 0.408, t(0.975, 3) = 3.182
    half = 3.182446 * 0.408248 / 2
    assert r["ci_low"] == pytest.approx(-1.0 - half, abs=1e-4)
    assert r["ci_high"] == pytest.approx(-1.0 + half, abs=1e-4)


def test_paired_ci_refuses_unpaired_runs():
    a = pd.DataFrame({"seed": [1, 2], "x": [1.0, 2.0]})
    b = pd.DataFrame({"seed": [2, 1], "x": [1.0, 2.0]})
    with pytest.raises(ValueError):
        paired_ci(a, b, "x")


def test_run_seeds_gives_one_independent_run_per_seed(peak):
    r = run_seeds(peak, lambda: BatchedAssignment(30, 0.0), BALANCED_FLEET, seeds=(1, 2))
    assert list(r["seed"]) == [1, 2]
    # different placements, so the runs genuinely differ
    assert r["served"].nunique() == 2
