"""v0 correctness: determinism, world-model sanity, and a golden KPI run.

Runs against the committed CI fixture so it needs no raw data. The golden run is
the regression guard the whole comparison rests on -- it is what made two
invasive performance refactors (matrix indices throughout the hot path, and
streaming the request heap) provably behaviour-preserving rather than merely
claimed to be.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import BALANCED_FLEET
from fleetsim import config
from fleetsim.policy.greedy import GreedyNearest
from fleetsim.sim.metrics import StreamingHistogram


# --- world model -----------------------------------------------------------

def test_matrix_diagonal_is_nonzero(world):
    """Same-zone trips are 3.6% of demand and still take time to drive. A zero
    diagonal would silently collapse wait times in the busiest zones."""
    Z = world.n_zones
    diag = world.seconds[np.arange(Z), np.arange(Z), :]
    assert diag.min() >= config.MIN_TRIP_SECONDS


def test_matrix_has_no_missing_or_absurd_values(world):
    assert np.isfinite(world.seconds).all()
    assert np.isfinite(world.miles).all()
    assert world.seconds.min() >= config.MIN_TRIP_SECONDS
    assert world.seconds.max() <= config.MAX_TRIP_SECONDS
    assert world.miles.min() > 0


def test_matrix_is_not_symmetric(world):
    """One-way streets and directional traffic are real; forcing symmetry would
    discard information the data actually contains."""
    assert not np.allclose(world.miles, world.miles.T)


# --- metrics ---------------------------------------------------------------

def test_histogram_percentiles_track_numpy():
    rng = np.random.default_rng(0)
    values = rng.gamma(2.0, 180.0, size=50_000)
    h = StreamingHistogram(bin_width=5.0, max_value=7200.0)
    for v in values:
        h.add(v)
    assert h.count == len(values)
    assert h.mean == pytest.approx(values.mean(), rel=1e-9)
    for q in (0.5, 0.9, 0.99):
        assert h.percentile(q) == pytest.approx(np.quantile(values, q), abs=10.0)


# --- engine ----------------------------------------------------------------

# Everything a run produces except wall-clock timings, which are not the
# simulator's output and vary by machine.
TIMING_KEYS = {"runtime_s", "solve_ms_mean", "solve_ms_max"}


def _deterministic(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in TIMING_KEYS}


def test_run_is_deterministic(peak, sim):
    """Equal-timestamp events must break ties on the sequence counter. Without
    it heapq falls through to comparing payloads and reorders between runs."""
    a, _ = sim(peak, GreedyNearest(), BALANCED_FLEET, fresh=True)
    b, _ = sim(peak, GreedyNearest(), BALANCED_FLEET, fresh=True)
    assert _deterministic(a) == _deterministic(b)


def test_seed_changes_placement_but_not_much_else(peak, sim):
    a, _ = sim(peak, GreedyNearest(), BALANCED_FLEET, seed=1)
    b, _ = sim(peak, GreedyNearest(), BALANCED_FLEET, seed=2)
    assert _deterministic(a) != _deterministic(b)
    assert a["wait_all_p50_min"] == pytest.approx(b["wait_all_p50_min"], abs=1.5)


def test_every_counted_request_resolves(peak, sim):
    """served + unserved must equal requests, or configurations with different
    fleet sizes are being compared on different denominators."""
    s, _ = sim(peak, GreedyNearest(), BALANCED_FLEET)
    assert s["served"] + s["unserved"] == s["requests"]


def test_larger_fleet_is_monotonically_better(peak, sim):
    small, _ = sim(peak, GreedyNearest(), 1500)
    large, _ = sim(peak, GreedyNearest(), 4000)
    assert large["unserved_pct"] <= small["unserved_pct"]
    assert large["wait_all_p50_min"] <= small["wait_all_p50_min"]
    assert large["utilization_pct"] <= small["utilization_pct"]


def test_golden_run_kpis(peak, sim):
    """Fixed-seed golden run. Tolerances are tight: this exists to catch
    unintended behaviour changes, not to accommodate them."""
    s, _ = sim(peak, GreedyNearest(), BALANCED_FLEET)
    assert s["requests"] == GOLDEN["requests"]
    assert s["served"] == GOLDEN["served"]
    for k, v in GOLDEN.items():
        if isinstance(v, float):
            assert s[k] == pytest.approx(v, abs=0.02), k


# Measured against the committed fixture at BALANCED_FLEET. Any change here is
# a behaviour change and should be explained, not re-baselined casually.
GOLDEN = {
    "requests": 11_114,
    "served": 10_906,
    "unserved_pct": 1.87,
    "wait_all_p50_min": 10.46,
    "wait_all_p90_min": 19.46,
    "wait_all_p99_min": 31.21,
    "deadhead_mi_per_trip": 1.402,
    # Was 51.00. Fleet exposure used to run to end_time while revenue only
    # counts requests before count_until (end_time - 15 min), so utilisation was
    # understated by 1.75 h / 2 h on this 3-hour fixture: 51.00 * 2 / 1.75 = 58.29.
    # On a full day the same bias is 22.75 h / 23 h, about 1.1%.
    "utilization_pct": 58.29,
}
