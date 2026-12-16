"""Policy 3, and the regime trap that makes it look like it does nothing."""

from __future__ import annotations

import pytest

from conftest import CONTESTED_FLEET, LOOSE_FLEET
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.repositioning import BatchedWithRepositioning
from fleetsim.sim.metrics import StreamingHistogram
from fleetsim.world import forecast as F

# Wait percentiles come from a 5-second histogram, so one run's median can only
# move in steps of 1/12 minute, and a single seed lands it one bin either side
# of a tie. Comparisons of one run's median are made to within one bin; the
# 5-seed check (scripts/19_seed_intervals.py) is what tests the claim properly.
ONE_BIN_MIN = StreamingHistogram().bin_width / 60 + 1e-9


def test_repositioning_moves_vehicles_and_they_cost_empty_miles(peak, sim, forecasts):
    """Structural, and a guard on the reachability cap.

    Every reposition is an empty mile, so the bill must appear -- reporting
    pickup deadhead alone would show it as free. The `repositions > 0` assertion
    is the one that matters: with the cap at 600 s this was zero across every
    fleet size, because at midday only 5.5% of zone pairs are reachable within
    ten minutes. The policy was not declining to move, it had nowhere to go.
    """
    base, _ = sim(peak, BatchedAssignment(30, 0.0), LOOSE_FLEET)
    repo, _ = sim(peak, BatchedWithRepositioning(forecasts, 30, 0.0), LOOSE_FLEET)
    assert repo["repositions"] > 0
    assert repo["reposition_miles"] > 0
    assert repo["empty_mi_per_trip"] > base["empty_mi_per_trip"]


def test_repositioning_is_inert_without_idle_vehicles(peak, sim, forecasts):
    """The regime trap, sibling to the lambda one.

    Where supply is tight, vehicles are reassigned within a tick of freeing up,
    so there is no misplaced idle capacity to correct. At fleet 3000 over a full
    day the median idle count is 71 vehicles fleet-wide. Evaluating repositioning
    there measures the regime, not the policy.
    """
    base, _ = sim(peak, BatchedAssignment(30, 0.0), CONTESTED_FLEET)
    repo, _ = sim(peak, BatchedWithRepositioning(forecasts, 30, 0.0), CONTESTED_FLEET)
    assert base["unserved_pct"] > 5.0, "regime is not tight; test is void"
    assert repo["repositions"] == 0
    assert repo["wait_all_p50_min"] == base["wait_all_p50_min"]


def test_historical_forecast_level_bias_is_cancelled(peak, sim, forecasts):
    """The historical mean over-predicts this day's volume by 18%. Targets are
    proportional shares of the idle fleet, so a pure level error cancels."""
    scaled = F.BinnedForecast(
        forecasts.name, forecasts.counts * 3.0, forecasts.bin_seconds
    )
    a, _ = sim(peak, BatchedWithRepositioning(forecasts, 30, 0.0), LOOSE_FLEET)
    b, _ = sim(peak, BatchedWithRepositioning(scaled, 30, 0.0), LOOSE_FLEET)
    assert a["repositions"] == b["repositions"]
    assert a["wait_all_p50_min"] == b["wait_all_p50_min"]


def test_move_cap_keeps_the_largest_imbalances():
    """Regression guard: when there are more surplus vehicles than max_moves,
    the moves kept must come from the zone with the largest surplus.

    The move list used to be built in zone-index order, so the cap silently
    kept low-index zones. Here the big surplus sits in the highest-index zone,
    which is exactly the case that ordering got wrong.
    """
    import numpy as np
    from types import SimpleNamespace

    from fleetsim.sim.fleet import FleetState

    Z = 4
    world = SimpleNamespace(n_zones=Z, seconds=np.full((Z, Z, 24), 60.0))
    demand = np.array([0.0, 1.0, 0.0, 0.0])  # all demand in zone 1
    forecast = SimpleNamespace(name="stub", expected=lambda t, h: demand)

    # zone 0: surplus 3, zone 3: surplus 10, zone 1: deficit 13
    zones = np.array([0] * 3 + [3] * 10)
    fleet = FleetState(len(zones), np.arange(Z), zones)

    policy = BatchedWithRepositioning(forecast, 30, 0.0, max_moves=3, min_idle=1)
    moves = policy._reposition(0.0, fleet, world, committed=set())

    assert len(moves) == 3
    assert {int(fleet.zone[m.vehicle]) for m in moves} == {3}
    assert {m.target_zone for m in moves} == {1}


@pytest.mark.slow
def test_repositioning_costs_more_empty_miles_than_it_saves(full_day, sim, real_forecast):
    """The headline negative result. Repositioning cuts *pickup* deadhead but
    adds more repositioning mileage than it saves, so total empty miles rise:
    about 13.6% more empty miles per 1% of wait removed (5-seed mean)."""
    base, _ = sim(full_day, BatchedAssignment(30, 0.0), 5000)
    repo, _ = sim(full_day, BatchedWithRepositioning(real_forecast, 30, 0.0), 5000)
    assert repo["deadhead_mi_per_trip"] < base["deadhead_mi_per_trip"]
    assert repo["empty_mi_per_trip"] > base["empty_mi_per_trip"]
    assert repo["wait_all_p50_min"] < base["wait_all_p50_min"]


@pytest.mark.slow
def test_oracle_forecast_does_not_beat_the_dumb_one(full_day, sim, real_forecast):
    """The bracket that makes the negative result interpretable.

    A forecast with perfect knowledge of the day performs the same as a
    historical mean, so forecast quality is not what limits repositioning --
    the null result is about the geography, not the prediction. This cannot be
    concluded from the dumb run alone.

    Over five seeds the oracle's median wait is 1% *worse* than the historical
    mean's, so the assertion is one-sided: perfect foresight must not help by
    more than one histogram bin.
    """
    orc = F.oracle(full_day.requests, full_day.world.zone_ids)
    h, _ = sim(full_day, BatchedWithRepositioning(real_forecast, 30, 0.0), 5000)
    o, _ = sim(full_day, BatchedWithRepositioning(orc, 30, 0.0), 5000)
    assert o["wait_all_p50_min"] >= h["wait_all_p50_min"] - ONE_BIN_MIN


@pytest.mark.slow
def test_forecast_horizon_does_not_matter(full_day, sim, real_forecast):
    """Corollary of the oracle result: if knowing the future exactly does not
    help, neither does looking further into it."""
    short, _ = sim(full_day, BatchedWithRepositioning(real_forecast, 30, 0.0,
                                                     horizon_s=300.0), 5000)
    long_, _ = sim(full_day, BatchedWithRepositioning(real_forecast, 30, 0.0,
                                                     horizon_s=3600.0), 5000)
    assert short["wait_all_p50_min"] == pytest.approx(
        long_["wait_all_p50_min"], abs=ONE_BIN_MIN
    )
