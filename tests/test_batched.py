"""Policy 2, including the subtle failure that made lambda inert."""

from __future__ import annotations

import pytest

from conftest import BALANCED_FLEET, CONTESTED_FLEET, OVERSUPPLIED_FLEET
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.greedy import GreedyNearest


def test_batching_dominates_greedy_on_every_kpi(peak, sim):
    """Wait, deadhead and unserved all improve at once. If this fails, the
    headline claim is gone."""
    g, _ = sim(peak, GreedyNearest(), BALANCED_FLEET)
    b, _ = sim(peak, BatchedAssignment(30, 0.0), BALANCED_FLEET)
    assert b["wait_all_p50_min"] < g["wait_all_p50_min"]
    assert b["deadhead_mi_per_trip"] < g["deadhead_mi_per_trip"]
    assert b["unserved_pct"] < g["unserved_pct"]


def test_lambda_trades_wait_for_served_riders(peak, sim):
    """lam is a fairness dial, not a wait reducer: it rescues riders greedy
    starves, and the median rider pays for it."""
    lo, _ = sim(peak, BatchedAssignment(30, 0.0), CONTESTED_FLEET)
    hi, _ = sim(peak, BatchedAssignment(30, 1.0), CONTESTED_FLEET)
    assert hi["unserved_pct"] < lo["unserved_pct"]
    assert hi["wait_all_p50_min"] > lo["wait_all_p50_min"]


def test_lambda_is_inert_when_vehicles_outnumber_requests(peak, sim):
    """Regression guard for a real bug.

    cost[i][j] = eta - lam*elapsed[i] varies only by row. When every request
    can be matched, a per-row constant cannot change the optimal assignment, so
    lam is provably a no-op. That is correct -- fairness is moot when nobody is
    turned away -- but it silently invalidates any lambda sweep run in an
    oversupplied regime, which is how it was found: a sweep over midnight-to-6am
    produced byte-identical rows for every lam.
    """
    a, _ = sim(peak, BatchedAssignment(30, 0.0), OVERSUPPLIED_FLEET)
    b, _ = sim(peak, BatchedAssignment(30, 2.0), OVERSUPPLIED_FLEET)
    assert a["unserved_pct"] == 0.0, "regime is not oversupplied; test is void"
    assert a["wait_all_p50_min"] == b["wait_all_p50_min"]
    assert a["deadhead_mi_per_trip"] == b["deadhead_mi_per_trip"]


def _two_rider_world():
    """Two idle vehicles and two waiting riders. Rider A cannot be reached
    within the pickup cap by anyone; rider B is 300 s from v0 and 400 s from v1.
    Solving with A at its raw ETA pairs v0 with A (1210 + 400 < 300 + 5000),
    then the cap drops that pair -- so B gets the worse vehicle."""
    import numpy as np
    from types import SimpleNamespace

    from fleetsim.policy.base import Request
    from fleetsim.sim.fleet import FleetState

    sec = np.full((4, 4, 24), 9999.0)
    sec[0, 1], sec[0, 2] = 1210.0, 300.0   # v0 (zone 0) -> A (zone 1), B (zone 2)
    sec[3, 1], sec[3, 2] = 5000.0, 400.0   # v1 (zone 3)
    world = SimpleNamespace(seconds=sec)
    fleet = FleetState(2, np.arange(4), np.array([0, 3]))
    pending = {0: Request(0, 0.0, 1, 0), 1: Request(1, 0.0, 2, 0)}
    return world, fleet, pending


def test_unreachable_rider_does_not_take_a_vehicle_a_reachable_one_needed():
    """Regression guard: pairs beyond max_pickup_eta_s are priced out before
    the solve, not discarded after it."""
    world, fleet, pending = _two_rider_world()
    out = BatchedAssignment(30, 0.0, max_pickup_eta_s=1200).on_tick(
        0.0, pending, fleet, world
    )
    assert [(a.vehicle, a.request_id) for a in out] == [(0, 1)]


def test_priced_out_pairs_keep_lambda_a_row_constant():
    """Infeasible entries still carry the lam bonus, so lam remains a per-row
    constant and cannot change an assignment where every row is matched."""
    import numpy as np

    from fleetsim.policy.batched import pickup_cost

    eta = np.array([[100.0, 5000.0], [200.0, 300.0]])
    elapsed = np.array([60.0, 0.0])
    a = pickup_cost(eta, elapsed, 0.0, 1200.0)
    b = pickup_cost(eta, elapsed, 2.0, 1200.0)
    assert np.allclose(a - b, (2.0 * elapsed)[:, None])


def test_solve_fits_inside_its_window(peak, sim):
    """A window is only deployable if the solve finishes before the next one."""
    for w in (10, 60, 300):
        r, _ = sim(peak, BatchedAssignment(w, 0.0), BALANCED_FLEET)
        assert r["solve_fits_window"]
        assert r["solve_ms_max"] < 0.05 * w * 1000  # 20x headroom, not just 1x


def test_batched_is_deterministic(peak, sim):
    a, _ = sim(peak, BatchedAssignment(30, 0.25), BALANCED_FLEET, fresh=True)
    b, _ = sim(peak, BatchedAssignment(30, 0.25), BALANCED_FLEET, fresh=True)
    for k in ("wait_all_p50_min", "deadhead_mi_per_trip", "unserved_pct", "served"):
        assert a[k] == b[k]


@pytest.mark.slow
def test_batching_dominates_greedy_over_a_full_day(full_day, sim):
    """The README's headline table comes from this run."""
    g, _ = sim(full_day, GreedyNearest(), 3000)
    b, _ = sim(full_day, BatchedAssignment(30, 0.0), 3000)
    assert b["wait_all_p50_min"] < g["wait_all_p50_min"]
    assert b["deadhead_mi_per_trip"] < g["deadhead_mi_per_trip"]
    assert b["unserved_pct"] < g["unserved_pct"]


@pytest.mark.slow
def test_longer_window_monotonically_cuts_deadhead(full_day, sim):
    """The window's whole purpose: see more of the problem, match better."""
    dh = [
        sim(full_day, BatchedAssignment(w, 0.0), 3000)[0]["deadhead_mi_per_trip"]
        for w in (30, 120, 300)
    ]
    assert dh == sorted(dh, reverse=True)
