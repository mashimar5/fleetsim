"""Layer 7: the experiment harness.

One simulation run is a single data point. The deliverable is the sweep -- the
frontier is a few hundred runs plotted against each other, and nothing below
this layer produces a result worth showing anyone.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.sim.engine import Simulator, requests_from_frame
from fleetsim.sim.fleet import FleetState
from fleetsim.sim.metrics import Metrics
from fleetsim.world.travel_time import TravelTimeMatrix


@dataclass
class Scenario:
    """Everything held constant across a sweep. Policies are compared on
    byte-identical inputs or the comparison means nothing."""

    requests: list
    world: TravelTimeMatrix
    pickup_counts: np.ndarray
    day: object
    end_time: float = config.SIM_END_SECONDS
    start_time: float = 0.0
    label: str = "full-day"

    @classmethod
    def load(cls, day=None, hours: float | None = None,
             start_hour: float = 0.0) -> "Scenario":
        """A window of one day's demand.

        `start_hour` matters more than it looks. Truncating from midnight lands
        in the demand trough, where supply is loose and both lambda and the
        charging urgency term are provably inert -- a short scenario taken from
        there tests nothing about either policy. Windows meant to be contested
        should start at a peak.
        """
        df = load_slice()
        world = TravelTimeMatrix.load()
        if day is None:
            day = sorted(df.loc[df["split"] == "holdout", "date"].unique())[0]
        requests = requests_from_frame(df, day, world)

        start = start_hour * 3600.0
        end = config.SIM_END_SECONDS if hours is None else start + hours * 3600.0
        if start or hours is not None:
            # Request id is the index into this list, so a filtered window must
            # be renumbered. Taking a prefix from midnight happened to preserve
            # that; any other window does not.
            requests = [
                replace(r, id=i)
                for i, r in enumerate(
                    r for r in requests if start <= r.request_time < end
                )
            ]
        label = (
            "full-day" if not start and hours is None
            else f"{start_hour:g}h+{hours:g}h"
        )
        counts = df[df["split"] == "train"]["PULocationID"].value_counts()
        pickup_counts = np.array([counts.get(int(z), 1) for z in world.zone_ids])
        return cls(requests, world, pickup_counts, day, end, start, label)

    def observed_wait(self) -> pd.Series:
        df = load_slice()
        m = (df["date"] == self.day) & df["has_observed_wait"]
        return df.loc[m, "wait_seconds"] / 60


def run(scenario: Scenario, policy, fleet_size: int, seed: int = config.SIM_SEED,
        charging=None, soc_range: tuple[float, float] | None = None,
        placement: str = "demand") -> dict:
    # A fleet that starts uniformly full spends the first simulated day with
    # charging inactive, measuring the initial condition rather than the policy.
    # "uniform" spreads vehicles evenly across zones instead of in proportion to
    # demand. In a city this skewed that is an immediately, badly misplaced
    # fleet -- which is exactly the state repositioning exists to correct, and
    # the only way to exercise it inside a short window. Left to itself the
    # mismatch takes many hours to develop, so a demand-seeded three-hour run
    # orders zero moves.
    counts = (
        scenario.pickup_counts if placement == "demand"
        else np.ones_like(scenario.pickup_counts)
    )
    fleet = FleetState.seeded_by_demand(
        fleet_size, scenario.world.zone_ids, counts, seed,
        randomise_soc=charging is not None, soc_range=soc_range,
    )
    if charging is not None:
        charging.reset()
    metrics = Metrics(
        warmup_until=scenario.start_time + config.WARMUP_SECONDS,
        count_until=scenario.end_time - config.ABANDON_AFTER_SECONDS,
        abandon_after_s=config.ABANDON_AFTER_SECONDS,
    )
    sim = Simulator(
        scenario.requests, fleet, scenario.world, policy, metrics,
        config.ABANDON_AFTER_SECONDS, charging=charging,
    )
    t0 = time.perf_counter()
    sim.run(scenario.end_time)
    runtime = time.perf_counter() - t0

    row = metrics.summary() | {
        "policy": policy.name,
        "scenario": scenario.label,
        "placement": placement,
        "fleet": fleet_size,
        "seed": seed,
        "events": sim.events_processed,
        # Heap high-water mark. Deterministic, hardware-independent, and the
        # counter that makes an O(n) memory regression visible: pre-loading two
        # entries per request put this at 2.8M for an 8-day run.
        "max_heap": sim.max_heap_size,
        "runtime_s": runtime,
    }
    # Batched policies carry the numbers the latency budget needs.
    for attr, key in (("window_s", "window_s"), ("lam", "lam"),
                      ("solve_count", "solves")):
        if hasattr(policy, attr):
            row[key] = getattr(policy, attr)
    if getattr(policy, "shadow_samples", None):
        row["shadow_price_s"] = float(np.mean(policy.shadow_samples))
    if getattr(policy, "soc_at_charge", None):
        soc = np.array(policy.soc_at_charge)
        row["soc_at_charge_mean"] = float(soc.mean())
        row["soc_at_charge_p10"] = float(np.quantile(soc, 0.1))
        row["soc_at_charge_p90"] = float(np.quantile(soc, 0.9))
    if hasattr(policy, "max_problem_size"):
        row["max_requests_in_solve"] = policy.max_problem_size[0]
        row["max_vehicles_in_solve"] = policy.max_problem_size[1]
        if policy.solve_count:
            row["solve_ms_mean"] = (
                1000 * policy.solve_seconds_total / policy.solve_count
            )
            row["solve_ms_max"] = 1000 * policy.solve_seconds_max
            # The feasibility test for deployment: the worst solve must fit
            # inside the window it is solving for.
            row["solve_fits_window"] = (
                policy.solve_seconds_max < policy.window_s
            )
    return row


# -- seed variation ----------------------------------------------------------
#
# One run is one draw: the seed sets initial vehicle placement (and state of
# charge), and a simulation this sensitive to who is where at 08:00 lands a
# KPI one histogram bin either side depending on it. Comparisons between
# policies are therefore made on the same seeds and reported as paired
# differences with a confidence interval, which cancels most of that noise.

DEFAULT_SEEDS = (config.SIM_SEED, 1, 2, 3, 4)


def run_seeds(scenario: Scenario, make_policy, fleet_size: int,
              seeds=DEFAULT_SEEDS, **kw) -> pd.DataFrame:
    """One row per seed. `make_policy` builds a fresh policy for each run,
    because policies carry per-run state (tick counters, diagnostics)."""
    return pd.DataFrame(
        [run(scenario, make_policy(), fleet_size, seed=s, **kw) for s in seeds]
    )


def paired_ci(a: pd.DataFrame, b: pd.DataFrame, key: str,
              confidence: float = 0.95) -> dict:
    """Mean of each side and the mean paired difference b - a with a
    t-interval. Rows must be aligned by seed."""
    from scipy import stats

    if list(a["seed"]) != list(b["seed"]):
        raise ValueError("runs are not paired: seeds differ")
    d = b[key].to_numpy(float) - a[key].to_numpy(float)
    n = len(d)
    half = (
        stats.t.ppf(0.5 + confidence / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
        if n > 1 else float("nan")
    )
    return {
        "key": key,
        "a_mean": float(a[key].mean()),
        "b_mean": float(b[key].mean()),
        "diff": float(d.mean()),
        "ci_low": float(d.mean() - half),
        "ci_high": float(d.mean() + half),
        "n": n,
    }
