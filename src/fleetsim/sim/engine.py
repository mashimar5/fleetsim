"""Layer 4: the discrete-event engine.

Pop the earliest event, advance the clock to it, apply its consequences, repeat.
The engine makes no dispatch decisions -- it only advances time. Every choice is
delegated to the policy, which is the entire reason four policies can be run
over byte-identical inputs and the difference attributed to the policy.

Heap entries are (time, seq, kind, a, b) with primitives only. The seq counter
is load-bearing: without it, equal-timestamp events fall through to comparing
payloads, which either raises or silently reorders between runs and makes the
fixed-seed golden run flake.
"""

from __future__ import annotations

import itertools
from heapq import heappop, heappush

import numpy as np

from fleetsim import config
from fleetsim.policy.base import Assignment, Request, TaskKind
from fleetsim.sim.fleet import FleetState, Status
from fleetsim.sim.metrics import Metrics
from fleetsim.world.travel_time import TravelTimeMatrix

EV_REQUEST = 0
EV_PICKUP = 1
EV_DROPOFF = 2
EV_ABANDON = 3
EV_TICK = 4
EV_REPOSITION_ARRIVAL = 5
EV_CHARGE_ARRIVAL = 6
EV_CHARGE_COMPLETE = 7


class Simulator:
    def __init__(
        self,
        requests: list[Request],
        fleet: FleetState,
        world: TravelTimeMatrix,
        policy,
        metrics: Metrics,
        abandon_after_s: float,
        charging=None,
    ):
        self.charging = charging
        self.requests = requests
        self.fleet = fleet
        self.world = world
        self.policy = policy
        self.metrics = metrics
        self.abandon_after_s = abandon_after_s

        self.pending: dict[int, Request] = {}
        self._leg: dict[int, tuple[float, float]] = {}  # vehicle -> deadhead (mi, s)
        self._charge_site: dict[int, int] = {}
        self._charge_leg: dict[int, tuple[float, float]] = {}
        self._heap: list[tuple] = []
        self._seq = itertools.count()
        self.now = 0.0
        self.events_processed = 0
        self.max_heap_size = 0

    # -- heap ---------------------------------------------------------------

    def _push(self, t: float, kind: int, a: int = -1, b: int = -1) -> None:
        heappush(self._heap, (t, next(self._seq), kind, a, b))
        if len(self._heap) > self.max_heap_size:
            self.max_heap_size = len(self._heap)

    # -- assignment ---------------------------------------------------------

    def _apply(self, assignments: list[Assignment]) -> None:
        for asg in assignments:
            if asg.kind is TaskKind.CHARGE:
                v = asg.vehicle
                if self.fleet.status[v] != Status.IDLE or self.charging is None:
                    continue
                site = self.charging.site_of_zone(asg.target_zone)
                if site < 0 or self.charging.occupied[site] >= self.charging.capacity[site]:
                    continue
                from_zone = int(self.fleet.zone[v])
                hour = int(self.now // 3600) % 24
                secs = self.world.travel_s(from_zone, asg.target_zone, hour)
                miles = self.world.dist_mi(from_zone, asg.target_zone)
                self.charging.occupy(site)
                self.fleet.consume(v, miles)
                self.fleet.begin_charge(v, asg.target_zone, self.now + secs)
                self._charge_site[v] = site
                self._charge_leg[v] = (miles, secs)
                self._push(self.now + secs, EV_CHARGE_ARRIVAL, v, site)
                continue

            if asg.kind is TaskKind.REPOSITION:
                v = asg.vehicle
                if self.fleet.status[v] != Status.IDLE:
                    continue
                from_zone = int(self.fleet.zone[v])
                if from_zone == asg.target_zone:
                    continue
                hour = int(self.now // 3600) % 24
                secs = self.world.travel_s(from_zone, asg.target_zone, hour)
                self.metrics.record_reposition(
                    self.now, self.world.dist_mi(from_zone, asg.target_zone), secs
                )
                self.fleet.consume(v, self.world.dist_mi(from_zone, asg.target_zone))
                self.fleet.begin_reposition(v, asg.target_zone, self.now + secs)
                self._push(self.now + secs, EV_REPOSITION_ARRIVAL, v)
                continue
            if asg.kind is not TaskKind.TRIP:
                raise NotImplementedError(f"task {asg.kind!r} not supported")
            req = self.pending.get(asg.request_id)
            if req is None:
                continue  # already served or abandoned
            v = asg.vehicle
            if self.fleet.status[v] != Status.IDLE:
                continue  # stale assignment; the policy saw an older state

            from_zone = int(self.fleet.zone[v])
            hour = int(self.now // 3600) % 24
            deadhead_s = self.world.travel_s(from_zone, req.origin, hour)
            deadhead_mi = self.world.dist_mi(from_zone, req.origin)

            # A vehicle is only committed to a trip it can actually complete.
            # The policy pre-filters on a flat reserve; this is the exact check.
            if self.charging is not None:
                needed = deadhead_mi + self.world.dist_mi(req.origin, req.dest)
                if self.fleet.range_mi[v] < needed:
                    continue  # stays idle and unusable until it charges

            del self.pending[asg.request_id]
            self._leg[v] = (deadhead_mi, deadhead_s)
            self.fleet.dispatch(v, req.id, req.origin, self.now + deadhead_s)
            self._push(self.now + deadhead_s, EV_PICKUP, v, req.id)

    # -- main loop ----------------------------------------------------------

    def run(self, end_time: float) -> Metrics:
        # Requests are NOT pre-loaded onto the heap. Doing so cost two entries
        # per request from t=0 -- about 260 bytes each, linear in run length,
        # ~1.2 GB for a 30-day run before a single event is processed. The
        # request stream is already sorted, so it is merged with the heap by a
        # pointer instead, and a request's abandon event is scheduled only when
        # it actually arrives. Heap size becomes O(in-flight), not O(total).
        next_request = 0
        n_requests = len(self.requests)

        if self.policy.tick_interval:
            t = self.requests[0].request_time if self.requests else 0.0
            while t <= end_time:
                self._push(t, EV_TICK)
                t += self.policy.tick_interval

        # The heap is drained rather than truncated at end_time. Cutting it off
        # would leave trips that were dispatched before midnight but land after
        # it neither served nor abandoned, making the denominator depend on
        # fleet size. The measurement window is controlled by the metrics'
        # warm-up and cooldown, not by where the loop stops.
        while self._heap or next_request < n_requests:
            # Request arrivals win timestamp ties with heap events, matching the
            # ordering when they were pre-loaded ahead of everything else.
            if next_request < n_requests and (
                not self._heap
                or self.requests[next_request].request_time <= self._heap[0][0]
            ):
                req = self.requests[next_request]
                next_request += 1
                self.now = t = req.request_time
                self.events_processed += 1
                self.pending[req.id] = req
                self._push(t + self.abandon_after_s, EV_ABANDON, req.id)
                self._apply(
                    self.policy.on_request(
                        t, req, self.pending, self.fleet, self.world
                    )
                )
                continue

            t, _, kind, a, b = heappop(self._heap)
            self.now = t
            self.events_processed += 1

            if kind == EV_ABANDON:
                req = self.pending.pop(a, None)
                if req is not None:
                    self.metrics.record_abandon(req.request_time)

            elif kind == EV_PICKUP:
                req = self.requests[b]
                deadhead_mi, deadhead_s = self._leg.pop(a, (0.0, 0.0))
                self.fleet.consume(a, deadhead_mi)
                self.metrics.record_pickup(
                    req.request_time, t - req.request_time, deadhead_mi, deadhead_s
                )
                hour = int(t // 3600) % 24
                trip_s = self.world.travel_s(req.origin, req.dest, hour)
                self.fleet.begin_trip(a, req.dest, t + trip_s)
                self._push(t + trip_s, EV_DROPOFF, a, req.id)

            elif kind == EV_CHARGE_ARRIVAL:
                site = b
                target = config.BATTERY_RANGE_MILES * config.CHARGE_TARGET_FRACTION
                deficit = max(0.0, target - float(self.fleet.range_mi[a]))
                secs = 60.0 * deficit / config.CHARGE_MILES_PER_MINUTE
                mi, drive_s = self._charge_leg.pop(a, (0.0, 0.0))
                self.metrics.record_charge(t, secs + drive_s, mi)
                self.fleet.free_at[a] = t + secs
                self._push(t + secs, EV_CHARGE_COMPLETE, a, site)

            elif kind == EV_CHARGE_COMPLETE:
                self.fleet.range_mi[a] = (
                    config.BATTERY_RANGE_MILES * config.CHARGE_TARGET_FRACTION
                )
                if self.charging is not None:
                    self.charging.release(b)
                self._charge_site.pop(a, None)
                self.fleet.charging_zone[a] = -1
                self.fleet.release(a, t)
                self._apply(
                    self.policy.on_vehicle_idle(
                        t, a, self.pending, self.fleet, self.world
                    )
                )

            elif kind == EV_DROPOFF:
                req = self.requests[b]
                hour = int(t // 3600) % 24
                self.fleet.consume(a, self.world.dist_mi(req.origin, req.dest))
                if self.fleet.range_mi[a] <= 0.0:
                    self.metrics.record_stranded(t)
                self.metrics.record_dropoff(
                    req.request_time,
                    self.world.dist_mi(req.origin, req.dest),
                    self.world.travel_s(req.origin, req.dest, hour),
                )
                self.fleet.release(a, t)
                self._apply(
                    self.policy.on_vehicle_idle(
                        t, a, self.pending, self.fleet, self.world
                    )
                )

            elif kind == EV_REPOSITION_ARRIVAL:
                self.fleet.release(a, t)
                self._apply(
                    self.policy.on_vehicle_idle(
                        t, a, self.pending, self.fleet, self.world
                    )
                )

            elif kind == EV_TICK:
                self._apply(
                    self.policy.on_tick(t, self.pending, self.fleet, self.world)
                )

        # Revenue is attributed to requests arriving in [warmup, count_until),
        # so fleet exposure is measured over the same window. Measuring it to
        # end_time instead added the final ABANDON_AFTER_SECONDS of fleet time
        # with no revenue counted against it, biasing utilisation low.
        counted_s = max(
            0.0, min(end_time, self.metrics.count_until) - self.metrics.warmup_until
        )
        self.metrics.set_fleet_exposure(self.fleet.n, counted_s)
        return self.metrics


def requests_from_days(df, days, world) -> list[Request]:
    """Demand across consecutive simulated days, seconds since the first
    midnight. Used by the memory benchmark, where run length is the variable."""
    out: list[Request] = []
    origin_day = min(days)
    z_index = {int(z): i for i, z in enumerate(world.zone_ids)}
    for day in sorted(days):
        offset = (day - origin_day).days * 86400.0
        d = df[df["date"] == day].sort_values("request_datetime")
        midnight = np.datetime64(str(day))
        secs = (
            (d["request_datetime"].to_numpy().astype("datetime64[s]") - midnight)
            .astype("timedelta64[s]")
            .astype(float)
        )
        for t, o, dd in zip(secs, d["PULocationID"].to_numpy(),
                            d["DOLocationID"].to_numpy()):
            out.append(
                Request(len(out), float(t) + offset,
                        z_index[int(o)], z_index[int(dd)])
            )
    return out


def requests_from_frame(df, day, world) -> list[Request]:
    """One simulated day's demand, as seconds since midnight.

    Origin and destination are stored as *matrix indices*, not zone IDs. The
    translation happens once here instead of millions of times in the hot loop.
    """
    d = df[df["date"] == day].sort_values("request_datetime")
    midnight = np.datetime64(str(day)) 
    secs = (
        (d["request_datetime"].to_numpy().astype("datetime64[s]") - midnight)
        .astype("timedelta64[s]")
        .astype(float)
    )
    z_index = {int(z): i for i, z in enumerate(world.zone_ids)}
    origins = [z_index[int(z)] for z in d["PULocationID"].to_numpy()]
    dests = [z_index[int(z)] for z in d["DOLocationID"].to_numpy()]
    return [
        Request(i, float(t), o, dd)
        for i, (t, o, dd) in enumerate(zip(secs, origins, dests))
    ]
