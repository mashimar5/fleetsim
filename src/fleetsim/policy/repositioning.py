"""Policy 3: batched assignment plus proactive repositioning.

After each assignment solve, idle vehicles left over are redistributed by a
min-cost flow from where they are to where demand is forecast to appear. Cost
is travel time between zones.

The forecast is injected, not built in, so the same optimiser can be run
against a deliberately dumb forecast and against an oracle. Holding the
forecast fixed and dumb makes any gain attributable to the flow optimisation;
the oracle run bounds what a better forecast could possibly buy. Without both,
a null result is ambiguous between "repositioning does not help here" and "the
forecast is too weak to steer it".

Repositioning is not free. Every move is empty mileage, so it buys rider wait
with fuel, and `empty_mi_per_trip` is the metric that shows the bill.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from fleetsim.policy.base import Assignment, TaskKind
from fleetsim.policy.batched import INFEASIBLE_COST_S, BatchedAssignment


class BatchedWithRepositioning(BatchedAssignment):
    def __init__(
        self,
        forecast,
        window_s: float = 30.0,
        lam: float = 0.0,
        horizon_s: float = 900.0,
        reposition_every: int = 4,
        max_moves: int = 150,
        max_reposition_eta_s: float = 1200.0,
        min_idle: int = 20,
        **kw,
    ):
        super().__init__(window_s=window_s, lam=lam, **kw)
        self.forecast = forecast
        self.horizon_s = horizon_s
        self.reposition_every = reposition_every
        self.max_moves = max_moves
        # 600s looks like a sensible "do not send a car more than ten minutes
        # away", and silently disables the policy when it matters most: at
        # midday only 5.5% of zone pairs are within 600s, against 34% at 3am.
        # Under that cap almost every move happened overnight, when travel is
        # 0.6x and there is little demand to serve. The cap must clear the
        # median inter-zone time at peak (~21 min), not at night.
        self.max_reposition_eta_s = max_reposition_eta_s
        self.min_idle = min_idle
        self._tick = 0
        self.moves_ordered = 0

    @property
    def name(self) -> str:
        return (
            f"reposition({self.forecast.name},W={self.window_s:g}s,"
            f"lam={self.lam:g},H={self.horizon_s / 60:g}m)"
        )

    def on_tick(self, now, pending, fleet, world) -> list[Assignment]:
        out = super().on_tick(now, pending, fleet, world)
        self._tick += 1
        if self._tick % self.reposition_every:
            return out
        # Vehicles matched to a trip this tick are no longer available to move.
        committed = {a.vehicle for a in out}
        return out + self._reposition(now, fleet, world, committed)

    def _reposition(self, now, fleet, world, committed: set) -> list[Assignment]:
        idle = np.array(
            [v for v in fleet.idle_vehicles() if int(v) not in committed],
            dtype=np.int64,
        )
        if idle.size < self.min_idle:
            return []

        Z = world.n_zones
        zone_of = fleet.zone[idle]
        supply = np.bincount(zone_of, minlength=Z).astype(np.float64)

        demand = self.forecast.expected(now, self.horizon_s)
        total = demand.sum()
        if total <= 0:
            return []
        # Proportional targets, so a forecast that is biased in level (the
        # historical mean over-predicts this day by 18%) cancels exactly. Only
        # the shape across zones matters.
        target = idle.size * demand / total
        surplus = supply - target

        # One entry per vehicle to move, ordered largest imbalance first so the
        # max_moves cap below keeps the zones that matter most. Ordering by zone
        # index instead (np.repeat over arange) made the cap keep whichever
        # zones happened to have low matrix indices, which at fleet 4000-5000
        # applies on nearly every repositioning round.
        src_count = np.maximum(np.floor(surplus), 0).astype(int)
        dst_count = np.maximum(np.floor(-surplus), 0).astype(int)
        src_order = np.argsort(-src_count, kind="stable")
        dst_order = np.argsort(-dst_count, kind="stable")
        src_zones = np.repeat(src_order, src_count[src_order])
        dst_zones = np.repeat(dst_order, dst_count[dst_order])
        if src_zones.size == 0 or dst_zones.size == 0:
            return []

        # Cap the problem: move the largest imbalances first.
        if src_zones.size > self.max_moves:
            src_zones = src_zones[: self.max_moves]
        if dst_zones.size > self.max_moves:
            dst_zones = dst_zones[: self.max_moves]

        hour = int(now // 3600) % 24
        cost = world.seconds[src_zones[:, None], dst_zones[None, :], hour]
        # Moves beyond the reachability cap are priced out before the solve,
        # not dropped after it, so an unreachable pairing cannot crowd out a
        # reachable one (see batched.pickup_cost for the same issue).
        rows, cols = linear_sum_assignment(
            np.where(cost > self.max_reposition_eta_s, INFEASIBLE_COST_S, cost)
        )

        # Materialise: pick a specific idle vehicle from each source zone.
        by_zone: dict[int, list[int]] = {}
        for v, z in zip(idle, zone_of):
            by_zone.setdefault(int(z), []).append(int(v))

        moves = []
        for r, c in zip(rows, cols):
            if cost[r, c] > self.max_reposition_eta_s:
                continue
            pool = by_zone.get(int(src_zones[r]))
            if not pool:
                continue
            moves.append(
                Assignment(
                    pool.pop(),
                    TaskKind.REPOSITION,
                    target_zone=int(dst_zones[c]),
                )
            )
        self.moves_ordered += len(moves)
        return moves
