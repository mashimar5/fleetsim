"""Re-run the README's headline comparisons over several seeds.

Every table in the README came from one seed. This runs each configuration on
the same five seeds and writes one row per (configuration, seed), so every
headline difference can be reported with a paired confidence interval.

    uv run python scripts/19_seed_intervals.py --tag fixed
    uv run python scripts/19_seed_intervals.py --tag fixed --only repositioning
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.experiment import DEFAULT_SEEDS, Scenario, run_seeds
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.charging import JointCharging, NaiveThresholdCharging
from fleetsim.policy.greedy import GreedyNearest
from fleetsim.policy.repositioning import BatchedWithRepositioning
from fleetsim.world import forecast as F
from fleetsim.world.charging import place_chargers


def configs(sc, df):
    hist = F.historical_mean(df[df["split"] == "train"], sc.world.zone_ids)
    orc = F.oracle(sc.requests, sc.world.zone_ids)
    counts = df[df["split"] == "train"]["PULocationID"].value_counts()
    net = place_chargers(sc.world, np.array([counts.get(int(z), 1) for z in sc.world.zone_ids]))
    return [
        # group, name, policy factory, fleet, run kwargs
        ("batching", "greedy", lambda: GreedyNearest(), 3000, {}),
        ("batching", "batched W30 lam0", lambda: BatchedAssignment(30, 0.0), 3000, {}),
        ("fairness", "batched W30 lam1", lambda: BatchedAssignment(30, 1.0), 3000, {}),
        ("repositioning", "no repositioning", lambda: BatchedAssignment(30, 0.0), 5000, {}),
        ("repositioning", "reposition historical", lambda: BatchedWithRepositioning(hist, 30, 0.0), 5000, {}),
        ("repositioning", "reposition oracle", lambda: BatchedWithRepositioning(orc, 30, 0.0), 5000, {}),
        ("repositioning", "reposition horizon 5m",
         lambda: BatchedWithRepositioning(hist, 30, 0.0, horizon_s=300.0), 5000, {}),
        ("repositioning", "reposition horizon 60m",
         lambda: BatchedWithRepositioning(hist, 30, 0.0, horizon_s=3600.0), 5000, {}),
        ("charging", "naive threshold 4000", lambda: NaiveThresholdCharging(net, 30, 0.0), 4000, {"charging": net}),
        ("charging", "joint min-cost 4000", lambda: JointCharging(net, 30, 0.0), 4000, {"charging": net}),
        ("charging", "naive threshold 5000", lambda: NaiveThresholdCharging(net, 30, 0.0), 5000, {"charging": net}),
        ("charging", "joint min-cost 5000", lambda: JointCharging(net, 30, 0.0), 5000, {"charging": net}),
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="label for this code version")
    ap.add_argument("--only", nargs="*", help="groups to run (default: all)")
    args = ap.parse_args()

    sc, df = Scenario.load(), load_slice()
    frames = []
    for group, name, make, fleet, kw in configs(sc, df):
        if args.only and group not in args.only:
            continue
        t0 = time.perf_counter()
        r = run_seeds(sc, make, fleet, DEFAULT_SEEDS, **kw)
        r.insert(0, "config", name)
        r.insert(0, "group", group)
        frames.append(r)
        print(f"  {name:24s} fleet {fleet}  wait p50 {r['wait_all_p50_min'].mean():5.2f}  "
              f"empty {r['empty_mi_per_trip'].mean():.3f}  "
              f"unserved {r['unserved_pct'].mean():5.2f}%  ({time.perf_counter() - t0:.0f}s)",
              flush=True)
    out = config.ARTIFACTS / f"seed_runs_{args.tag}.csv"
    pd.concat(frames).to_csv(out, index=False)
    print("wrote", out)
