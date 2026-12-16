"""Paired confidence intervals for the README's headline claims.

Reads the per-seed runs written by 19_seed_intervals.py -- one file per code
version -- and prints, for each claim, the mean of both sides and the paired
difference with a 95% t-interval. With two versions it also compares them
configuration by configuration.

    uv run python scripts/20_seed_report.py                       # fixed only
    uv run python scripts/20_seed_report.py --tags original fixed # both
"""

from __future__ import annotations

import argparse

import pandas as pd

from fleetsim import config
from fleetsim.experiment import paired_ci

CLAIMS = [
    ("batching vs greedy, fleet 3000", "greedy", "batched W30 lam0",
     ["wait_all_p50_min", "deadhead_mi_per_trip", "unserved_pct"]),
    ("fairness lam 0 -> 1, fleet 3000", "batched W30 lam0", "batched W30 lam1",
     ["unserved_pct", "wait_all_p50_min"]),
    ("repositioning, fleet 5000", "no repositioning", "reposition historical",
     ["wait_all_p50_min", "wait_all_p90_min", "empty_mi_per_trip", "repositions"]),
    ("oracle vs historical forecast, fleet 5000", "reposition historical",
     "reposition oracle", ["wait_all_p50_min", "empty_mi_per_trip", "repositions"]),
    ("horizon 5 min vs 60 min, fleet 5000", "reposition horizon 5m",
     "reposition horizon 60m", ["wait_all_p50_min", "empty_mi_per_trip"]),
    ("joint vs naive charging, fleet 4000", "naive threshold 4000",
     "joint min-cost 4000", ["unserved_pct", "empty_mi_per_trip"]),
    ("joint vs naive charging, fleet 5000", "naive threshold 5000",
     "joint min-cost 5000", ["unserved_pct", "empty_mi_per_trip", "charge_sessions"]),
]


def rows(df, name):
    return df[df["config"] == name].sort_values("seed").reset_index(drop=True)


def report(tag: str, df: pd.DataFrame) -> None:
    print(f"\n=== {tag} code: B - A over {df['seed'].nunique()} paired seeds, 95% CI ===")
    for title, a, b, keys in CLAIMS:
        ra, rb = rows(df, a), rows(df, b)
        if ra.empty or rb.empty:
            continue
        print(f"\n{title}   (A = {a}, B = {b})")
        for k in keys:
            r = paired_ci(ra, rb, k)
            rel = f"{100 * r['diff'] / r['a_mean']:+6.1f}%" if r["a_mean"] else "      "
            flag = "" if r["ci_low"] <= 0 <= r["ci_high"] else "  *"
            print(f"  {k:22s} {r['a_mean']:10.3f} -> {r['b_mean']:10.3f}  {rel}  "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]{flag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["fixed"])
    args = ap.parse_args()
    runs = {t: pd.read_csv(config.ARTIFACTS / f"seed_runs_{t}.csv") for t in args.tags}
    for tag, df in runs.items():
        report(tag, df)
    if len(runs) == 2:
        (ta, a), (tb, b) = runs.items()
        print(f"\n=== {ta} -> {tb}, same configuration and seeds (* = CI excludes 0) ===")
        for name in a["config"].unique():
            ra, rb = rows(a, name), rows(b, name)
            cells = []
            for k in ("wait_all_p50_min", "empty_mi_per_trip", "unserved_pct"):
                r = paired_ci(ra, rb, k)
                flag = "" if r["ci_low"] <= 0 <= r["ci_high"] else "*"
                cells.append(f"{k.split('_')[0]} {r['a_mean']:.3f} -> {r['b_mean']:.3f}{flag}")
            print(f"  {name:24s} " + "   ".join(cells))
    print("\n* = 95% interval excludes zero")
