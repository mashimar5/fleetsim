# Fleet Simulation & Dispatch

Discrete-event simulator for a robotaxi fleet, replaying 3.3M real NYC trips.
Four dispatch policies behind one interface, compared on byte-identical inputs,
with the online dispatcher implemented separately in Go and checked against the
Python one.

**The question:** how much rider wait can batched min-cost assignment buy over
greedy nearest-vehicle dispatch, at what cost in deadhead miles -- and which
points on that frontier survive contact with the constraints of the data?

## Results

Manhattan weekday, 150,187 requests, fleet 3000 (repositioning and charging at
5000). Each rung is measured against the one below it, on identical demand, and
every change is the mean over five paired seeds -- see
[seed variation](#seed-variation-and-two-corrections) for intervals.

| policy | against the rung below | verdict |
|---|---|---|
| **1.** greedy nearest-vehicle | -- | baseline; 2.4x worse than the real operator, as it should be |
| **2.** batched min-cost assignment | wait **-4.4%**, deadhead **-8.0%**, unserved -2.7% | wins on every KPI at once |
| **3.** repositioning | wait -5.9%, empty miles **+80%** | a bad trade, and that is the finding |
| **4.** charging in the same solve | empty miles **-3.2%** at identical service | wins; charges 48% more often but 2.6x closer |

![frontier](figures/frontier.png)

Batching's deadhead win holds at **every** fleet size from 2000 to 5000, by 2.4%
to 14.9%, largest near saturation where greedy is worst. Beyond a 30-second
window it stops being a free win and becomes a real trade: deadhead keeps
falling to 0.845 mi/trip while wait climbs past greedy's.

## The ceiling that explains every number above

**A vehicle already in the requesting zone is 6.3 minutes away in the model. The
cheapest tenth of moves from anywhere else is 11.1 minutes; the median is 21.2.**

There is no gradient in between. Spatial optimisation is a search for cheaper
pickups, and at zone resolution the search space is nearly discrete -- either
the vehicle is in the right zone or it is roughly twice as far away. The
dispatcher already achieves the former for **52% of pickups**, and past that
there is nothing left to win.

That single fact accounts for the shape of all four results:

- batched assignment gains 5-15% rather than 50%;
- repositioning has almost nothing to correct, and pays ~14% more empty miles
  per 1% of wait it removes;
- a forecast with perfect knowledge of future demand performs **no better** than
  a historical mean, because prediction was never the bottleneck;
- and two provably optimal solvers disagree on 20% of individual dispatches,
  because at this resolution costs tie constantly.

None of that is a defect in the optimisation. It is the resolution limit of
zone-level data, quantified. The TLC dropped latitude and longitude in 2017;
the design brief ([`CLAUDE.md`](CLAUDE.md)) noted that leaves no spatial index to
build, and this is what that absence costs, in minutes.

## Why these numbers can be trusted

The failure mode for a project like this is a number that looks good because of
how it was measured. Six things guard against that:

- **The world model is validated on held-out data** it never saw: 2.69 min
  median error against 5.42 for the best baseline. The holdout week is itself
  checked for representativeness rather than assumed -- it matches on shape and
  runs 6% lighter in volume.
- **Wait is measured over all requests**, counting abandoned riders at the wait
  they gave up on. Served-only wait is survivor bias: a policy that abandons more
  riders scores better because the riders it failed are missing from its own
  statistic.
- **Repositioning and charging report total empty miles**, not pickup deadhead.
  Both look like free wins on the obvious metric and are not.
- **Three cost terms turned out to be provably inert** in the regime first tested
  -- lambda, the charging urgency, and the repositioning reachability cap. Each
  was found, explained, and pinned by a regression test. One had already produced
  a published number that needed correcting.
- **A fixed-seed golden run** made two invasive performance refactors provably
  behaviour-preserving rather than merely claimed to be.
- **The Go dispatcher and the Python one agree on the objective exactly.** Their
  20% disagreement on individual dispatches is measured and bounded, not assumed
  away.
- **The design brief was written before any of this was measured.**
  [`CLAUDE.md`](CLAUDE.md) holds the original scope, architecture and explicit
  predictions, preserved unedited. It is cited below at each point where it
  turned out to be wrong -- notably on which code would be slow, where it
  predicted the assignment solve and the profile found zone-ID translation in
  the nearest-vehicle search.

Where a result is negative -- repositioning, the oracle forecast, the latency
budget -- it is reported as negative.

## Seed variation, and two corrections

Every table below was first measured on one seed, which sets where vehicles
start the day. A single run's median wait moves in 5-second histogram steps, so
one seed can land a KPI a bin either side of a tie. The headline comparisons
were re-run on five seeds, on the same seeds for both sides, and are reported
as paired differences with 95% t-intervals
([`scripts/19_seed_intervals.py`](scripts/19_seed_intervals.py) runs them,
[`scripts/20_seed_report.py`](scripts/20_seed_report.py) prints the intervals
from the committed per-seed CSVs).

| claim | one seed (as published) | five seeds, current code [95% CI] |
|---|---|---|
| batching vs greedy, wait p50 | -5.3% | **-4.4%** [-5.2, -3.7] |
| batching vs greedy, deadhead | -8.2% | **-8.0%** [-8.3, -7.7] |
| batching vs greedy, unserved | -2.6% | **-2.7%** [-3.1, -2.4] |
| lam 0 -> 1, unserved | 9.66% -> 8.17% | **9.68% -> 8.14%** |
| repositioning, wait p50 | -8.0% | **-5.9%** [-6.6, -5.3] |
| repositioning, total empty miles | +87% | **+80%** [+79, +81] |
| oracle vs historical forecast, wait p50 | identical | oracle **1.0% worse** [+0.3, +1.6] |
| forecast horizon 5 vs 60 min, wait p50 | identical | **identical** [-1.1, +1.1] |
| joint vs naive charging, empty miles (fleet 5000) | -2.2% | **-3.2%** [-3.6, -2.7] |
| joint vs naive charging, unserved (fleet 4000) | 1.23% vs 0.83% | **1.25% vs 0.78%** |

Every published direction holds. The magnitudes that moved, moved because of
two fixes, both found by reading the code and pinned by regression tests:

- **The repositioning move cap kept the wrong moves.** The comment said "move
  the largest imbalances first", but the move list was built in zone-index
  order, so the 150-move cap kept whichever zones had low matrix indices. At
  fleet 4000-5000 the cap applies on nearly every repositioning round. Ordered
  by imbalance, repositioning orders 19% fewer moves and drives 4% fewer empty
  miles, but also buys less wait, so the exchange rate gets *worse*: 13.6% more
  empty miles per 1% of wait removed, against 11.6% before. The negative result
  is stronger, not weaker.
- **Pairs beyond a cap were dropped after the solve instead of priced out
  before it.** `linear_sum_assignment` matches min(rows, cols), so a rider no
  vehicle could reach in time was still paired with one -- often a vehicle a
  reachable rider needed -- and that vehicle then sat idle for the tick. Pricing
  such pairs at a uniform large cost before solving fixes it, in both the Python
  policy and `dispatchd`. On a contested fixture with lam = 1 it halves unserved
  riders; over a full day it moves no headline number by more than 0.4%.

Utilisation was also understated by about 1.1% (relative) on full days, which
applies to the v0 table below: fleet exposure ran to the end of the simulation
while revenue stopped counting 15 minutes earlier. Both now use the same window.

The pre-correction runs are kept as
[`seed_runs_original.csv`](data/artifacts/seed_runs_original.csv) alongside
[`seed_runs_fixed.csv`](data/artifacts/seed_runs_fixed.csv), so every number
above can be re-derived:
`uv run python scripts/20_seed_report.py --tags original fixed`.

## Architecture

Each layer knows only about the one below it, which is what makes the policy
swappable and the comparison meaningful.

| | layer | what it is |
|---|---|---|
| 7 | experiment harness | sweeps policy x window x lambda x fleet; one run is one data point |
| 6 | metrics | streaming aggregation, constant memory in event count |
| 5 | **dispatch policy** | the only swappable part: greedy, batched, +repositioning, +charging |
| 4 | event loop | heap and clock. Makes no decisions -- every choice is delegated upward |
| 3 | fleet state | zone, status, charge, in parallel NumPy arrays |
| 2 | world model | `M[origin][destination][hour]`, 67 x 67 x 24. Every ETA is a lookup here |
| 1 | request stream | 3.3M real trips, cached to a fixed file with a content hash |

The engine makes no dispatch decisions at all. That separation is the reason
four policies can run over byte-identical inputs with the difference
attributable to the policy rather than to anything else.

## Data

NYC TLC High-Volume For-Hire Vehicle records, June 2024, Manhattan-to-Manhattan
weekday trips.

```
20,123,226  raw June 2024 HVFHV trips
 5,246,595  Manhattan origin and destination (67 zones with traffic)
 3,320,853  weekday, valid, non-holiday  <- the cached slice
   2,486,290  train    2024-06-03 .. 06-21
     834,563  holdout  2024-06-24 .. 06-28
```

The slice is written once to a fixed path with a SHA-256 recorded in a
manifest, and every read verifies it. Profiling numbers are meaningless if the
input moves between runs.

Operator mix is 76.5% Uber / 23.5% Lyft. All operators contribute demand and
trip durations; only Uber rows carry observed rider wait, because Lyft does not
report `on_scene_datetime`. See the data gotchas in [`CLAUDE.md`](CLAUDE.md).

## Travel-time matrix

`M[origin][destination][hour] -> seconds`, 67 x 67 x 24 = 107,736 cells, 0.4 MB.
This is the entire world model: every ETA, deadhead leg and trip duration in the
simulator is a lookup here.

Fit on the training split as the median observed duration per cell, with a
fallback hierarchy for thin cells. Each cell records which level produced it, so
sparse coverage is visible rather than silently imputed.

### Holdout validation

Fit on weeks 1-3, tested on week 4, which the matrix never saw.

| model | median abs error | Wasserstein | KS statistic | within 5 min |
|---|---|---|---|---|
| **travel-time matrix** | **2.69 min** | **1.94 min** | **0.068** | **74.6%** |
| baseline: hour-of-day median | 5.42 min | 5.90 min | 0.418 | 46.6% |
| baseline: global median | 5.58 min | 7.31 min | 0.518 | 45.3% |

The matrix roughly halves the error of either baseline and cuts distributional
distance threefold, which is what justifies its complexity.

KS *p-values* are deliberately not reported: at n = 834,563 any trivial
difference gives p ~ 0, so the test rejects everything and says nothing. The
statistic (max CDF gap) and Wasserstein distance in minutes are the useful
numbers.

The fallback hierarchy orders correctly by quality, and cell coverage is not
traffic coverage:

| provenance | cells | holdout trips | median abs error |
|---|---|---|---|
| pair + hour | 59.0% | 97.1% | 2.68 min |
| pair, hour-scaled | 32.7% | 2.9% | 3.17 min |
| global fallback | 8.3% | 0.03% | 18.38 min |

![matrix validation](figures/matrix_validation.png)

### Known limitation: under-dispersion

The matrix predicts a *median* per cell, so it cannot reproduce within-cell
variance. It is well centred but too narrow:

| | actual | predicted |
|---|---|---|
| p50 | 14.9 min | 14.1 min |
| p90 | 30.0 min | 25.8 min |
| p99 | 49.5 min | 36.2 min |
| std | 10.0 min | 7.2 min |

Median signed error is -0.40 min, so the centre is unbiased; the matrix captures
71% of the true spread. Consequence for the simulator: trips will be more
uniform than reality, vehicles will free up more predictably, and the tail of
rider wait will be understated. Unresolved — see open decisions.

## v0: greedy baseline

Event loop, greedy nearest-vehicle dispatch, and the KPI table, on one held-out
day (2024-06-24, 150,187 requests). Everything from here is additive to
something that already runs.

| fleet | unserved | wait p50 | wait p90 | wait p99 | deadhead mi/trip | utilization |
|---|---|---|---|---|---|---|
| 1500 | 47.7% | 18.5 min | 22.3 min | 25.0 min | 0.90 | 57.2% |
| 2000 | 33.7% | 14.5 min | 22.0 min | 24.9 min | 0.91 | 55.0% |
| 2500 | 20.7% | 10.3 min | 21.5 min | 25.4 min | 0.93 | 52.8% |
| 3000 | 9.9% | 8.9 min | 20.0 min | 25.2 min | 0.99 | 50.3% |
| 3500 | 3.5% | 8.1 min | 16.5 min | 26.2 min | 1.10 | 46.3% |
| 4000 | 1.1% | 7.7 min | 13.3 min | 24.4 min | 1.05 | 41.5% |
| 5000 | 0.0% | 7.3 min | 11.5 min | 21.2 min | 1.01 | 33.6% |
| 6000 | 0.0% | 7.2 min | 10.9 min | 18.0 min | 0.96 | 28.0% |

![v0 greedy baseline](figures/v0_greedy_baseline.png)

**Greedy is decisively worse than the real dispatcher, which is the point.**
Observed wait on the same day was p50 3.0 min / p90 6.6 min. Greedy converges to
p50 7.2 min / p90 10.9 min even at a fleet so large that 0% of demand goes
unserved and utilization has collapsed to 28%. If greedy had matched the
production dispatcher, the simulator would be wrong rather than good. That gap
is the headroom batched assignment has to close.

Three things worth knowing about these numbers:

- **Deadhead is non-monotone in fleet size**, peaking at 1.10 mi/trip near the
  saturation point (fleet 3500). Below saturation a freed vehicle always has a
  large pending pool to pick its nearest request from, so pickups are short by
  selection. Above it, idle vehicles are plentiful and one is always close.
  In between is the worst of both.
- **The wait tail is structurally capped** by the abandonment rule. A rider
  abandons after 15 minutes *unassigned*, but keeps waiting once a vehicle is
  dispatched, so p99 lands near 15 min plus a pickup leg. That is a modelling
  choice, not an emergent result.
- **Greedy starves riders in supply-poor zones** by design: it always takes the
  nearest waiting request, so a distant rider can be passed over until they
  abandon. Correcting that is exactly what the waiting penalty in policy 2 is
  for, so the baseline has to show it honestly.

## Policy 2: batched min-cost assignment

Requests accumulate over a window of W seconds; each tick solves a bipartite
min-cost assignment over all waiting requests and all idle vehicles, instead of
committing each request the instant it arrives.

    cost[i][j] = eta(vehicle j -> request i) - lam * elapsed_wait(i)

**At W = 20-30s and lam = 0, batching beats greedy on every KPI at once:**

| | greedy | batched (W=30, lam=0) | change |
|---|---|---|---|
| rider wait p50 | 9.46 min | 8.96 min | **-5.3%** |
| deadhead | 0.992 mi/trip | 0.911 mi/trip | **-8.2%** |
| unserved | 9.92% | 9.66% | **-2.6%** |

Push the window further and it becomes a genuine trade rather than a free win:
deadhead falls monotonically to 0.845 mi/trip (-14.8%) at W=300s, while wait
rises past greedy's. **Greedy is worse on deadhead than every batched
configuration tested.**

![frontier](figures/frontier.png)

### Wait is measured over all requests, not just served ones

Every wait figure above counts abandoned riders at the wait they gave up on.
Served-only wait is survivor bias: a policy that abandons more riders scores
better because the riders it failed are missing from its own statistic. At
fleet 3000 that gap is large enough to reverse conclusions, so the frontier is
plotted on the all-requests metric throughout.

### The two dials do different things

**Window** trades wait against deadhead. Deadhead is monotone in W; wait is
U-shaped, minimised near W = 20-30s, because a longer window finds better
matches but makes everyone in it wait for the solve.

**lam** is a fairness dial, not a wait reducer. It rescues riders greedy
starves in supply-poor zones, and the median rider pays: at W=30, going from
lam=0 to lam=1 cuts unserved from 9.66% to 8.17% while median wait rises from
9.0 to 16.9 min. That exchange rate is poor here, but the curve is monotone and
interpretable, and pinning lam at a guessed value would have hidden it.

### lam is provably inert when supply is loose

`cost[i][j]` varies with `lam` only by row. When idle vehicles outnumber waiting
requests every request is matched, so a per-row constant cannot change the
optimal assignment. This is correct -- fairness is moot when nobody is turned
away -- but it means **any lam sweep run in an oversupplied regime silently
produces identical results**, which is how the property was discovered. There
is a regression test pinning it.

### Solve latency does not constrain anything at this scale

The worst observed solve was 86.8 ms against a 300,000 ms window, about 3,500x
headroom; problems peak at 2,766 requests x 602 vehicles. The feasibility
boundary is real in principle but does not bite at Manhattan-with-3000-vehicles.
It would need roughly two orders of magnitude more demand or fleet to matter,
which is the honest version of that result.

### The frontier holds across fleet sizes

Re-run at six fleet sizes from 2000 to 5000, batching improves deadhead at
**every** operating point, by 2.4% to 14.9%:

| fleet | greedy dh | best batched dh | change | best W |
|---|---|---|---|---|
| 2000 | 0.906 | 0.850 | -6.2% | 10s |
| 2500 | 0.931 | 0.847 | -9.0% | 10s |
| 3000 | 0.992 | 0.851 | -14.2% | 30s |
| 3500 | 1.102 | 0.874 | -20.7% | 30s |
| 4000 | 1.047 | 0.868 | -17.1% | 10s |
| 5000 | 1.012 | 0.860 | -15.0% | 10s |

The wait gain is regime-dependent (zero at fleet 2000 and 5000) but the
deadhead gain is universal, and it is largest near saturation where greedy is
worst. The optimal window also shifts with supply: scarce fleets prefer short
windows, because batching cannot find a better match among vehicles that do not
exist.

## Policy 3: repositioning

Min-cost flow from idle vehicles to forecast demand, run against a deliberately
dumb forecast (historical mean by zone-hour) and against an oracle that reads
the simulated day's realised demand.

**It is a bad trade, and that is the result.** At fleet 5000, with a 20-minute
reachability cap, mean over five paired seeds:

| | no repositioning | repositioning |
|---|---|---|
| rider wait p50 | 7.31 min | 6.88 min (**-5.9%** [-6.6, -5.3]) |
| rider wait p90 | 10.71 min | 9.69 min (-9.5% [-9.9, -9.1]) |
| **total empty miles** | **0.913 mi/trip** | **1.644 mi/trip (+80%** [+79, +81]) |
| moves ordered | 0 | 56,033 |

Repositioning genuinely buys rider wait -- 6% at the median, 9.5% at p90 -- and
nearly doubles empty mileage to do it. The exchange rate is roughly **13.6% more
empty miles per 1% of wait removed**. (Before the move-cap fix described under
[seed variation](#seed-variation-and-two-corrections) it was 11.6%: the corrected
policy moves fewer cars but buys less wait per mile.)

Single seed, the cap and fleet sweeps:

| reachability cap | wait p50 | empty miles | empty-miles % per wait % |
|---|---|---|---|
| 10 min | -1.1% | +1.4% | 1.3 |
| 20 min | -6.8% | +80% | 11.8 |
| 30 min | -7.9% | +127% | 16.1 |
| 60 min | -9.0% | +127% | 14.1 |

Pushing harder buys a little more wait at a steeply rising price in miles.
Across fleet sizes (20-minute cap): -7.7% wait / +65% miles at 4000, -6.8% / +80%
at 5000, -4.6% / +81% at 6000. One seed's median moves in 1/12-minute steps, so
differences of one step in these sweeps are noise.

![repositioning](figures/policy3_repositioning.png)

### The reachability cap was gating the whole policy

The first version of this used a 600-second cap -- "do not send a car more than
ten minutes away", which sounds reasonable and is not. **At midday only 5.5% of
zone pairs are within 600 s, against 34% at 3am.** The cap sat below the median
inter-zone travel time at peak (21 min), so repositioning was structurally
silenced exactly when demand was highest, and almost every move it did make
happened overnight when travel is 0.6x and there is little demand to serve.

Under that cap repositioning looked nearly inert: -1.2% wait for +6.6% miles.
The direction of the conclusion survived, but the magnitude was measuring the
cap rather than the policy. Any parameter compared against a congestion-varying
quantity has to clear it at peak, not on average.

### The oracle is strictly worse than the dumb forecast

With the cap corrected, a forecast that reads the day's realised demand achieves
**no better** wait than the historical mean -- over five seeds it is 1.0%
*worse* [+0.3, +1.6] -- while ordering 16% more moves and burning 17% more
empty miles.

That is a sharper result than "the oracle does not help". Perfect knowledge of
where demand will be does not reduce wait at all here -- it simply drives the
optimiser to move more. The bottleneck is not prediction, and this could not
have been concluded from the dumb run alone. It is what the bracket is for.

### Regime matters more than tuning

At fleet 3000 the median idle count is 71 vehicles across the whole fleet;
vehicles are reassigned within a tick of freeing up, so there is no misplaced
idle capacity to correct and repositioning is inert. Evaluating it there
measures the regime, not the policy -- the same trap as lambda in an
oversupplied fleet.

## Policy 4: charging

Vehicles carry 250 miles of range, depleting with every mile driven -- revenue,
pickup deadhead and repositioning alike. 120 chargers sit at 10 sites, placed by
greedy k-median over the travel-time matrix so each site minimises the
demand-weighted time to reach a charger (8.8 min on average). Siting is itself
an optimisation; hand-picking the busiest zones would put chargers exactly where
vehicles are most valuable and quietly flatter the policy.

Two ways to decide when to plug in: a naive state-of-charge threshold, and the
spec's idea -- a charging slot as another row in the same min-cost matrix as the
rider requests.

**The control matters here.** With no charging policy at all, batteries deplete,
vehicles fall below the dispatch reserve and 4-12% of demand goes unserved at
fleet sizes that would otherwise serve everything.

At fleet 5000:

| | naive threshold | joint min-cost |
|---|---|---|
| unserved | 0.00% | 0.00% |
| rider wait p50 | 7.29 min | 7.29 min |
| empty miles per trip | 0.941 | **0.920** |
| charging sessions | 2,007 | 2,969 |
| **deadhead per session** | **2.65 mi** | **1.01 mi** |
| total deadhead to chargers | 5,312 mi | **2,992 mi** |
| state of charge at plug-in | 10 / 17 / 20% | 25 / 28 / 30% |

![charging](figures/policy4_charging.png)

The joint solve charges **48% more often but 2.6x closer**, cutting total
deadhead-to-charger by 44%. A fixed threshold fires wherever the vehicle happens
to be at 20%; the joint solve takes a charger while one is near, even at 28%,
because at that moment it is cheap. The bottom-left panel shows it directly --
the rule spikes at its threshold, the solve sits in a band where charging
happens to be convenient.

### The opportunity cost is priced by the solve, not by a constant

The urgency term says only how much a *particular vehicle* wants to charge. It
says nothing about whether the fleet can spare it, and it does not need to: if a
vehicle is the only one near waiting riders, sending it to a charger forces
those riders onto worse vehicles, which raises the objective, and the solver
declines. **Measured shadow price: 24 s of rider ETA per charging assignment**
(p90 63 s), sampled by re-solving without the charging rows. Small precisely
because the solver only ever charges vehicles nobody is competing for.

### The honest cost

Charging earlier takes vehicles offline sooner, and where supply is tight that
shows: at fleet 3500 and 4000 the joint solve leaves slightly *more* demand
unserved than the threshold (4.08% vs 3.48%, 1.23% vs 0.83%) while still driving
fewer empty miles. It is a trade, not a free win. At fleet 5000 and above, where
availability is not binding, it is strictly better.

## Performance

Profiled after policy 2, as the design brief requires. Raw `cProfile` output for both
policies before and after is committed under `profiles/`.

### Time: 281 million dictionary lookups

The profile contradicted the brief's own prediction. [`CLAUDE.md`](CLAUDE.md) expected the
hot paths to be "the assignment solve and per-event object overhead", and
explicitly ruled out nearest-vehicle search. In fact:

| | before | after | |
|---|---|---|---|
| greedy, one day, fleet 5000 | 37.27 s | **2.81 s** | **13.3x** |
| batched, one day, fleet 5000 | 5.00 s | **3.46 s** | 1.4x |
| function calls (greedy) | 290.7 M | 9.1 M | 32x |

95% of greedy's runtime was in `_nearest_idle`, and 38% of the *total* was a
single method: `TravelTimeMatrix.idx`, called **281,427,131 times**. Vehicle
zones were stored as TLC zone IDs, so every candidate lookup translated an ID
to a matrix index inside a Python list comprehension -- 150,187 requests times
~1,900 idle vehicles each.

The fix was representational, not algorithmic: **store matrix indices, not zone
IDs**, everywhere in the hot path. Requests and vehicle state now carry indices
and the translation happens once at load. The nearest-vehicle search became a
single vectorised NumPy expression with no Python-level call per vehicle.

The spec was right that there is no spatial index to build. It was wrong that
nearest-vehicle selection therefore would not be hot -- the cost was never the
search, it was the marshalling around it. The same was true of the solver:
`linear_sum_assignment` was 18% of batched runtime before the fix and 26%
after, which is the healthy state.

### Memory: the accumulation was in the input, not the output

Metrics were already streaming, so the obvious culprit was absent. The real one
was the engine pre-loading two heap entries per request at t=0 -- an arrival
and an abandonment -- about 260 bytes each, strictly linear in run length. A
30-day run would have paid ~1.2 GB before processing a single event.

Requests are already sorted, so they are now merged with the heap by a pointer,
and a request's abandonment is scheduled only when it actually arrives. Heap
size became O(in-flight) instead of O(total).

| run length | before | after | reduction |
|---|---|---|---|
| 1 day | 44.0 MB | 5.5 MB | 8.0x |
| 2 days | 88.6 MB | 6.3 MB | 14.1x |
| 4 days | 188.6 MB | 7.1 MB | 26.6x |
| 8 days | 368.9 MB | 8.8 MB | **42.1x** |

The reduction grows with run length, which is the signature of removing an O(n)
term rather than a constant factor. Event heap high-water mark fell from
2,834,129 entries to 29,038 (98x) at 8 days.

![performance](figures/performance.png)

Fleet size barely moves memory at all -- 2,000 to 10,000 vehicles costs about
8 MB -- because vehicle state was already parallel NumPy arrays rather than an
object per car. That decision, taken at v0, is why the memory chart has only
one interesting axis.

**All 20 tests, including the fixed-seed golden run at +/-0.02 tolerance, passed
unchanged across both refactors.** That is what the golden run is for: it makes
a pure performance change provably behaviour-preserving instead of merely
claimed to be.

## The Go dispatch service

Python owns the offline simulator and the analysis. Go owns the online
dispatcher: [`dispatchd`](dispatchd) serves the same batched min-cost assignment
over HTTP, and the simulator can be driven by it instead of by scipy. That is
the real production split, and it makes a claim testable that is usually only
assumed -- that the deployed policy and the one every published number came from
are actually the same policy.

The design brief rules out a Go rewrite, and it is right to. This is not one: nothing
is reimplemented for speed. The service exists because a dispatcher is a
long-running online component with a different lifecycle from a batch
simulation, and giving it a real boundary is what makes parity checkable.

### Parity: the objective, not the dispatches

Thirty real solve inputs were captured from a simulation and replayed through
both implementations.

| | result |
|---|---|
| total cost, Go vs scipy | **identical on 30/30 solves**, max delta `0` |
| individual pairings differing | **20.2%** (409 of 2,023) |
| simulator KPIs, end to end | p50 wait 0.00%, deadhead -0.51%, unserved -3.89% |

Both solvers are provably optimal and agree on the objective to the last bit,
while disagreeing on a fifth of individual dispatches. That is not a bug: zone
quantisation makes costs tie constantly, many assignments are exactly tied, and
the two implementations break those ties differently.

**This is the useful result.** A parity test asserting identical assignments
would fail forever for no real reason. One asserting only equal total cost would
pass while the two paths dispatched different vehicles all day. Both properties
are pinned, with divergence bounded rather than forbidden, and the end-to-end
KPI drift measured so it is known to be small enough not to move any conclusion.

### Latency, including the part that is not the algorithm

| | per solve |
|---|---|
| scipy, in-process | 0.18 ms |
| Go solver alone | 0.46 ms |
| Go round trip | 0.81 ms |
| JSON + HTTP overhead | 0.35 ms (43% of round trip) |

**The Go solver is 2.6x slower than scipy's**, on problems up to 447 requests x
2,431 vehicles. scipy's `linear_sum_assignment` is a heavily optimised C
implementation with column-reduction preprocessing; `dispatchd` runs a
straightforward Jonker-Volgenant port. This is direct evidence for the brief's
own position: rewriting a hot numerical kernel in Go does not make it faster,
and the case for Go here is architectural, not performance.

The transport costs more than the solve is saved by anything. gRPC would cut
most of that 0.35 ms and is what a production dispatcher would use; JSON was
chosen because protoc and generated stubs on both sides are machinery rather
than substance here. The cost is measured and reported rather than hidden.

Even so, the whole round trip is 0.81 ms against a 30-second batching window --
the latency budget has about four orders of magnitude of headroom at this scale.

```bash
cd dispatchd && go test ./... && go build -o dispatchd .
uv run python scripts/17_export_matrix.py     # writes travel_time.bin
./dispatchd/dispatchd --addr 127.0.0.1:8081 & # then:
uv run python scripts/16_parity.py
```

## Exploratory analysis

[`notebooks/eda.ipynb`](notebooks/eda.ipynb) — executed, with outputs, so it
reads without running anything. It is organised around which questions this data
can answer rather than what it looks like, because three of the answers set hard
limits on every simulator result:

- **Zone quantisation is the binding constraint.** A vehicle already in the
  requesting zone is 6.3 minutes away in the model; the cheapest tenth of moves
  from anywhere else is 11.1 minutes and the median is 21.2. There is no
  gradient in between, so once a car is in the right zone there is nothing
  further to win. This is why the headline gains are 5-15% and not 50%, why
  repositioning has almost nothing to correct, and why a perfect forecast
  changes nothing.
- **Lyft reports `on_scene_datetime` on 0% of trips, Uber on 100%.** Dropping
  nulls as a quality filter silently removes 24% of demand.
- **A per-cell median explains 66% of duration variance.** The remaining third
  is within-cell and irreducible, which is where the simulator's known
  under-dispersion comes from.

It also validates the train/holdout split rather than assuming it: the holdout
week matches on shape (trip distance KS 0.003, pickup-zone total variation
0.021) but runs **6% lighter in volume** — correct for validating a
distributional model, wrong for fitting an absolute demand forecast, which is
why repositioning allocates by proportional share.

Statistics are reported as **KS statistics and Wasserstein distances, never
p-values**: at n = 834,563 any trivial difference gives p ~ 0, so a significance
test rejects everything and says nothing.

## Tests

Two tiers, because the suite has to gate every commit and also has to defend the
numbers in this README.

| | tests | time | input | needs raw data |
|---|---|---|---|---|
| **fast** (default) | 33 | 10 s | committed fixture, 20k requests | no |
| **slow** (`--slow`) | 41 | 67 s | full simulated days | yes |

The fast tier runs against a **committed 348 KB fixture** -- 20,000 requests over
the morning peak, stored as two `.npz` files -- so it needs no raw data and runs
anywhere, CI included. The slow tier needs the 462 MB development slice and
skips automatically when it is absent.

The fast tier guards *structure* -- the invariants that break silently. Three of
them exist because a cost term turned out to be provably inert:

- **lambda is a no-op when idle vehicles outnumber requests.** It varies only by
  row, and a per-row constant cannot change an assignment where every row is
  matched. Found by sweeping midnight-to-6am and getting byte-identical rows.
- **charging urgency is a no-op without an explicit idle alternative.**
  `linear_sum_assignment` matches `min(rows, cols)`, so every charger filled
  every tick regardless of cost.
- **repositioning is a no-op when nothing is reachable.** A 600 s cap sits below
  the median inter-zone time at peak, so the policy had nowhere to go.

The slow tier holds the headline claims, several of which only develop over a
full day: batteries deplete and idle capacity accumulates on that timescale, and
a three-hour run seeded from a depleted fleet charges everything at once, which
reverses the naive-vs-joint ordering.

**The window start is load-bearing.** Truncating from midnight lands in the
demand trough where supply is loose -- exactly where lambda and charging urgency
are inert. A short scenario taken from there tests neither. The fast tier starts
at 08:00.

Identical configurations are memoised across tests; `JointCharging` at fleet
5000 was being re-simulated five separate times.

## Continuous integration

Every push builds and tests the Go service, then runs the fast tier and a
regression benchmark
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)). Both run on the
committed fixture, so CI never touches the 462 MB TLC parquet.

The benchmark measures eight configurations spanning greedy, batched,
repositioning and charging, and gates them by category:

| measure | gate | why |
|---|---|---|
| event counts, heap high-water, KPIs | **exact** | deterministic given a fixed seed and the fixture; any change is a real behaviour change |
| peak memory | **+15%** | far more stable than wall clock, and it is what actually killed long runs |
| runtime | **3x**, reported otherwise | shared runners vary 20-30% between identical runs |

**Runtime is deliberately not gated tightly.** A wall-clock threshold on a noisy
runner produces false failures until somebody disables it, and a disabled gate is
worse than a loose one. Nothing is lost by this: the 281-million-lookup problem
that cost 13x runtime would have been invisible to a timing gate on a shared
runner, and obvious in the event and memory counters. The heap high-water mark
is there for the same reason -- pre-loading two entries per request put it at
2.8 M on an 8-day run, which no timing threshold would have caught either.

```bash
uv run python scripts/15_benchmark.py           # compare against the baseline
uv run python scripts/15_benchmark.py --update  # re-record it, deliberately
```

## Reproducing

```bash
uv run python scripts/01_prepare_data.py    # raw parquet -> cached slice
uv run python scripts/02_build_matrix.py    # fit on train split
uv run python scripts/03_validate_matrix.py # test on holdout, write figure
uv run python scripts/04_run_v0.py          # greedy, fleet-size sweep, KPI table
uv run python scripts/05_v0_figure.py       # sweep + figure
uv run python scripts/06_frontier.py        # 6 windows x 6 lambdas, 37 runs
uv run python scripts/07_frontier_figure.py # the headline frontier
uv run python scripts/08_fleet_robustness.py # frontier vs fleet size, 36 runs
uv run python scripts/09_policy3.py         # repositioning, dumb vs oracle
uv run python scripts/13_policy4.py         # charging, naive vs joint solve
uv run python scripts/10_profile.py --policy greedy --tag after
uv run python scripts/11_memory.py --tag after   # peak RSS vs fleet x days
uv run python scripts/12_perf_figure.py     # before/after chart
uv run pytest -q                            # fast tier, 33 tests, ~10s, no raw data
uv run pytest -q --slow                     # all 41, ~67s, needs the slice
uv run python scripts/15_benchmark.py       # regression gate, ~10s
uv run python scripts/19_seed_intervals.py --tag fixed  # 5 seeds per headline claim
uv run python scripts/20_seed_report.py     # paired 95% intervals from those runs
uv run python scripts/14_make_ci_fixture.py # rebuild the committed fixture
uv run python scripts/18_build_eda.py       # regenerate the EDA notebook
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
```

## Layout

```
src/fleetsim/
  config.py              paths, scope, and every decision that is a number
  data/prepare.py        raw parquet -> cached slice + manifest
  world/travel_time.py   the matrix: fit, fallback hierarchy, lookup
  world/validate.py      holdout scoring against baselines
  sim/fleet.py           layer 3: vehicle state in parallel arrays
  sim/engine.py          layer 4: the event loop
  sim/metrics.py         layer 6: streaming KPI aggregation
  policy/base.py         layer 5: the interface, shaped for policy 4
  policy/greedy.py       policy 1: the baseline
  policy/batched.py      policy 2: batched min-cost assignment
  policy/repositioning.py policy 3: min-cost flow toward forecast demand
  world/forecast.py      dumb historical mean, and the oracle bound
  world/charging.py      charger siting by greedy k-median
  policy/charging.py     policy 4: naive threshold, and the joint solve
  policy/remote.py       policy 2, decided by the Go service over RPC
  fixture.py             the committed CI input
dispatchd/               the online dispatcher (Go)
  assign.go              Jonker-Volgenant, tested against brute force
  matrix.go              the shared travel-time binary format
  main.go                HTTP service
  experiment.py          layer 7: scenarios held constant across a sweep
```
