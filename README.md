# TankRoute

Deciding when to send a tanker to a customer's tank, how much to drop, and in
what order to drive — and then checking whether the resulting plan survives a
week that does not behave like the forecast.

This is the inventory-routing problem: one depot producing at a steady rate,
customers whose tanks drain continuously and must neither run dry nor overflow,
and a fleet that has to keep all of them supplied at the lowest total of
distance driven and stock held. It is the planning problem behind bulk delivery
of industrial gas, fuel and chemicals.

Two things are built here. An **optimiser**, in three versions, measured against
published results on a recognised benchmark. And a **digital twin**, which takes
the plan the optimiser committed to and replays it against consumption drawn
around the planned rate — because the benchmark assumes every customer drains
its tank at exactly the same rate every single period, and nothing does.

## Three findings

**Search is worth having.** On 32 benchmark
instances, simulated annealing comes within **12.4%** of
the published best-known cost on average, against
**51.1%** for the rule a planner would apply by
hand, and matches the published value exactly on
**2** of them.

**The clever selector lost, and not because it was slow.** The hyper-heuristic
was the method this project expected to win: it learns which moves are paying
off on the instance in front of it, and it has no temperature schedule to tune.
It came **15.2%** from best known against
annealing's **12.4%**, losing on
**45** of 64 instances
(Holm-adjusted *p* = 3.1e-05).
The obvious excuse is that adaptive selection costs time, so it takes fewer
steps. That was measured and ruled out: given **20,000** evaluated
plans each instead of equal seconds, annealing still wins
(13.8% against 15.9%,
Holm-adjusted *p* = 0.015). The
loss is in the choosing, not the clock — see below for what the selector does
differently and why it costs it.

**The plan that wins the benchmark is the dearest to run.** Tanks allowed to run
to exactly empty — which is what the data's own assumptions permit — book a
cost of **10,153** and
actually cost **21,558**, because
**22%** of customer-periods run dry and each
one sends a tanker out and back in a hurry. Requiring every tank to keep
**1** period
of cover looks **+37%** worse on paper
and comes out **-32%** cheaper in the
week, with stockouts down to **1.5%**.

So the honest answer to "which plan should we run" is not the one with the best
objective value. That is the kind of thing a planner needs to be told, and it is
why the twin is here rather than left as future work.

![Gap to published best-known cost by method and problem size](reports/method_gaps.png)

## How the three planners differ

All three are given the same ten low-level moves and the same wall clock —
max(5 s, customers / 5) per search, identical for every method — on the same instances, repeated over
3 independent seeds. The only difference is how a move
is chosen and whether the result is kept, so the comparison measures exactly
that and nothing else.

- **planner rule** — wait until a tank would otherwise run dry, give every such
  tank enough to get through the day, spend what capacity is left topping those
  same tanks up, then drive a sensible round. No search.
- **simulated annealing** — pick one of the ten moves uniformly at random,
  accept anything better, accept worse with a probability that cools to nothing.
- **hyper-heuristic** — learn online which of the ten moves is paying off on
  *this* instance and pick in proportion to that, with late-acceptance hill
  climbing deciding what to keep. It has no temperature schedule to tune, which
  is the point: a planner's problem changes shape every week.

| method | mean gap | median gap | best | worst | instances won | matched or beat published |
| --- | --- | --- | --- | --- | --- | --- |
| simulated annealing | 12.4% | 11.1% | +0.0% | 30.4% | 45 | 2 |
| hyper-heuristic | 15.2% | 13.3% | +3.3% | 38.3% | 19 | 0 |
| planner rule | 51.1% | 37.5% | +7.3% | 117.6% | 0 | 0 |

A negative "best" figure means a plan was found that costs less than the
published value for that instance. That is treated as a bug until the plan
passes the independent feasibility check, and there is a test that enforces it.

### Is the difference real

Each instance-and-fleet pair contributes one number per method, the mean gap
over seeds. A Friedman test over all three gives
*p* = 1.02e-22
(the methods do differ),
and the pairs are then compared with Wilcoxon signed-rank tests, Holm-corrected:

- simulated annealing against planner rule: median difference 29.75 percentage points, Holm-adjusted *p* = 0.0000 — **simulated annealing is closer**.
- planner rule against hyper-heuristic: median difference 27.71 percentage points, Holm-adjusted *p* = 0.0000 — **hyper-heuristic is closer**.
- simulated annealing against hyper-heuristic: median difference 1.98 percentage points, Holm-adjusted *p* = 0.0000 — **simulated annealing is closer**.

### Was it just slower? No

A search that spends longer choosing its next move takes fewer moves in a fixed
number of seconds, so a loss on the clock can mean either that it chose badly or
merely that it chose slowly. The first version of the selector here really did
lose for that reason — the library call it used to pick a move cost
twenty-six microseconds against two for doing the same thing by hand, and it was
getting barely half as many evaluations as uniform selection. That was a bug in
this code, not a finding about hyper-heuristics, and it was fixed.

With it fixed, the comparison was repeated counting **evaluated plans instead
of seconds**: 20,000 each, on 24
instance-and-fleet pairs.

| method | mean gap | median gap | best | worst | instances won | matched or beat published |
| --- | --- | --- | --- | --- | --- | --- |
| simulated annealing | 13.8% | 13.0% | +4.0% | 28.2% | 17 | 0 |
| hyper-heuristic | 15.9% | 13.6% | +5.4% | 29.3% | 7 | 0 |

Median difference 1.55
percentage points in annealing's favour, Holm-adjusted
*p* = 0.015. The two methods
spent almost identical wall clock doing it
(5.2 s against
5.2 s), so the selector is no longer paying a
speed penalty — and it still loses.

The explanation that survives is in the move counts below: the selector
concentrates. Credit flows to whatever is improving the plan now, and on this
problem that is overwhelmingly the route-reordering move, which tidies what is
already there rather than changing which customer is visited when. Uniform
selection keeps spending a fixed share of its budget on the disruptive moves
whether or not they are currently paying, and on a problem whose structure has
to change before it can improve, that undirected spending is worth more than it
looks.

### Where search is worth its time

| customers | simulated annealing | hyper-heuristic | planner rule |
| --- | --- | --- | --- |
| 5 | 4.7% | 8.6% | 19.6% |
| 10 | 12.2% | 15.5% | 40.7% |
| 15 | 10.5% | 13.6% | 50.6% |
| 20 | 14.8% | 17.8% | 52.8% |
| 25 | 16.2% | 18.9% | 62.0% |
| 30 | 14.3% | 15.0% | 54.2% |
| 35 | 9.5% | 13.0% | 65.4% |
| 40 | 18.0% | 24.2% | 64.3% |
| 45 | 13.0% | 15.8% | 68.6% |
| 50 | 12.5% | 10.6% | 60.2% |

| family | simulated annealing | hyper-heuristic | planner rule |
| --- | --- | --- | --- |
| `highcost_H3` | 6.5% | 8.8% | 32.3% |
| `highcost_H6` | 10.4% | 10.0% | 25.3% |
| `lowcost_H3` | 16.1% | 22.2% | 86.2% |
| `lowcost_H6` | 18.2% | 19.2% | 49.9% |

The searches ran 384 times in total, averaging
24,144 evaluated plans and
34,497 attempted moves per run — a move is allowed
to decline when there is nothing for it to do, and a declined move costs time
without producing a plan to evaluate.

## What the twin adds

The optimiser hands over fixed visit days and fixed drop quantities. The twin
runs that plan through 200 plausible weeks in which each customer's consumption
is drawn around its planned rate, and charges what a depot actually pays: a dry
tank costs an emergency out-and-back run, a tanker that arrives at a tank which
cannot take the load pays for the trip and carries the rest home, and inventory
is charged on what is really in the tanks.

| periods of cover | cost the plan claims | cost the week incurs | customer-periods run dry | loads that would not fit |
| --- | --- | --- | --- | --- |
| 0 | 10,153 | 21,558 | 21.7% | 27.1% |
| 0.25 | 13,582 | 15,742 | 3.9% | 16.4% |
| 0.5 | 13,603 | 15,116 | 2.8% | 16.6% |
| 1 | 13,951 | 14,746 | 1.5% | 22.8% |

![Paper cost against realised cost, and reliability against consumption spread](reports/reliability.png)

The second panel is the one to read before trusting any plan: the
zero-cover plan's failure rate does not creep up as consumption gets less
predictable, it is already most of the way up at the smallest spread tested.
A plan with no slack does not degrade gracefully.

## What the selector learned

| low-level heuristic | simulated annealing | hyper-heuristic |
| --- | --- | --- |
| `two_opt` | 42.4% | 56.3% |
| `ruin_customer` | 20.6% | 19.2% |
| `resize_quantity` | 17.4% | 15.9% |
| `move_visit` | 6.6% | 5.6% |
| `split_route` | 7.8% | 2.2% |
| `swap_between_vehicles` | 2.9% | 0.3% |
| `shift_quantity` | 0.8% | 0.3% |
| `insert_visit` | 1.0% | 0.2% |
| `remove_visit` | 0.5% | 0.1% |
| `repair_stockout` | 0.0% | 0.0% |

Given an identical toolbox, the two searches end up relying on different moves.
The selector puts **56%**
of its accepted moves into reordering a route against annealing's
**42%**, and nearly
abandons the moves that change *which* customer is served *when*. That is the
mechanism behind the result above: reordering reliably shaves a little distance,
so it earns credit, while a move that must first make the plan worse to make it
better earns none — and on this problem the plan has to get worse before it gets
much better.

One move is worth singling out. `repair_stockout`, which finds the tank that runs
dry first and puts a delivery in before it does, was written to be the engine of
the search and is used by neither method: both start from the planner rule, which
is already legal, so there is usually no stockout to repair. It was kept, and this
is said here rather than quietly dropped, because the move that was expected to
matter not mattering is a result about the problem — the hard part is not
reaching a legal plan, it is paying less for one.

![Share of accepted moves by low-level heuristic](reports/heuristic_use.png)

## Reading the code

| file | what it holds |
| --- | --- |
| `src/tankroute/instances.py` | fetching and parsing the benchmark, the published reference values, and the two conventions that have to be right |
| `src/tankroute/model.py` | what a plan is, when it is legal, what it costs — all derived from the routes, so a solver can be wrong about the decision but never about the arithmetic |
| `src/tankroute/heuristics.py` | the ten low-level moves, shared by every search |
| `src/tankroute/search.py` | the planner rule, simulated annealing, the selection hyper-heuristic |
| `src/tankroute/twin.py` | replaying a committed plan against consumption that does not match the forecast |
| `src/tankroute/experiment.py` | the experiments and the rules for reading them, fixed before any number was looked at |
| `tests/` | 6 test modules covering the arithmetic, the moves, the searches, the twin and the statistics |

## Two conventions that had to be right

The benchmark comes with published costs, which makes it possible to check the
model rather than trust it. Two details decide whether the comparison means
anything, and both were caught by numbers that were impossible rather than by
reading carefully enough the first time.

**Distances are rounded.** The instance documentation defines travel cost as the
Euclidean distance rounded to the nearest integer. Left unrounded, every plan
comes out a few per cent cheaper than the published figures, which reads as an
improvement and is not one.

**Adding vehicles splits the load.** The published multi-vehicle results share
one vehicle's capacity across the fleet, which is why the published cost *rises*
as vehicles are added: the same product moves in more, smaller rounds. Under the
other reading, a two-vehicle plan came out cheaper than the proven
single-vehicle optimum — which is impossible, and is how the convention was
found.

With both fixed, the search reproduces a published best-known value **exactly**
on 2 instance-and-fleet pairs — `highcost_H3/abs1n5` with 2 vehicles, `lowcost_H3/abs1n5` with 2 vehicles — and across all
576 runs **no plan ever came in below a published value**, the lowest
gap anywhere being 0.0000%. That matters more than the matches
do. A cost function that is slightly too permissive produces apparent
improvements on a published benchmark, which is what a wrong model looks like
from the inside; a floor that holds at exactly zero across every instance is the
evidence that it is not happening here. Every plan reported was also checked
against an independent feasibility test, and 0 of
576 failed it.

## Running it

```bash
./scripts/run_all.sh
```

That builds the environment, downloads the benchmark, runs the tests, runs every
experiment, and regenerates the figures and this README. The searches are wall
clock bounded, so repeating the run gives the same conclusions rather than the
same digits. On a 2018 four-core laptop the whole thing takes about an hour.

Individually:

```bash
tankroute fetch   # download the instances and the published reference values
tankroute run     # every experiment, writing reports/
tankroute show    # print the report
pytest tests -q
```

The benchmark itself is not committed — `data/` is downloaded on demand. The
contents of `reports/` are committed, because the README is generated from them
and a reader should be able to check a figure here against the run that produced
it without having to spend an hour reproducing it first.

## What this does not do

- The subset is the first replicate at each size in each family,
  32 of the 160
  available, so the run finishes on a laptop in under an hour. The choice is by
  position, not by result.
- The searches get seconds, not the hours the published best-known values were
  given. The gap figures should be read as what a planner can have before the
  shift starts, not as a claim about the methods' best possible performance.
- Fleet sizes are two and three vehicles, the sizes with published reference
  values.
- The twin's consumption spread, the cost of an emergency run and the one period
  of cover an emergency drop buys are stated parameters, not measurements from
  any real depot. Every reported figure is given across a range of the spread,
  and the zero-spread case reproduces the benchmark exactly as a control.
- A real fleet drives roads and works shifts. These instances have neither road
  distances nor driver hours, and nothing here pretends otherwise.

## Data

Archetti, C., Bertazzi, L., Laporte, G. and Speranza, M.G. multi-vehicle inventory-routing instances, distributed through the instance library of Leandro C. Coelho at leandro-coelho.com/instances/inventory-routing/.

The archive carries the instances, the documentation defining the cost
convention, and tables of published results. Families used:
`highcost_H3`, `highcost_H6`, `lowcost_H3`, `lowcost_H6` —
routing cost high or low, planning horizon three or six periods.
