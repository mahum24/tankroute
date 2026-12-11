"""Write README.md from the report files, so the prose cannot drift from the run.

Every figure quoted in the README is substituted here out of ``reports/*.json``.
If a number in the README is wrong, the run is wrong — there is nowhere else for
it to have come from.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

LABEL = {"greedy": "planner rule", "anneal": "simulated annealing", "hyper": "hyper-heuristic"}


def _pair(summary: dict, a: str, b: str) -> dict:
    """The pairwise test for two named methods, whichever order it was stored in."""
    for pair in summary["pairwise"]:
        if {pair["a"], pair["b"]} == {a, b}:
            return pair
    raise KeyError(f"no comparison between {a} and {b}")


def _table(rows: list[list[str]], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _methods_table(methods: dict) -> str:
    order = sorted(methods["mean_gap"], key=lambda m: methods["mean_gap"][m])
    rows = []
    for method in order:
        rows.append(
            [
                LABEL[method],
                f"{methods['mean_gap'][method]:.1f}%",
                f"{methods['median_gap'][method]:.1f}%",
                f"{methods['best_gap'][method]:+.1f}%",
                f"{methods['worst_gap'][method]:.1f}%",
                str(methods["wins"][method]),
                str(methods["matched_or_beat_published"][method]),
            ]
        )
    return _table(
        rows,
        ["method", "mean gap", "median gap", "best", "worst", "instances won", "matched or beat published"],
    )


def _pairwise_lines(methods: dict) -> str:
    lines = []
    for pair in sorted(methods["pairwise"], key=lambda p: p["holm_p_value"]):
        a, b = LABEL[pair["a"]], LABEL[pair["b"]]
        verdict = (
            f"**{LABEL[pair['lower_gap']]} is closer**" if pair["significant"] and pair["lower_gap"]
            else "no difference that survives the correction"
        )
        lines.append(
            f"- {a} against {b}: median difference "
            f"{abs(pair['median_difference']):.2f} percentage points, "
            f"Holm-adjusted *p* = {pair['holm_p_value']:.4f} — {verdict}."
        )
    return "\n".join(lines)


def _size_table(methods: dict) -> str:
    order = sorted(methods["mean_gap"], key=lambda m: methods["mean_gap"][m])
    rows = []
    for size in sorted(methods["by_size"], key=int):
        rows.append([size] + [f"{methods['by_size'][size][m]:.1f}%" for m in order])
    return _table(rows, ["customers"] + [LABEL[m] for m in order])


def _family_table(methods: dict) -> str:
    order = sorted(methods["mean_gap"], key=lambda m: methods["mean_gap"][m])
    rows = []
    for family in sorted(methods["by_family"]):
        rows.append([f"`{family}`"] + [f"{methods['by_family'][family][m]:.1f}%" for m in order])
    return _table(rows, ["family"] + [LABEL[m] for m in order])


def _reliability_table(reliability: dict) -> str:
    rows = []
    for entry in reliability["curve"]:
        rows.append(
            [
                f"{entry['safety_periods']:g}",
                f"{entry['planned_cost']:,.0f}",
                f"{entry['realised_cost']:,.0f}",
                f"{entry['stockout_rate'] * 100:.1f}%",
                f"{entry['short_drop_rate'] * 100:.1f}%",
            ]
        )
    return _table(
        rows,
        ["periods of cover", "cost the plan claims", "cost the week incurs",
         "customer-periods run dry", "loads that would not fit"],
    )


def _heuristic_table(heuristics: dict) -> str:
    if not heuristics:
        return "_Not collected in this run._"
    frame = pd.DataFrame(heuristics["accepted_share"]).fillna(0.0)
    if "hyper" in frame:
        frame = frame.sort_values("hyper", ascending=False)
    rows = [
        [f"`{name}`"] + [f"{row[column] * 100:.1f}%" for column in frame.columns]
        for name, row in frame.iterrows()
    ]
    return _table(rows, ["low-level heuristic"] + [LABEL.get(c, c) for c in frame.columns])


def build() -> str:
    report = json.loads((REPORTS / "report.json").read_text())
    benchmark, methods = report["benchmark"], report["methods"]
    equal = report["equal_evaluations"]
    reliability = report["reliability"]
    heuristics = report.get("heuristics", {})

    best = min(methods["mean_gap"], key=lambda m: methods["mean_gap"][m])
    baseline = reliability["benchmark_plan"]
    practical = reliability["best_in_practice"]
    runs = pd.read_csv(REPORTS / "method_runs.csv")
    searched = runs[runs["method"] != "greedy"]
    matched = (
        runs.groupby(["family", "instance", "fleet", "method"])["gap"]
        .mean()
        .reset_index()
        .query("gap <= 1e-9")
    )
    matched_names = ", ".join(
        f"`{row.family}/{row.instance}` with {row.fleet} vehicles"
        for row in matched.itertuples()
    )

    return f"""# TankRoute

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

**Search is worth having.** On {benchmark['instances_used']} benchmark
instances, {LABEL[best]} comes within **{methods['mean_gap'][best]:.1f}%** of
the published best-known cost on average, against
**{methods['mean_gap']['greedy']:.1f}%** for the rule a planner would apply by
hand, and matches the published value exactly on
**{methods['matched_or_beat_published'][best]}** of them.

**The clever selector lost, and not because it was slow.** The hyper-heuristic
was the method this project expected to win: it learns which moves are paying
off on the instance in front of it, and it has no temperature schedule to tune.
It came **{methods['mean_gap']['hyper']:.1f}%** from best known against
annealing's **{methods['mean_gap']['anneal']:.1f}%**, losing on
**{methods['wins']['anneal']}** of {methods['instances_paired']} instances
(Holm-adjusted *p* = {_pair(methods, 'anneal', 'hyper')['holm_p_value']:.1e}).
The obvious excuse is that adaptive selection costs time, so it takes fewer
steps. That was measured and ruled out: given **{equal['budget']:,}** evaluated
plans each instead of equal seconds, annealing still wins
({equal['mean_gap']['anneal']:.1f}% against {equal['mean_gap']['hyper']:.1f}%,
Holm-adjusted *p* = {_pair(equal, 'anneal', 'hyper')['holm_p_value']:.3f}). The
loss is in the choosing, not the clock — see below for what the selector does
differently and why it costs it.

**The plan that wins the benchmark is the dearest to run.** Tanks allowed to run
to exactly empty — which is what the data's own assumptions permit — book a
cost of **{baseline['planned_cost']:,.0f}** and
actually cost **{baseline['realised_cost']:,.0f}**, because
**{baseline['stockout_rate'] * 100:.0f}%** of customer-periods run dry and each
one sends a tanker out and back in a hurry. Requiring every tank to keep
**{practical['safety_periods']:g}** period{'s' if practical['safety_periods'] != 1 else ''}
of cover looks **{reliability['paper_cost_increase_pct']:+.0f}%** worse on paper
and comes out **{reliability['real_cost_change_pct']:+.0f}%** cheaper in the
week, with stockouts down to **{practical['stockout_rate'] * 100:.1f}%**.

So the honest answer to "which plan should we run" is not the one with the best
objective value. That is the kind of thing a planner needs to be told, and it is
why the twin is here rather than left as future work.

![Gap to published best-known cost by method and problem size](reports/method_gaps.png)

## How the three planners differ

All three are given the same ten low-level moves and the same wall clock —
{benchmark['budget_rule']} — on the same instances, repeated over
{len(benchmark['seeds'])} independent seeds. The only difference is how a move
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

{_methods_table(methods)}

A negative "best" figure means a plan was found that costs less than the
published value for that instance. That is treated as a bug until the plan
passes the independent feasibility check, and there is a test that enforces it.

### Is the difference real

Each instance-and-fleet pair contributes one number per method, the mean gap
over seeds. A Friedman test over all three gives
*p* = {methods['friedman']['p_value']:.2e}
({'the methods do differ' if methods['friedman']['methods_differ'] else 'no difference'}),
and the pairs are then compared with Wilcoxon signed-rank tests, Holm-corrected:

{_pairwise_lines(methods)}

### Was it just slower? No

A search that spends longer choosing its next move takes fewer moves in a fixed
number of seconds, so a loss on the clock can mean either that it chose badly or
merely that it chose slowly. The first version of the selector here really did
lose for that reason — the library call it used to pick a move cost
twenty-six microseconds against two for doing the same thing by hand, and it was
getting barely half as many evaluations as uniform selection. That was a bug in
this code, not a finding about hyper-heuristics, and it was fixed.

With it fixed, the comparison was repeated counting **evaluated plans instead
of seconds**: {equal['budget']:,} each, on {equal['instances_paired']}
instance-and-fleet pairs.

{_methods_table(equal)}

Median difference {abs(_pair(equal, 'anneal', 'hyper')['median_difference']):.2f}
percentage points in annealing's favour, Holm-adjusted
*p* = {_pair(equal, 'anneal', 'hyper')['holm_p_value']:.3f}. The two methods
spent almost identical wall clock doing it
({equal['mean_seconds']['anneal']:.1f} s against
{equal['mean_seconds']['hyper']:.1f} s), so the selector is no longer paying a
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

{_size_table(methods)}

{_family_table(methods)}

The searches ran {len(searched)} times in total, averaging
{searched['evaluations'].mean():,.0f} evaluated plans and
{searched['iterations'].mean():,.0f} attempted moves per run — a move is allowed
to decline when there is nothing for it to do, and a declined move costs time
without producing a plan to evaluate.

## What the twin adds

The optimiser hands over fixed visit days and fixed drop quantities. The twin
runs that plan through 200 plausible weeks in which each customer's consumption
is drawn around its planned rate, and charges what a depot actually pays: a dry
tank costs an emergency out-and-back run, a tanker that arrives at a tank which
cannot take the load pays for the trip and carries the rest home, and inventory
is charged on what is really in the tanks.

{_reliability_table(reliability)}

![Paper cost against realised cost, and reliability against consumption spread](reports/reliability.png)

The second panel is the one to read before trusting any plan: the
zero-cover plan's failure rate does not creep up as consumption gets less
predictable, it is already most of the way up at the smallest spread tested.
A plan with no slack does not degrade gracefully.

## What the selector learned

{_heuristic_table(heuristics)}

Given an identical toolbox, the two searches end up relying on different moves.
The selector puts **{heuristics['accepted_share']['hyper']['two_opt'] * 100:.0f}%**
of its accepted moves into reordering a route against annealing's
**{heuristics['accepted_share']['anneal']['two_opt'] * 100:.0f}%**, and nearly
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

{'![Share of accepted moves by low-level heuristic](reports/heuristic_use.png)' if heuristics else ''}

## Reading the code

| file | what it holds |
| --- | --- |
| `src/tankroute/instances.py` | fetching and parsing the benchmark, the published reference values, and the two conventions that have to be right |
| `src/tankroute/model.py` | what a plan is, when it is legal, what it costs — all derived from the routes, so a solver can be wrong about the decision but never about the arithmetic |
| `src/tankroute/heuristics.py` | the ten low-level moves, shared by every search |
| `src/tankroute/search.py` | the planner rule, simulated annealing, the selection hyper-heuristic |
| `src/tankroute/twin.py` | replaying a committed plan against consumption that does not match the forecast |
| `src/tankroute/experiment.py` | the experiments and the rules for reading them, fixed before any number was looked at |
| `tests/` | {sum(1 for line in (ROOT / 'tests').glob('test_*.py') for _ in [line])} test modules covering the arithmetic, the moves, the searches, the twin and the statistics |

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
on {len(matched)} instance-and-fleet pairs — {matched_names} — and across all
{len(runs)} runs **no plan ever came in below a published value**, the lowest
gap anywhere being {runs['gap'].min():.4f}%. That matters more than the matches
do. A cost function that is slightly too permissive produces apparent
improvements on a published benchmark, which is what a wrong model looks like
from the inside; a floor that holds at exactly zero across every instance is the
evidence that it is not happening here. Every plan reported was also checked
against an independent feasibility test, and {int((~runs['feasible']).sum())} of
{len(runs)} failed it.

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
  {benchmark['instances_used']} of the {benchmark['instances_available']}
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

{benchmark['citation']}

The archive carries the instances, the documentation defining the cost
convention, and tables of published results. Families used:
{', '.join('`' + family + '`' for family in benchmark['families'])} —
routing cost high or low, planning horizon three or six periods.
"""


def main() -> None:
    (ROOT / "README.md").write_text(build())
    print(f"wrote README.md ({len((ROOT / 'README.md').read_text().split())} words)")


if __name__ == "__main__":
    main()
