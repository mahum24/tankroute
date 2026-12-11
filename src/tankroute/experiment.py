"""The experiments, and the rules for reading them.

Two questions are asked, and the way each is settled is fixed here before any
number is looked at.

**Does choosing moves intelligently pay?** Every solver gets the same low-level
heuristics and the same wall clock on the same instances, repeated over
independent seeds. Methods are then compared on their gap to the published
best-known cost, paired by instance, with a Friedman test over all three and
Wilcoxon signed-rank tests between pairs, Holm-corrected. A difference that does
not survive that is reported as no difference, however much nicer the mean looks.

**Does the benchmark's own answer survive contact with reality?** The optimiser
is re-run with each tank required to hold a stated number of periods of cover,
and every resulting plan is replayed in the twin. The reported curve is the
trade-off a planner actually faces: paper cost against what the week costs.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import instances as inst
from . import twin
from .search import SOLVERS, Result

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

#: Fleet sizes with published multi-vehicle reference values.
FLEETS = (2, 3)

#: Independent repeats of every stochastic solver.
SEEDS = (0, 1, 2)

#: Methods under test. ``greedy`` is deterministic but is run under every seed
#: anyway so the table is read the same way for all three.
METHODS = ("greedy", "anneal", "hyper")

#: Periods of cover a tank is required to keep, for the reliability experiment.
#: Zero is the benchmark's own assumption and is the control.
SAFETY_LEVELS = (0.0, 0.25, 0.5, 1.0)

#: Consumption spreads the twin is run at. Zero reproduces the benchmark.
SPREADS = (0.0, 0.1, 0.25, 0.4)

#: Significance level for the paired tests.
ALPHA = 0.05

#: Plans each search may evaluate in the equal-evaluations experiment. Fixed
#: rather than scaled, because the question there is which search uses a step
#: better, not how many steps a problem needs.
EVALUATION_BUDGET = 20_000


def budget(instance: inst.Instance) -> float:
    """Wall clock each search gets, in seconds.

    Scaled with the number of customers rather than fixed, because a budget
    generous for five tanks tells you nothing about fifty. Every method on a
    given instance gets exactly the same figure.
    """
    return max(5.0, instance.n_customers / 5.0)


def subset() -> list[tuple[str, str]]:
    """The instances used: the first replicate at every size in every family.

    The benchmark holds five replicates per size; one is taken so that the run
    finishes on a laptop in under an hour, and the choice is made by position
    rather than by result so it cannot flatter anything.
    """
    out: list[tuple[str, str]] = []
    for family in inst.FAMILIES:
        names = sorted(
            {path.stem for path in (inst.INSTANCE_DIR / family).glob("abs1n*.dat")},
            key=lambda stem: int(stem.split("n")[1]),
        )
        out.extend((family, name) for name in names)
    return out


@dataclass
class Row:
    method: str
    family: str
    instance: str
    customers: int
    horizon: int
    fleet: int
    seed: int
    cost: float
    routing: float
    holding: float
    feasible: bool
    best_known: float
    gap: float
    iterations: int
    evaluations: int
    seconds: float


def _row(result: Result, instance: inst.Instance, reference: float) -> Row:
    return Row(
        method=result.method,
        family=result.family,
        instance=result.instance,
        customers=instance.n_customers,
        horizon=instance.horizon,
        fleet=result.fleet,
        seed=result.seed,
        cost=result.cost,
        routing=result.routing,
        holding=result.holding,
        feasible=result.feasible,
        best_known=reference,
        gap=100.0 * (result.cost - reference) / reference,
        iterations=result.iterations,
        evaluations=result.evaluations,
        seconds=result.seconds,
    )


def run_methods(progress=print) -> pd.DataFrame:
    """Every method, instance, fleet and seed. The main experiment."""
    reference = inst.best_known()
    rows: list[Row] = []
    work = list(itertools.product(subset(), FLEETS, METHODS, SEEDS))
    started = time.perf_counter()

    for index, ((family, name), fleet, method, seed) in enumerate(work, start=1):
        instance = inst.load(name, family)
        result = SOLVERS[method](instance, fleet, seed=seed, seconds=budget(instance))
        rows.append(_row(result, instance, reference[(family, name, fleet)]))
        if index % 24 == 0 or index == len(work):
            elapsed = time.perf_counter() - started
            progress(
                f"  {index}/{len(work)} done, {elapsed / 60:.1f} min elapsed, "
                f"{elapsed / index * (len(work) - index) / 60:.1f} min left"
            )
    return pd.DataFrame([asdict(row) for row in rows])


def compare(frame: pd.DataFrame) -> dict:
    """Which method wins, and whether the win is real.

    Each instance-and-fleet pair contributes one number per method: the mean gap
    over seeds. Those paired samples are what the tests see.
    """
    wide = (
        frame.groupby(["family", "instance", "fleet", "method"])["gap"]
        .mean()
        .unstack("method")
        .dropna()
    )
    summary = {
        "instances_paired": int(len(wide)),
        "mean_gap": {m: float(wide[m].mean()) for m in wide.columns},
        "median_gap": {m: float(wide[m].median()) for m in wide.columns},
        "best_gap": {m: float(wide[m].min()) for m in wide.columns},
        "worst_gap": {m: float(wide[m].max()) for m in wide.columns},
        "wins": {
            m: int((wide.idxmin(axis=1) == m).sum()) for m in wide.columns
        },
        "matched_or_beat_published": {
            m: int((wide[m] <= 1e-9).sum()) for m in wide.columns
        },
    }

    if len(wide.columns) >= 3:
        statistic, p_value = stats.friedmanchisquare(*[wide[m] for m in wide.columns])
        if not np.isfinite(p_value):
            # Every method scored identically on every instance, so the test
            # statistic is undefined. That is the strongest possible tie, not a
            # missing result, and is reported as one.
            statistic, p_value = 0.0, 1.0
        summary["friedman"] = {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "methods_differ": bool(p_value < ALPHA),
        }
    else:
        # Friedman needs three or more methods. With two there is nothing for it
        # to add over the paired test below, so it is recorded as not applicable
        # rather than faked with a placeholder p-value that would read as a
        # result.
        summary["friedman"] = {
            "statistic": None,
            "p_value": None,
            "methods_differ": None,
            "note": "not applicable: Friedman needs three or more methods",
        }

    pairs = []
    for a, b in itertools.combinations(wide.columns, 2):
        difference = wide[a] - wide[b]
        median = float(difference.median())
        if median < 0:
            better = a
        elif median > 0:
            better = b
        else:
            better = None
        if np.allclose(difference, 0.0):
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "p_value": 1.0,
                    "median_difference": 0.0,
                    "lower_gap": None,
                }
            )
            continue
        _, raw = stats.wilcoxon(wide[a], wide[b])
        pairs.append(
            {
                "a": a,
                "b": b,
                "p_value": float(raw),
                # ``a`` minus ``b``, in percentage points of gap, so a negative
                # number means ``a`` is the closer of the two to the published
                # value. ``lower_gap`` names that method so the sign cannot be
                # read the wrong way round.
                "median_difference": median,
                "lower_gap": better,
            }
        )
    order = np.argsort([pair["p_value"] for pair in pairs])
    remaining = len(pairs)
    running = 0.0
    for rank, position in enumerate(order):
        adjusted = min(1.0, pairs[position]["p_value"] * (remaining - rank))
        running = max(running, adjusted)
        pairs[position]["holm_p_value"] = running
        pairs[position]["significant"] = bool(running < ALPHA)
    summary["pairwise"] = pairs

    summary["by_size"] = {
        str(size): {m: float(group[m].mean()) for m in wide.columns}
        for size, group in wide.join(
            frame.groupby(["family", "instance", "fleet"])["customers"].first()
        ).groupby("customers")
    }
    summary["by_family"] = {
        family: {m: float(group[m].mean()) for m in wide.columns}
        for family, group in wide.groupby("family")
    }
    return summary


def run_equal_evaluations(progress=print) -> pd.DataFrame:
    """The same comparison again, counting evaluated plans instead of seconds.

    Under a wall clock a search that spends longer per step takes fewer steps,
    so a loss can mean either that it chose badly or merely that it chose
    slowly. Giving both searches the same number of evaluated plans separates
    the two. Both results are reported; neither is the single true answer,
    because a planner's budget really is a clock and a researcher's question
    really is about the choosing.
    """
    reference = inst.best_known()
    rows: list[Row] = []
    chosen = [
        (family, name)
        for family, name in subset()
        if int(name.split("n")[1]) in (10, 20, 30)
    ]
    work = list(itertools.product(chosen, FLEETS, ("anneal", "hyper"), SEEDS))
    started = time.perf_counter()

    for index, ((family, name), fleet, method, seed) in enumerate(work, start=1):
        instance = inst.load(name, family)
        result = SOLVERS[method](
            instance, fleet, seed=seed, evaluations=EVALUATION_BUDGET
        )
        rows.append(_row(result, instance, reference[(family, name, fleet)]))
        if index % 24 == 0 or index == len(work):
            elapsed = time.perf_counter() - started
            progress(f"  {index}/{len(work)} done, {elapsed / 60:.1f} min elapsed")
    return pd.DataFrame([asdict(row) for row in rows])


def run_reliability(method: str = "hyper", progress=print) -> pd.DataFrame:
    """Solve under each safety-stock rule, then replay every plan in the twin."""
    rows = []
    chosen = [
        (family, name)
        for family, name in subset()
        if int(name.split("n")[1]) in (10, 20, 30)
    ]
    work = list(itertools.product(chosen, SAFETY_LEVELS, SEEDS))
    started = time.perf_counter()

    for index, ((family, name), safety, seed) in enumerate(work, start=1):
        base = inst.load(name, family)
        instance = inst.with_safety_stock(base, safety)
        result = SOLVERS[method](instance, 2, seed=seed, seconds=budget(base))
        for spread in SPREADS:
            outcome = twin.simulate(
                result.plan, twin.Weather(spread=spread, trials=200, seed=seed)
            )
            rows.append(
                {
                    "family": family,
                    "instance": name,
                    "customers": base.n_customers,
                    "safety_periods": safety,
                    "spread": spread,
                    "seed": seed,
                    "feasible": result.feasible,
                    "planned_cost": outcome.planned_cost,
                    "realised_cost": outcome.realised_cost,
                    "stockout_rate": outcome.stockout_rate,
                    "short_drop_rate": outcome.short_drop_rate,
                    "returned_volume": outcome.returned_volume,
                    "emergency_distance": outcome.emergency_distance,
                }
            )
        if index % 12 == 0 or index == len(work):
            elapsed = time.perf_counter() - started
            progress(
                f"  {index}/{len(work)} done, {elapsed / 60:.1f} min elapsed, "
                f"{elapsed / index * (len(work) - index) / 60:.1f} min left"
            )
    return pd.DataFrame(rows)


def reliability_summary(frame: pd.DataFrame) -> dict:
    """The planner's trade-off, and the spread at which the benchmark plan fails."""
    live = frame[frame["spread"] > 0]
    curve = (
        live.groupby("safety_periods")[
            ["planned_cost", "realised_cost", "stockout_rate", "short_drop_rate"]
        ]
        .mean()
        .reset_index()
    )
    control = frame[frame["spread"] == 0].groupby("safety_periods")["realised_cost"].mean()
    baseline = curve[curve["safety_periods"] == 0.0].iloc[0]
    cheapest = curve.loc[curve["realised_cost"].idxmin()]

    return {
        "curve": curve.to_dict("records"),
        "deterministic_cost": {str(k): float(v) for k, v in control.items()},
        "benchmark_plan": {
            "safety_periods": 0.0,
            "planned_cost": float(baseline["planned_cost"]),
            "realised_cost": float(baseline["realised_cost"]),
            "stockout_rate": float(baseline["stockout_rate"]),
        },
        "best_in_practice": {
            "safety_periods": float(cheapest["safety_periods"]),
            "planned_cost": float(cheapest["planned_cost"]),
            "realised_cost": float(cheapest["realised_cost"]),
            "stockout_rate": float(cheapest["stockout_rate"]),
        },
        "paper_cost_increase_pct": float(
            100.0 * (cheapest["planned_cost"] - baseline["planned_cost"]) / baseline["planned_cost"]
        ),
        "real_cost_change_pct": float(
            100.0 * (cheapest["realised_cost"] - baseline["realised_cost"]) / baseline["realised_cost"]
        ),
        "by_spread": (
            frame.groupby(["spread", "safety_periods"])[["realised_cost", "stockout_rate"]]
            .mean()
            .reset_index()
            .to_dict("records")
        ),
    }


def run_credit(progress=print) -> pd.DataFrame:
    """Which low-level heuristics the hyper-heuristic ended up relying on.

    A selection hyper-heuristic is only interesting if it selects. This records,
    per instance, the share of accepted moves each heuristic contributed under
    adaptive selection and under the uniform selection that annealing uses, so
    the claim that it learns something instance-specific is checkable rather
    than asserted.
    """
    rows = []
    chosen = [
        (family, name)
        for family, name in subset()
        if int(name.split("n")[1]) in (10, 30)
    ]
    work = list(itertools.product(chosen, ("hyper", "anneal"), SEEDS))
    started = time.perf_counter()

    for index, ((family, name), method, seed) in enumerate(work, start=1):
        instance = inst.load(name, family)
        result = SOLVERS[method](instance, 2, seed=seed, seconds=budget(instance))
        total = sum(result.accepted.values()) or 1
        for heuristic, count in result.accepted.items():
            rows.append(
                {
                    "method": method,
                    "family": family,
                    "instance": name,
                    "customers": instance.n_customers,
                    "seed": seed,
                    "heuristic": heuristic,
                    "accepted": count,
                    "share": count / total,
                    "credit": result.credit.get(heuristic, float("nan")),
                }
            )
        if index % 12 == 0 or index == len(work):
            elapsed = time.perf_counter() - started
            progress(f"  {index}/{len(work)} done, {elapsed / 60:.1f} min elapsed")
    return pd.DataFrame(rows)


def credit_summary(frame: pd.DataFrame) -> dict:
    share = (
        frame.groupby(["method", "heuristic"])["share"].mean().unstack("method")
    )
    return {
        "accepted_share": {
            method: share[method].sort_values(ascending=False).to_dict()
            for method in share.columns
        },
        "most_used": {
            method: str(share[method].idxmax()) for method in share.columns
        },
        "spread_of_reliance": {
            method: float(share[method].max() - share[method].min())
            for method in share.columns
        },
    }


def main(progress=print) -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)
    progress("searching: method comparison")
    methods = run_methods(progress)
    methods.to_csv(REPORTS / "method_runs.csv", index=False)

    progress("simulating: reliability under real consumption")
    reliability = run_reliability(progress=progress)
    reliability.to_csv(REPORTS / "reliability_runs.csv", index=False)

    progress("searching again: equal evaluations instead of equal seconds")
    equal = run_equal_evaluations(progress)
    equal.to_csv(REPORTS / "equal_evaluation_runs.csv", index=False)

    progress("profiling: which moves the selector came to rely on")
    credit = run_credit(progress)
    credit.to_csv(REPORTS / "credit_runs.csv", index=False)

    report = {
        "benchmark": {
            "citation": inst.CITATION,
            "families": list(inst.FAMILIES),
            "instances_available": len(inst.available()),
            "instances_used": len(subset()),
            "fleets": list(FLEETS),
            "seeds": list(SEEDS),
            "budget_rule": "max(5 s, customers / 5) per search, identical for every method",
        },
        "methods": compare(methods),
        "equal_evaluations": {
            "budget": EVALUATION_BUDGET,
            **compare(equal),
            "mean_seconds": {
                method: float(group["seconds"].mean())
                for method, group in equal.groupby("method")
            },
        },
        "reliability": reliability_summary(reliability),
        "heuristics": credit_summary(credit),
    }
    (REPORTS / "report.json").write_text(json.dumps(report, indent=2))
    return report
