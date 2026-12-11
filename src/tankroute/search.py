"""Three ways to plan, given the same moves and the same budget.

``greedy``  — the rule a planner already follows: wait until a tank is about to
              run dry, then fill it, and drive a sensible round.
``anneal``  — simulated annealing: pick a move at random, accept worse plans
              with a probability that cools over time.
``hyper``   — a selection hyper-heuristic: learn online which moves are paying
              off on *this* instance and pick accordingly, with late-acceptance
              hill climbing deciding what to keep.

All three see the same low-level heuristics and are stopped by the same wall
clock, so the only thing being compared is the choosing and the accepting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .heuristics import HEURISTICS, NAMES
from .instances import Instance
from .model import Plan, check, cost, customer_levels, penalised

#: Length of the late-acceptance memory: a candidate is kept if it beats the
#: solution from this many steps ago, which tolerates a long slow climb out of
#: a local optimum without needing a temperature schedule to be tuned.
LATE_ACCEPTANCE_LENGTH = 50

#: Starting credit for every low-level heuristic, and how fast credit decays.
#: A decay below one means the selector forgets old performance, which matters
#: because a move that helped while the plan was infeasible usually stops
#: helping once it is legal.
INITIAL_CREDIT = 1.0
DECAY = 0.95

#: No heuristic's credit may fall below this, so a move that stops helping is
#: used rarely rather than locked out. Without a floor the selector can commit
#: early to a few moves and never discover that another one has become useful.
FLOOR_CREDIT = 0.05


@dataclass
class Budget:
    """When to stop: a wall clock, a count of evaluated plans, or both.

    Wall clock is the budget a planner actually has — an answer is needed before
    the shift starts, and whatever the search did in that time is what there is.
    Evaluations are the budget that makes two searches comparable as *searches*,
    because a method that spends longer per step gets fewer steps and loses for
    a reason that has nothing to do with how well it chooses them.

    Both are reported for every run, so neither reading has to be taken on
    trust.
    """

    seconds: float = 5.0
    evaluations: int | None = None

    def spent(self, started: float, evaluated: int) -> bool:
        if self.evaluations is not None:
            return evaluated >= self.evaluations
        return time.perf_counter() - started >= self.seconds

    def progress(self, started: float, evaluated: int) -> float:
        if self.evaluations is not None:
            return min(1.0, evaluated / max(self.evaluations, 1))
        return min(1.0, (time.perf_counter() - started) / max(self.seconds, 1e-9))


@dataclass
class Result:
    method: str
    instance: str
    family: str
    fleet: int
    seed: int
    cost: float
    routing: float
    holding: float
    feasible: bool
    iterations: int
    evaluations: int
    seconds: float
    plan: Plan | None = field(default=None, repr=False)
    credit: dict[str, float] = field(default_factory=dict)
    accepted: dict[str, int] = field(default_factory=dict)


def _finish(
    method, instance, fleet, seed, plan, iterations, seconds, evaluations=0, **extra
) -> Result:
    c = cost(plan)
    return Result(
        method=method,
        instance=instance.name,
        family=instance.family,
        fleet=fleet,
        seed=seed,
        cost=c.total,
        routing=c.routing,
        holding=c.customer_holding + c.supplier_holding,
        feasible=check(plan).feasible,
        iterations=iterations,
        evaluations=evaluations,
        seconds=seconds,
        plan=plan,
        **extra,
    )


def greedy(instance: Instance, fleet: int, seed: int = 0, **_) -> Result:
    """Fill a tank only when it would otherwise run dry, then route what is due.

    This is the baseline that matters. It is roughly what a human planner does,
    it needs no search, and anything that cannot beat it is not worth deploying.

    The order of business inside a period is the part that matters. A first pass
    gives every tank that would run dry exactly enough to get through the day; a
    second pass spends whatever capacity is left topping those tanks up towards
    full. Done the other way round — filling the first tank to the brim and
    moving on — the tanker runs out of product and leaves the last site on the
    list dry, which is both an infeasible plan and a thing no planner would do.
    """
    started = time.perf_counter()
    plan = Plan.empty(instance, fleet)

    for t in range(instance.horizon):
        levels = customer_levels(instance, plan.delivered())
        shortfall = {
            customer: float(
                instance.min_level[customer - 1]
                - (levels[t, customer - 1] - instance.demand[customer - 1])
            )
            for customer in instance.customers
        }
        due = [customer for customer, need in shortfall.items() if need > 1e-9]
        if not due:
            continue
        due.sort(key=lambda customer: -shortfall[customer])

        loads = [0.0 for _ in range(fleet)]
        assigned: dict[int, int] = {}
        for customer in due:
            k = int(np.argmin(loads))
            quantity = min(shortfall[customer], plan.capacity - loads[k])
            if quantity <= 0:
                continue
            loads[k] += quantity
            assigned[customer] = k
            plan.routes[t][k].insert(len(plan.routes[t][k].customers), customer, quantity)

        for customer, k in assigned.items():
            route = plan.routes[t][k]
            position = route.index_of(customer)
            room = (
                instance.max_level[customer - 1]
                - levels[t, customer - 1]
                - route.quantities[position]
            )
            extra = min(max(room, 0.0), plan.capacity - loads[k])
            if extra > 0:
                route.quantities[position] += extra
                loads[k] += extra

        for k in range(fleet):
            _nearest_neighbour(plan, t, k)

    rng = np.random.default_rng(seed)
    improved = HEURISTICS["two_opt"](plan, rng)
    if improved is not None and penalised(improved) <= penalised(plan):
        plan = improved
    return _finish(
        "greedy",
        instance,
        fleet,
        seed,
        plan,
        0,
        time.perf_counter() - started,
        evaluations=2,
    )


def _nearest_neighbour(plan: Plan, t: int, k: int) -> None:
    """Reorder one route by always driving to the closest unvisited customer."""
    route = plan.routes[t][k]
    if len(route.customers) < 2:
        return
    matrix = plan.instance.distance
    remaining = list(zip(route.customers, route.quantities))
    ordered: list[tuple[int, float]] = []
    current = 0
    while remaining:
        nearest = min(range(len(remaining)), key=lambda i: matrix[current, remaining[i][0]])
        current = remaining[nearest][0]
        ordered.append(remaining.pop(nearest))
    route.customers = [c for c, _ in ordered]
    route.quantities = [q for _, q in ordered]


def _apply(plan: Plan, name: str, rng: np.random.Generator) -> Plan | None:
    try:
        return HEURISTICS[name](plan, rng)
    except (IndexError, ValueError):
        return None


def anneal(
    instance: Instance,
    fleet: int,
    seed: int = 0,
    seconds: float = 5.0,
    evaluations: int | None = None,
) -> Result:
    """Simulated annealing over a uniformly chosen low-level heuristic."""
    started = time.perf_counter()
    budget = Budget(seconds=seconds, evaluations=evaluations)
    rng = np.random.default_rng(seed)
    current = greedy(instance, fleet, seed).plan
    current_value = penalised(current)
    best, best_value = current.copy(), current_value

    start_temperature = max(current_value * 0.02, 1.0)
    floor = start_temperature * 1e-3
    iterations = evaluated = 0
    accepted = {name: 0 for name in NAMES}

    while not budget.spent(started, evaluated):
        iterations += 1
        temperature = max(
            floor,
            start_temperature * (1 - budget.progress(started, evaluated)) ** 2,
        )

        name = NAMES[int(rng.integers(0, len(NAMES)))]
        candidate = _apply(current, name, rng)
        if candidate is None:
            continue
        value = penalised(candidate)
        evaluated += 1
        delta = value - current_value
        if delta <= 0 or rng.random() < np.exp(-delta / max(temperature, 1e-9)):
            current, current_value = candidate, value
            accepted[name] += 1
            if value < best_value:
                best, best_value = candidate.copy(), value

    return _finish(
        "anneal",
        instance,
        fleet,
        seed,
        best,
        iterations,
        time.perf_counter() - started,
        evaluations=evaluated,
        accepted=accepted,
    )


def hyper(
    instance: Instance,
    fleet: int,
    seed: int = 0,
    seconds: float = 5.0,
    evaluations: int | None = None,
    memory: int = LATE_ACCEPTANCE_LENGTH,
) -> Result:
    """A selection hyper-heuristic: learn which move helps, then keep or discard.

    Selection is by credit proportional to how much each heuristic has recently
    improved the plan, with every heuristic keeping a small floor so none is
    ever locked out. Acceptance is late-acceptance hill climbing, which needs no
    temperature schedule and so has nothing instance-specific to tune — the
    reason it suits a planner's problem that changes shape every week.
    """
    started = time.perf_counter()
    budget = Budget(seconds=seconds, evaluations=evaluations)
    rng = np.random.default_rng(seed)
    current = greedy(instance, fleet, seed).plan
    current_value = penalised(current)
    best, best_value = current.copy(), current_value

    history = [current_value] * memory
    credit = [INITIAL_CREDIT] * len(NAMES)
    total_credit = float(sum(credit))
    accepted = {name: 0 for name in NAMES}
    iterations = evaluated = 0

    while not budget.spent(started, evaluated):
        # Counted here, before a move can decline, so that ``iterations`` means
        # the same thing as it does in ``anneal``: moves attempted. Counted
        # after the decline instead, the two numbers look comparable and are
        # not, because a declined move costs time without evaluating a plan.
        iterations += 1
        # Roulette selection by hand over ten weights, rather than through
        # ``rng.choice(p=...)``. The library call costs around twenty-six
        # microseconds here and this costs two, which on a wall-clock budget is
        # the difference between the selector getting half as many evaluations
        # as uniform selection and getting the same number. Measured, because
        # the first version of this did lose on exactly that and the loss looked
        # like a finding about hyper-heuristics instead of a finding about this
        # line.
        target = rng.random() * total_credit
        running = 0.0
        index = len(NAMES) - 1
        for position, weight in enumerate(credit):
            running += weight
            if running >= target:
                index = position
                break
        name = NAMES[index]

        candidate = _apply(current, name, rng)
        if candidate is None:
            credit[index] = max(credit[index] * DECAY, FLOOR_CREDIT)
            total_credit = sum(credit)
            continue

        value = penalised(candidate)
        evaluated += 1
        gain = current_value - value
        credit[index] = max(
            DECAY * credit[index] + max(gain, 0.0) / max(abs(current_value), 1.0),
            FLOOR_CREDIT,
        )
        total_credit = sum(credit)

        position = evaluated % memory
        if value <= history[position] or value <= current_value:
            current, current_value = candidate, value
            accepted[name] += 1
            if value < best_value:
                best, best_value = candidate.copy(), value
        history[position] = current_value

    return _finish(
        "hyper",
        instance,
        fleet,
        seed,
        best,
        iterations,
        time.perf_counter() - started,
        evaluations=evaluated,
        credit=dict(zip(NAMES, credit)),
        accepted=accepted,
    )


SOLVERS = {"greedy": greedy, "anneal": anneal, "hyper": hyper}
