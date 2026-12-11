"""The low-level moves every solver is allowed to make.

All three solvers in ``search`` are given exactly this set and nothing else, so
the comparison between them is a comparison of how moves are *chosen and
accepted*, not of who was handed the better toolbox. That is the only way to say
honestly what a hyper-heuristic is worth.

Each heuristic takes a plan and a random generator and returns a new plan, or
``None`` when it has nothing to do. None of them is required to keep the plan
legal: ``model.penalised`` prices illegality, and a search that cannot pass
through an infeasible plan cannot reach most of the good ones.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .model import Plan, Route, customer_levels

Heuristic = Callable[[Plan, np.random.Generator], "Plan | None"]


def _all_visits(plan: Plan) -> list[tuple[int, int, int]]:
    """Every (period, vehicle, position) that holds a delivery."""
    return [
        (t, k, position)
        for t, period in enumerate(plan.routes)
        for k, route in enumerate(period)
        for position in range(len(route.customers))
    ]


def _fill_quantity(plan: Plan, t: int, customer: int) -> float:
    """How much would fit in this tank at this period, given the rest of the plan."""
    instance = plan.instance
    q = plan.delivered()
    q[t, customer - 1] = 0.0
    levels = customer_levels(instance, q)
    room = instance.max_level[customer - 1] - levels[t, customer - 1]
    return float(max(0.0, min(room, plan.capacity)))


def _cheapest_position(plan: Plan, t: int, k: int, customer: int) -> int:
    """Where in this route the customer costs least to insert."""
    matrix = plan.instance.distance
    route = plan.routes[t][k]
    nodes = [0, *route.customers, 0]
    best, best_cost = 0, float("inf")
    for position in range(len(nodes) - 1):
        a, b = nodes[position], nodes[position + 1]
        added = matrix[a, customer] + matrix[customer, b] - matrix[a, b]
        if added < best_cost:
            best, best_cost = position, added
    return best


def insert_visit(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Add one delivery, filling the tank, at the cheapest point of a route."""
    instance = plan.instance
    customer = int(rng.integers(1, instance.n_customers + 1))
    t = int(rng.integers(0, instance.horizon))
    if any(customer in route.customers for route in plan.routes[t]):
        return None
    quantity = _fill_quantity(plan, t, customer)
    if quantity <= 0:
        return None
    new = plan.copy()
    k = int(rng.integers(0, new.fleet))
    position = _cheapest_position(new, t, k, customer)
    new.routes[t][k].insert(position, customer, quantity)
    return new


def remove_visit(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Drop one delivery."""
    visits = _all_visits(plan)
    if not visits:
        return None
    t, k, position = visits[int(rng.integers(0, len(visits)))]
    new = plan.copy()
    new.routes[t][k].drop(position)
    return new


def move_visit(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Move one delivery to a different period or vehicle."""
    visits = _all_visits(plan)
    if not visits:
        return None
    t, k, position = visits[int(rng.integers(0, len(visits)))]
    new = plan.copy()
    customer, _ = new.routes[t][k].drop(position)
    target_t = int(rng.integers(0, new.instance.horizon))
    if any(customer in route.customers for route in new.routes[target_t]):
        return None
    quantity = _fill_quantity(new, target_t, customer)
    if quantity <= 0:
        return None
    target_k = int(rng.integers(0, new.fleet))
    new.routes[target_t][target_k].insert(
        _cheapest_position(new, target_t, target_k, customer), customer, quantity
    )
    return new


def resize_quantity(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Change how much one delivery drops: fill the tank, or cover a few periods."""
    visits = _all_visits(plan)
    if not visits:
        return None
    t, k, position = visits[int(rng.integers(0, len(visits)))]
    new = plan.copy()
    route = new.routes[t][k]
    customer = route.customers[position]
    full = _fill_quantity(new, t, customer)
    if full <= 0:
        return None
    share = float(rng.choice([0.25, 0.5, 0.75, 1.0]))
    route.quantities[position] = full * share
    return new


def shift_quantity(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Move volume between two deliveries to the same customer."""
    instance = plan.instance
    customer = int(rng.integers(1, instance.n_customers + 1))
    visits = plan.visits(customer)
    if len(visits) < 2:
        return None
    order = rng.permutation(len(visits))
    (t_from, k_from), (t_to, k_to) = visits[order[0]], visits[order[1]]
    new = plan.copy()
    source = new.routes[t_from][k_from]
    target = new.routes[t_to][k_to]
    i, j = source.index_of(customer), target.index_of(customer)
    amount = source.quantities[i] * float(rng.uniform(0.2, 1.0))
    source.quantities[i] -= amount
    target.quantities[j] += amount
    return new


def two_opt(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Reverse a stretch of one route if that shortens it."""
    candidates = [
        (t, k)
        for t, period in enumerate(plan.routes)
        for k, route in enumerate(period)
        if len(route.customers) >= 4
    ]
    if not candidates:
        return None
    t, k = candidates[int(rng.integers(0, len(candidates)))]
    new = plan.copy()
    route = new.routes[t][k]
    matrix = new.instance.distance
    improved = True
    while improved:
        improved = False
        nodes = [0, *route.customers, 0]
        for i in range(1, len(nodes) - 2):
            for j in range(i + 1, len(nodes) - 1):
                a, b, c, d = nodes[i - 1], nodes[i], nodes[j], nodes[j + 1]
                if matrix[a, c] + matrix[b, d] < matrix[a, b] + matrix[c, d] - 1e-9:
                    route.customers[i - 1 : j] = route.customers[i - 1 : j][::-1]
                    route.quantities[i - 1 : j] = route.quantities[i - 1 : j][::-1]
                    improved = True
                    nodes = [0, *route.customers, 0]
        if improved:
            continue
    return new


def swap_between_vehicles(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Exchange two customers between two vehicles working the same period."""
    if plan.fleet < 2:
        return None
    t = int(rng.integers(0, plan.instance.horizon))
    loaded = [k for k, route in enumerate(plan.routes[t]) if route.customers]
    if len(loaded) < 2:
        return None
    order = rng.permutation(len(loaded))
    k1, k2 = loaded[order[0]], loaded[order[1]]
    new = plan.copy()
    a, b = new.routes[t][k1], new.routes[t][k2]
    i = int(rng.integers(0, len(a.customers)))
    j = int(rng.integers(0, len(b.customers)))
    a.customers[i], b.customers[j] = b.customers[j], a.customers[i]
    a.quantities[i], b.quantities[j] = b.quantities[j], a.quantities[i]
    return new


def repair_stockout(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Find the first tank that runs dry and put a delivery in before it does.

    This is the one heuristic that looks at why a plan is illegal rather than
    poking it at random, and it is what lets the search recover quickly after a
    destructive move.
    """
    instance = plan.instance
    q = plan.delivered()
    levels = customer_levels(instance, q)
    shortfall = instance.min_level[None, :] - levels[1:]
    if shortfall.max() <= 1e-9:
        return None
    t, i = np.unravel_index(int(np.argmax(shortfall)), shortfall.shape)
    customer = int(i) + 1
    for period in range(int(t), -1, -1):
        if any(customer in route.customers for route in plan.routes[period]):
            continue
        quantity = _fill_quantity(plan, period, customer)
        if quantity <= 0:
            continue
        new = plan.copy()
        k = int(rng.integers(0, new.fleet))
        new.routes[period][k].insert(
            _cheapest_position(new, period, k, customer), customer, quantity
        )
        return new
    return None


def ruin_customer(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Erase one customer's whole schedule and rebuild it period by period.

    A large move. Small moves alone cannot change how often a customer is
    visited without passing through plans that are much worse, so without
    something like this the search sticks at whatever visit pattern it started
    with.
    """
    instance = plan.instance
    customer = int(rng.integers(1, instance.n_customers + 1))
    new = plan.copy()
    for period in new.routes:
        for route in period:
            if customer in route.customers:
                route.drop(route.index_of(customer))

    for t in range(instance.horizon):
        q = new.delivered()
        levels = customer_levels(instance, q)
        if levels[t + 1, customer - 1] >= instance.min_level[customer - 1] - 1e-9:
            continue
        quantity = _fill_quantity(new, t, customer)
        if quantity <= 0:
            continue
        k = int(np.argmin([route.load for route in new.routes[t]]))
        new.routes[t][k].insert(
            _cheapest_position(new, t, k, customer), customer, quantity
        )
    return new


def split_route(plan: Plan, rng: np.random.Generator) -> Plan | None:
    """Hand part of an overloaded vehicle's work to an emptier one."""
    if plan.fleet < 2:
        return None
    t = int(rng.integers(0, plan.instance.horizon))
    loads = [route.load for route in plan.routes[t]]
    heavy, light = int(np.argmax(loads)), int(np.argmin(loads))
    if heavy == light or not plan.routes[t][heavy].customers:
        return None
    new = plan.copy()
    source, target = new.routes[t][heavy], new.routes[t][light]
    position = int(rng.integers(0, len(source.customers)))
    customer, quantity = source.drop(position)
    target.insert(_cheapest_position(new, t, light, customer), customer, quantity)
    return new


#: Every low-level heuristic, in a fixed order so that the credit tables a
#: hyper-heuristic builds can be reported by name.
HEURISTICS: dict[str, Heuristic] = {
    "insert_visit": insert_visit,
    "remove_visit": remove_visit,
    "move_visit": move_visit,
    "resize_quantity": resize_quantity,
    "shift_quantity": shift_quantity,
    "two_opt": two_opt,
    "swap_between_vehicles": swap_between_vehicles,
    "repair_stockout": repair_stockout,
    "ruin_customer": ruin_customer,
    "split_route": split_route,
}

NAMES: tuple[str, ...] = tuple(HEURISTICS)
