"""What a plan is, when it is legal, and what it costs.

A plan says, for every period and every vehicle, which customers are visited in
what order and how much is dropped at each. Everything else — inventory levels,
feasibility, cost — is derived from that, so a solver can only ever be wrong
about the decision, never about the arithmetic.

Timing convention, stated once and used everywhere:

* a delivery made in period ``t`` arrives before that period's consumption;
* a customer's tank must hold the delivery, so level before consumption may not
  exceed the tank capacity;
* a customer's tank may not run below its minimum after consumption;
* the supplier's own stock receives that period's production and may not go
  negative after the day's deliveries leave;
* holding cost is charged on the level at the end of every period, including
  the starting level at period zero, which is the same for every plan and so
  shifts all plans equally.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .instances import Instance

#: Tolerance for the inventory and capacity comparisons. The benchmark data are
#: integers, so anything larger than this is a real violation and not rounding.
EPS = 1e-6


@dataclass
class Route:
    """One vehicle's work in one period."""

    customers: list[int] = field(default_factory=list)
    quantities: list[float] = field(default_factory=list)

    def copy(self) -> "Route":
        return Route(list(self.customers), list(self.quantities))

    @property
    def load(self) -> float:
        return float(sum(self.quantities))

    def distance(self, matrix: np.ndarray) -> float:
        if not self.customers:
            return 0.0
        nodes = [0, *self.customers, 0]
        return float(sum(matrix[a, b] for a, b in zip(nodes, nodes[1:])))

    def index_of(self, customer: int) -> int:
        return self.customers.index(customer)

    def drop(self, position: int) -> tuple[int, float]:
        return self.customers.pop(position), self.quantities.pop(position)

    def insert(self, position: int, customer: int, quantity: float) -> None:
        self.customers.insert(position, customer)
        self.quantities.insert(position, quantity)


@dataclass
class Plan:
    """``routes[t][k]`` is vehicle ``k``'s route in period ``t``."""

    instance: Instance
    fleet: int
    routes: list[list[Route]]

    @property
    def capacity(self) -> float:
        """Capacity of one vehicle in this plan's fleet."""
        return self.instance.capacity_per_vehicle(self.fleet)

    @classmethod
    def empty(cls, instance: Instance, fleet: int) -> "Plan":
        return cls(
            instance=instance,
            fleet=fleet,
            routes=[[Route() for _ in range(fleet)] for _ in range(instance.horizon)],
        )

    def copy(self) -> "Plan":
        return Plan(
            instance=self.instance,
            fleet=self.fleet,
            routes=[[route.copy() for route in period] for period in self.routes],
        )

    def delivered(self) -> np.ndarray:
        """``q[t, i]`` — quantity delivered to customer ``i`` in period ``t``."""
        instance = self.instance
        q = np.zeros((instance.horizon, instance.n_customers))
        for t, period in enumerate(self.routes):
            for route in period:
                for customer, quantity in zip(route.customers, route.quantities):
                    q[t, customer - 1] += quantity
        return q

    def visits(self, customer: int) -> list[tuple[int, int]]:
        """Every (period, vehicle) where this customer is served."""
        return [
            (t, k)
            for t, period in enumerate(self.routes)
            for k, route in enumerate(period)
            if customer in route.customers
        ]

    def routing_distance(self) -> float:
        matrix = self.instance.distance
        return float(
            sum(route.distance(matrix) for period in self.routes for route in period)
        )


def customer_levels(instance: Instance, q: np.ndarray) -> np.ndarray:
    """Level at the end of each period, with period zero first."""
    levels = np.empty((instance.horizon + 1, instance.n_customers))
    levels[0] = instance.start_level
    for t in range(instance.horizon):
        levels[t + 1] = levels[t] + q[t] - instance.demand
    return levels


def supplier_levels(instance: Instance, q: np.ndarray) -> np.ndarray:
    levels = np.empty(instance.horizon + 1)
    levels[0] = instance.supplier_start
    for t in range(instance.horizon):
        levels[t + 1] = levels[t] + instance.supplier_production - q[t].sum()
    return levels


@dataclass(frozen=True)
class Violations:
    """Every way a plan can be illegal, counted and measured."""

    stockout: float = 0.0
    overflow: float = 0.0
    supplier_negative: float = 0.0
    vehicle_overload: float = 0.0
    repeat_visit: int = 0

    @property
    def total(self) -> float:
        return (
            self.stockout
            + self.overflow
            + self.supplier_negative
            + self.vehicle_overload
            + float(self.repeat_visit)
        )

    @property
    def feasible(self) -> bool:
        return self.total <= EPS


def check(plan: Plan) -> Violations:
    """Measure how far a plan is from legal, in the units of each constraint."""
    instance = plan.instance
    q = plan.delivered()
    levels = customer_levels(instance, q)
    supplier = supplier_levels(instance, q)

    before_consumption = levels[:-1] + q
    overflow = np.maximum(before_consumption - instance.max_level, 0.0).sum()
    stockout = np.maximum(instance.min_level - levels[1:], 0.0).sum()
    supplier_negative = float(np.maximum(-supplier, 0.0).sum())

    overload = 0.0
    repeats = 0
    for period in plan.routes:
        seen: set[int] = set()
        for route in period:
            overload += max(route.load - plan.capacity, 0.0)
            for customer in route.customers:
                if customer in seen:
                    repeats += 1
                seen.add(customer)

    return Violations(
        stockout=float(stockout),
        overflow=float(overflow),
        supplier_negative=supplier_negative,
        vehicle_overload=float(overload),
        repeat_visit=repeats,
    )


@dataclass(frozen=True)
class Cost:
    routing: float
    customer_holding: float
    supplier_holding: float

    @property
    def total(self) -> float:
        return self.routing + self.customer_holding + self.supplier_holding


def cost(plan: Plan) -> Cost:
    """Distance travelled plus stock held, the benchmark's objective."""
    instance = plan.instance
    q = plan.delivered()
    levels = customer_levels(instance, q)
    supplier = supplier_levels(instance, q)
    return Cost(
        routing=plan.routing_distance(),
        customer_holding=float((levels * instance.holding).sum()),
        supplier_holding=float((supplier * instance.supplier_holding).sum()),
    )


#: What one unit of each violation costs in the penalised objective. Large
#: enough that no feasible plan is ever beaten by an infeasible one on these
#: instances, small enough that the search can still cross through infeasible
#: ground to reach a better feasible plan.
PENALTY = 1e4


def penalised(plan: Plan) -> float:
    """Objective the search minimises: true cost plus a price on illegality."""
    return cost(plan).total + PENALTY * check(plan).total


def max_deliverable(instance: Instance, levels: np.ndarray, t: int, customer: int) -> float:
    """Most that fits in this customer's tank at period ``t``, one-indexed."""
    return float(max(0.0, instance.max_level[customer - 1] - levels[t, customer - 1]))
