"""The digital twin: what happens when the plan meets a week that misbehaves.

The benchmark assumes every customer drains its tank at exactly the same rate
every period. Nothing does. A bulk-gas customer runs two shifts one week and
one the next, and the plan that was optimal against the average is the plan
that sends a tanker to a tank which is already full, or arrives at a site that
ran dry on Tuesday.

This module takes a plan the optimiser committed to — fixed visit days, fixed
drop quantities — and replays it against consumption drawn around the planned
rate. It charges what the business actually pays:

* a **stockout** stops a customer's process and is charged as an emergency
  out-and-back run from the depot, at the plan's own distances;
* a **short drop** happens when the tanker arrives and the tank cannot take the
  whole load, so the rest comes back; the trip is still paid for;
* inventory is charged on whatever is really in the tanks, which is not what
  the plan assumed — a week that consumes more than forecast holds less stock,
  and the plan takes credit for savings it did not earn unless this is counted.

Nothing here is calibrated to BOC. The consumption spread is a named parameter,
and every figure the report quotes is given across a range of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .instances import Instance
from .model import Plan, cost


@dataclass(frozen=True)
class Weather:
    """How unlike the plan the real week is allowed to be.

    ``spread`` is the coefficient of variation of a customer's consumption in a
    period. 0.0 reproduces the benchmark exactly, which is the control.
    """

    spread: float = 0.25
    trials: int = 200
    seed: int = 0

    def draw(self, instance: Instance, rng: np.random.Generator) -> np.ndarray:
        """One week of real consumption, one row per period."""
        shape = (instance.horizon, instance.n_customers)
        if self.spread <= 0:
            return np.tile(instance.demand, (instance.horizon, 1))
        noise = rng.normal(1.0, self.spread, size=shape)
        return instance.demand[None, :] * np.clip(noise, 0.0, None)


@dataclass(frozen=True)
class Outcome:
    stockout_rate: float
    stockout_customers: float
    short_drop_rate: float
    returned_volume: float
    emergency_distance: float
    planned_holding: float
    realised_holding: float
    planned_cost: float
    realised_cost: float

    @property
    def cost_of_reality(self) -> float:
        """What the week cost over what the plan said it would."""
        return self.realised_cost - self.planned_cost


def _replay(
    instance: Instance, q: np.ndarray, consumption: np.ndarray, distance: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    """One week.

    Returns stockouts, customers affected, short drops, volume carried home,
    emergency distance, and the stock actually held — which is not the stock the
    plan assumed, because the week did not consume what the plan assumed.
    """
    level = instance.start_level.astype(float).copy()
    stockouts = 0.0
    affected = np.zeros(instance.n_customers, dtype=bool)
    short_drops = 0.0
    returned = 0.0
    emergency = 0.0
    holding = 0.0

    for t in range(instance.horizon):
        room = instance.max_level - level
        accepted = np.minimum(q[t], np.maximum(room, 0.0))
        rejected = q[t] - accepted
        short_drops += float((rejected > 1e-9).sum())
        returned += float(rejected.sum())
        level = level + accepted - consumption[t]

        dry = level < -1e-9
        if dry.any():
            stockouts += float(dry.sum())
            affected |= dry
            for customer in np.flatnonzero(dry):
                emergency += 2.0 * distance[0, customer + 1]
                level[customer] = min(
                    instance.max_level[customer], max(0.0, level[customer]) + instance.demand[customer]
                )
        level = np.maximum(level, 0.0)
        holding += float((level * instance.holding).sum())

    return (
        stockouts,
        float(affected.sum()),
        short_drops,
        returned,
        emergency,
        holding,
    )


def simulate(plan: Plan, weather: Weather | None = None) -> Outcome:
    """Run the plan through many plausible weeks and average what it costs."""
    weather = weather or Weather()
    instance = plan.instance
    distance = instance.distance
    q = plan.delivered()
    rng = np.random.default_rng(weather.seed)
    planned = cost(plan).total

    opportunities = instance.horizon * instance.n_customers
    totals = np.zeros(6)
    for _ in range(weather.trials):
        totals += np.array(_replay(instance, q, weather.draw(instance, rng), distance))
    totals /= weather.trials
    stockouts, affected, short_drops, returned, emergency, realised_holding = totals

    # The starting stock is held before the week begins whatever happens in it,
    # and the plan's objective charges for it, so it belongs in both figures.
    opening = float((instance.start_level * instance.holding).sum())
    planned_parts = cost(plan)
    planned_holding = planned_parts.customer_holding

    return Outcome(
        stockout_rate=float(stockouts / opportunities),
        stockout_customers=float(affected),
        short_drop_rate=float(short_drops / opportunities),
        returned_volume=float(returned),
        emergency_distance=float(emergency),
        planned_holding=float(planned_holding),
        realised_holding=float(realised_holding + opening),
        planned_cost=float(planned),
        realised_cost=float(
            planned_parts.routing
            + planned_parts.supplier_holding
            + realised_holding
            + opening
            + emergency
        ),
    )
