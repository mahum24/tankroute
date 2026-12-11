import numpy as np

from tankroute import model


def _plan(toy):
    plan = model.Plan.empty(toy, 1)
    plan.routes[0][0].insert(0, 1, 20.0)
    plan.routes[0][0].insert(1, 3, 40.0)
    return plan


def test_delivered_quantities_land_on_the_right_customer_and_period(toy):
    q = _plan(toy).delivered()
    assert q.shape == (2, 3)
    assert np.allclose(q[0], [20.0, 0.0, 40.0])
    assert np.allclose(q[1], [0.0, 0.0, 0.0])


def test_levels_follow_deliver_then_consume(toy):
    """One period: arrive, drop, then the customer uses its daily quantity."""
    levels = model.customer_levels(toy, _plan(toy).delivered())
    assert np.allclose(levels[0], [20.0, 30.0, 40.0])
    assert np.allclose(levels[1], [20.0, 0.0, 40.0])
    assert np.allclose(levels[2], [0.0, -30.0, 0.0])


def test_supplier_receives_production_and_pays_out_deliveries(toy):
    supplier = model.supplier_levels(toy, _plan(toy).delivered())
    assert np.allclose(supplier, [200.0, 190.0, 240.0])


def test_cost_is_distance_plus_every_period_of_stock(toy):
    plan = _plan(toy)
    cost = model.cost(plan)
    assert cost.routing == 5.0 + 5.0 + 10.0
    levels = model.customer_levels(toy, plan.delivered())
    assert cost.customer_holding == float((levels * toy.holding).sum())
    assert cost.total == cost.routing + cost.customer_holding + cost.supplier_holding


def test_an_empty_plan_drives_nowhere(toy):
    plan = model.Plan.empty(toy, 2)
    assert plan.routing_distance() == 0.0
    assert model.cost(plan).routing == 0.0


def test_a_dry_tank_is_reported_as_a_stockout(toy):
    plan = model.Plan.empty(toy, 1)
    violations = model.check(plan)
    assert violations.stockout > 0
    assert not violations.feasible


def test_a_tank_that_cannot_hold_the_drop_is_an_overflow(toy):
    """And it stays an overflow for as long as the tank is over its limit.

    An over-filled tank does not stop being over-filled at midnight, so the
    violation is counted again in the next period. That keeps the search from
    parking surplus product in a tank for one period at no cost.
    """
    plan = model.Plan.empty(toy, 1)
    plan.routes[0][0].insert(0, 1, 90.0)
    first = 20.0 + 90.0 - 40.0
    second = 20.0 + 90.0 - 20.0 - 40.0
    assert model.check(plan).overflow == first + second


def test_exceeding_the_shared_capacity_is_an_overload(toy):
    """Capacity depends on the fleet, so the same route can be legal or not."""
    plan = model.Plan.empty(toy, 1)
    plan.routes[0][0].insert(0, 1, 20.0)
    plan.routes[0][0].insert(1, 2, 30.0)
    plan.routes[0][0].insert(2, 3, 40.0)
    assert model.check(plan).vehicle_overload == 0.0

    split = model.Plan(instance=toy, fleet=2, routes=plan.routes)
    assert model.check(split).vehicle_overload == 90.0 - 50.0


def test_serving_a_customer_twice_in_one_period_is_counted(toy):
    plan = model.Plan.empty(toy, 2)
    plan.routes[0][0].insert(0, 1, 10.0)
    plan.routes[0][1].insert(0, 1, 10.0)
    assert model.check(plan).repeat_visit == 1


def test_draining_the_supplier_is_counted(toy):
    """A plan may not deliver product the supplier has not got."""
    from dataclasses import replace

    starved = replace(toy, supplier_start=5.0, supplier_production=0.0)
    plan = model.Plan.empty(starved, 1)
    plan.routes[0][0].insert(0, 1, 20.0)
    plan.routes[1][0].insert(0, 1, 20.0)
    assert model.supplier_levels(starved, plan.delivered())[-1] < 0
    assert model.check(plan).supplier_negative == 15.0 + 35.0


def test_penalised_objective_prices_illegality_above_any_real_cost(toy):
    legal = model.Plan.empty(toy, 1)
    for t in range(toy.horizon):
        for customer in toy.customers:
            legal.routes[t][0].insert(0, customer, toy.demand[customer - 1])
    assert model.check(legal).feasible
    assert model.penalised(legal) == model.cost(legal).total

    broken = model.Plan.empty(toy, 1)
    assert model.penalised(broken) > model.penalised(legal)


def test_copying_a_plan_leaves_the_original_alone(toy):
    plan = _plan(toy)
    clone = plan.copy()
    clone.routes[0][0].drop(0)
    assert len(plan.routes[0][0].customers) == 2


def test_visits_lists_every_place_a_customer_is_served(toy):
    plan = model.Plan.empty(toy, 2)
    plan.routes[0][0].insert(0, 2, 10.0)
    plan.routes[1][1].insert(0, 2, 10.0)
    assert plan.visits(2) == [(0, 0), (1, 1)]
    assert plan.visits(3) == []
