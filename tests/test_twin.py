import numpy as np

from tankroute import model, search, twin


def _legal(toy):
    plan = model.Plan.empty(toy, 1)
    for t in range(toy.horizon):
        for customer in toy.customers:
            plan.routes[t][0].insert(0, customer, toy.demand[customer - 1])
    assert model.check(plan).feasible
    return plan


def test_a_flat_week_reproduces_the_plan_exactly(toy):
    """With no spread the twin must agree with the optimiser, or it is wrong."""
    outcome = twin.simulate(_legal(toy), twin.Weather(spread=0.0, trials=5))
    assert outcome.stockout_rate == 0.0
    assert outcome.short_drop_rate == 0.0
    assert outcome.emergency_distance == 0.0
    assert outcome.realised_cost == outcome.planned_cost
    assert outcome.cost_of_reality == 0.0


def test_a_plan_that_runs_tanks_to_empty_fails_once_consumption_varies(toy):
    """This is the finding, stated as a test so it cannot quietly stop holding."""
    flat = twin.simulate(_legal(toy), twin.Weather(spread=0.0, trials=50))
    varied = twin.simulate(_legal(toy), twin.Weather(spread=0.3, trials=200, seed=1))
    assert varied.stockout_rate > flat.stockout_rate
    assert varied.realised_cost > varied.planned_cost


def test_safety_stock_buys_reliability(toy):
    """More cover in the tank must reduce stockouts, or the lever is backwards."""
    from tankroute import instances

    weather = twin.Weather(spread=0.3, trials=200, seed=2)
    bare = twin.simulate(search.greedy(toy, 1).plan, weather)
    covered = twin.simulate(
        search.greedy(instances.with_safety_stock(toy, 1.0), 1).plan, weather
    )
    assert covered.stockout_rate <= bare.stockout_rate


def test_consumption_draws_average_out_to_the_planned_rate(toy):
    """The twin varies the week; it does not quietly change the demand."""
    rng = np.random.default_rng(0)
    weather = twin.Weather(spread=0.25)
    draws = np.array([weather.draw(toy, rng) for _ in range(4000)])
    assert np.allclose(draws.mean(axis=0), np.tile(toy.demand, (toy.horizon, 1)), rtol=0.02)


def test_consumption_is_never_negative(toy):
    rng = np.random.default_rng(1)
    weather = twin.Weather(spread=2.0)
    for _ in range(200):
        assert np.all(weather.draw(toy, rng) >= 0.0)


def test_a_tank_that_cannot_take_the_load_sends_product_back(toy):
    """An over-sized drop is a wasted trip, not free storage."""
    plan = model.Plan.empty(toy, 1)
    plan.routes[0][0].insert(0, 1, 100.0)
    outcome = twin.simulate(plan, twin.Weather(spread=0.0, trials=1))
    assert outcome.short_drop_rate > 0
    assert outcome.returned_volume == 100.0 - (40.0 - 20.0)


def test_an_emergency_run_is_charged_both_ways_and_buys_one_period_of_cover(toy):
    """A tanker sent out in a hurry drives there and back, and tops up one day.

    One period of cover is the conservative reading: the emergency drop is
    sized to the day, so a site that keeps running hot keeps generating
    emergency runs instead of being quietly fixed by the first one.
    """
    plan = model.Plan.empty(toy, 1)
    outcome = twin.simulate(plan, twin.Weather(spread=0.0, trials=1))
    out_and_back = sum(2.0 * toy.distance[0, customer] for customer in toy.customers)
    assert outcome.emergency_distance == out_and_back
    assert outcome.stockout_rate == 0.5

    planned = model.cost(plan)
    assert outcome.realised_cost == (
        planned.routing
        + planned.supplier_holding
        + outcome.realised_holding
        + out_and_back
    )


def test_the_twin_is_reproducible(toy):
    weather = twin.Weather(spread=0.3, trials=50, seed=11)
    first = twin.simulate(_legal(toy), weather)
    second = twin.simulate(_legal(toy), weather)
    assert first == second


def test_a_flat_week_holds_exactly_what_the_plan_said_it_would(toy):
    """The realised holding cost must reconcile with the objective at spread zero.

    Charging realised distance against *planned* holding would let a plan take
    credit for stock it never actually avoided holding.
    """
    outcome = twin.simulate(_legal(toy), twin.Weather(spread=0.0, trials=3))
    assert outcome.realised_holding == np.float64(outcome.planned_holding)


def test_a_hungrier_week_holds_less_stock_than_the_plan_assumed(toy):
    """Higher consumption empties the tanks, so the holding charge falls."""
    plan = _legal(toy)
    flat = twin.simulate(plan, twin.Weather(spread=0.0, trials=5))
    varied = twin.simulate(plan, twin.Weather(spread=0.5, trials=400, seed=4))
    assert varied.realised_holding < flat.planned_holding
    assert varied.realised_cost > varied.planned_cost, "emergency runs outweigh it"
