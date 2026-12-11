import numpy as np
import pytest

from tankroute import heuristics, model


@pytest.fixture
def seeded():
    return np.random.default_rng(7)


def _started(toy):
    plan = model.Plan.empty(toy, 2)
    plan.routes[0][0].insert(0, 1, 20.0)
    plan.routes[0][0].insert(1, 2, 30.0)
    plan.routes[1][1].insert(0, 3, 40.0)
    return plan


@pytest.mark.parametrize("name", heuristics.NAMES)
def test_every_heuristic_either_declines_or_returns_a_usable_plan(toy, name, seeded):
    """A heuristic may give up, but it may not hand back something broken.

    Nothing here requires the result to be legal — the search is allowed to pass
    through illegal plans — only that the plan can still be costed and checked.
    """
    plan = _started(toy)
    for _ in range(40):
        result = heuristics.HEURISTICS[name](plan, seeded)
        if result is None:
            continue
        assert isinstance(result, model.Plan)
        assert len(result.routes) == toy.horizon
        assert all(len(period) == result.fleet for period in result.routes)
        for period in result.routes:
            for route in period:
                assert len(route.customers) == len(route.quantities)
                assert all(1 <= c <= toy.n_customers for c in route.customers)
                assert all(q >= -1e-9 for q in route.quantities)
        model.penalised(result)


@pytest.mark.parametrize("name", heuristics.NAMES)
def test_no_heuristic_edits_the_plan_it_was_given(toy, name, seeded):
    """The search keeps the incumbent; a heuristic that mutates it corrupts that."""
    plan = _started(toy)
    before = [[(list(r.customers), list(r.quantities)) for r in p] for p in plan.routes]
    for _ in range(20):
        heuristics.HEURISTICS[name](plan, seeded)
    after = [[(list(r.customers), list(r.quantities)) for r in p] for p in plan.routes]
    assert before == after


def test_two_opt_never_lengthens_a_route(real, seeded):
    plan = model.Plan.empty(real, 1)
    for position, customer in enumerate([3, 1, 5, 2, 4]):
        plan.routes[0][0].insert(position, customer, 1.0)
    before = plan.routing_distance()
    improved = heuristics.two_opt(plan, seeded)
    assert improved is not None
    assert improved.routing_distance() <= before
    assert sorted(improved.routes[0][0].customers) == [1, 2, 3, 4, 5]


def test_two_opt_keeps_each_quantity_with_its_own_customer(real, seeded):
    plan = model.Plan.empty(real, 1)
    pairs = [(3, 30.0), (1, 10.0), (5, 50.0), (2, 20.0), (4, 40.0)]
    for position, (customer, quantity) in enumerate(pairs):
        plan.routes[0][0].insert(position, customer, quantity)
    improved = heuristics.two_opt(plan, seeded)
    route = improved.routes[0][0]
    assert dict(zip(route.customers, route.quantities)) == dict(pairs)


def test_repair_stockout_declines_when_nothing_is_dry(toy, seeded):
    plan = model.Plan.empty(toy, 1)
    for t in range(toy.horizon):
        for customer in toy.customers:
            plan.routes[t][0].insert(0, customer, toy.demand[customer - 1])
    assert model.check(plan).stockout == 0.0
    assert heuristics.repair_stockout(plan, seeded) is None


def test_repair_stockout_reduces_the_shortfall(toy, seeded):
    plan = model.Plan.empty(toy, 1)
    before = model.check(plan).stockout
    repaired = heuristics.repair_stockout(plan, seeded)
    assert repaired is not None
    assert model.check(repaired).stockout < before


def test_a_fill_never_exceeds_the_tank_or_the_vehicle(toy, seeded):
    plan = model.Plan.empty(toy, 2)
    for customer in toy.customers:
        quantity = heuristics._fill_quantity(plan, 0, customer)
        assert quantity <= toy.max_level[customer - 1] - toy.start_level[customer - 1] + 1e-9
        assert quantity <= plan.capacity + 1e-9


def test_cheapest_position_picks_the_cheapest_insertion(real):
    plan = model.Plan.empty(real, 1)
    plan.routes[0][0].insert(0, 1, 1.0)
    plan.routes[0][0].insert(1, 2, 1.0)
    matrix = real.distance
    options = []
    for position in range(3):
        trial = plan.copy()
        trial.routes[0][0].insert(position, 3, 1.0)
        options.append((trial.routing_distance(), position))
    assert heuristics._cheapest_position(plan, 0, 0, 3) == min(options)[1]


def test_single_vehicle_moves_decline_rather_than_crash(toy, seeded):
    plan = _started(toy)
    alone = model.Plan(instance=toy, fleet=1, routes=[[p[0]] for p in plan.routes])
    assert heuristics.swap_between_vehicles(alone, seeded) is None
    assert heuristics.split_route(alone, seeded) is None
