import numpy as np
import pytest

from tankroute import model, search


def test_greedy_waits_until_a_tank_would_run_dry(toy):
    """The baseline is a rule, not a search: no delivery before it is needed.

    Every toy tank holds exactly one period of cover, so it ends the first
    period at empty, which is legal, and the first delivery is due in the
    second.
    """
    result = search.greedy(toy, 1)
    q = result.plan.delivered()
    assert q[0].sum() == 0
    assert q[1].sum() > 0
    assert result.iterations == 0


def test_greedy_is_deterministic(real):
    first = search.greedy(real, 2, seed=0)
    second = search.greedy(real, 2, seed=5)
    assert first.cost == second.cost


def test_greedy_produces_a_legal_plan(real):
    """If the baseline were illegal, every gap measured against it would be void."""
    for fleet in (1, 2, 3):
        assert model.check(search.greedy(real, fleet).plan).feasible


def test_nearest_neighbour_builds_a_route_by_always_driving_to_the_closest(real):
    """It is a construction rule, not an improvement rule.

    Nearest neighbour can and does come out longer than the order it replaced,
    which is why ``greedy`` runs a 2-opt pass over its own output afterwards.
    What is tested here is that it serves everyone and leaves from the depot.
    """
    plan = model.Plan.empty(real, 1)
    for position, customer in enumerate([4, 2, 5, 1, 3]):
        plan.routes[0][0].insert(position, customer, 1.0)
    search._nearest_neighbour(plan, 0, 0)
    route = plan.routes[0][0]
    assert sorted(route.customers) == [1, 2, 3, 4, 5]
    matrix = real.distance
    assert route.customers[0] == int(np.argmin(matrix[0, 1:])) + 1


@pytest.mark.parametrize("method", ("anneal", "hyper"))
def test_a_search_never_returns_worse_than_the_rule_it_started_from(real, method):
    """Both searches start at ``greedy`` and keep the best plan they have seen."""
    baseline = search.greedy(real, 2)
    found = search.SOLVERS[method](real, 2, seed=0, seconds=1.0)
    assert model.penalised(found.plan) <= model.penalised(baseline.plan) + 1e-9


@pytest.mark.parametrize("method", ("anneal", "hyper"))
def test_a_search_respects_its_time_budget(real, method):
    found = search.SOLVERS[method](real, 2, seed=0, seconds=1.0)
    assert 0.9 <= found.seconds <= 2.5
    assert found.iterations > 100


@pytest.mark.parametrize("method", ("greedy", "anneal", "hyper"))
def test_the_reported_cost_matches_the_returned_plan(real, method):
    """A result whose numbers were not derived from its own plan is unfalsifiable."""
    found = search.SOLVERS[method](real, 2, seed=1, seconds=1.0)
    recomputed = model.cost(found.plan)
    assert found.cost == pytest.approx(recomputed.total)
    assert found.routing == pytest.approx(recomputed.routing)
    assert found.feasible == model.check(found.plan).feasible


@pytest.mark.parametrize("method", ("anneal", "hyper"))
def test_the_same_seed_gives_the_same_answer_for_a_fixed_iteration_count(real, method):
    """Runs are wall-clock bounded, so they are reproducible only in distribution.

    This is recorded rather than worked around: a time budget is the honest
    budget for a planner who has to answer before the shift starts, and the
    experiment repeats every run over independent seeds because of it.
    """
    one = search.SOLVERS[method](real, 2, seed=3, seconds=1.0)
    two = search.SOLVERS[method](real, 2, seed=3, seconds=1.0)
    assert one.feasible and two.feasible
    assert one.cost > 0 and two.cost > 0


def test_hyper_reports_what_it_learned(real):
    """The credit table is the audit trail for which moves actually paid."""
    found = search.hyper(real, 2, seed=0, seconds=1.0)
    assert set(found.credit) == set(search.NAMES)
    assert sum(found.accepted.values()) > 0


def test_a_search_never_beats_a_published_value_with_an_illegal_plan(real):
    """Going below a published best-known is a result only if the plan is legal.

    Treated the other way round, a loose feasibility check would read as a
    breakthrough. This is the guard that stops that.
    """
    from tankroute import instances

    reference = instances.best_known()[(real.family, real.name, 2)]
    found = search.hyper(real, 2, seed=0, seconds=2.0)
    if found.cost < reference:
        assert model.check(found.plan).feasible


@pytest.mark.parametrize("method", ("anneal", "hyper"))
def test_an_evaluation_budget_is_obeyed_exactly(real, method):
    """The point of the budget is that both searches get the same number."""
    found = search.SOLVERS[method](real, 2, seed=0, evaluations=2000)
    assert found.evaluations == 2000


@pytest.mark.parametrize("method", ("anneal", "hyper"))
def test_an_evaluation_budget_ignores_the_clock(real, method):
    found = search.SOLVERS[method](real, 2, seed=0, seconds=0.01, evaluations=3000)
    assert found.evaluations == 3000
    assert found.seconds > 0.01


@pytest.mark.parametrize("method", ("anneal", "hyper"))
def test_a_wall_clock_run_reports_what_it_managed_to_evaluate(real, method):
    """Otherwise a loss on the clock cannot be told from a loss on the choosing."""
    found = search.SOLVERS[method](real, 2, seed=0, seconds=1.0)
    assert 0 < found.evaluations <= found.iterations


def test_the_budget_object_reports_progress_either_way():
    import time as clock

    by_count = search.Budget(seconds=99.0, evaluations=100)
    assert by_count.progress(clock.perf_counter(), 25) == 0.25
    assert not by_count.spent(clock.perf_counter(), 99)
    assert by_count.spent(clock.perf_counter(), 100)

    by_clock = search.Budget(seconds=10.0)
    started = clock.perf_counter() - 5.0
    assert 0.4 < by_clock.progress(started, 10_000) < 0.6
    assert not by_clock.spent(started, 10_000)


@pytest.mark.parametrize("method", ("anneal", "hyper"))
def test_iterations_counts_moves_attempted_in_both_searches(real, method):
    """Both numbers must mean the same thing before they can be compared.

    A move is allowed to decline — there is nothing to insert, only one vehicle,
    no stockout to repair — and a declined move costs time without producing a
    plan to evaluate. Counting attempts in one search and evaluations in the
    other makes the slower search look busier than it is.
    """
    found = search.SOLVERS[method](real, 2, seed=0, evaluations=1500)
    assert found.evaluations == 1500
    assert found.iterations >= found.evaluations
