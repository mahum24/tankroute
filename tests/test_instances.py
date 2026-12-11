import numpy as np
import pytest

from tankroute import instances


def test_distances_are_rounded_to_the_nearest_integer(toy):
    """The instance readme defines cost as NINT of the Euclidean distance.

    Leaving this unrounded makes every plan look a few per cent cheaper than the
    published figures, which silently invalidates every comparison.
    """
    matrix = toy.distance
    assert matrix[0, 1] == 5.0
    assert matrix[0, 2] == 10.0
    assert matrix[0, 3] == 10.0
    assert np.array_equal(matrix, np.round(matrix))


def test_distance_matrix_is_symmetric_with_a_zero_diagonal(toy):
    matrix = toy.distance
    assert np.array_equal(matrix, matrix.T)
    assert np.array_equal(np.diag(matrix), np.zeros(len(matrix)))


def test_half_distances_round_up_not_to_even(toy):
    """``round`` in Python rounds 0.5 to the even neighbour; NINT does not."""
    from tankroute.instances import _distance_matrix

    matrix = _distance_matrix(np.array([[0.0, 0.0], [0.5, 0.0], [1.5, 0.0]]))
    assert matrix[0, 1] == 1.0
    assert matrix[0, 2] == 2.0


def test_fleet_shares_one_vehicle_capacity(toy):
    """Adding vehicles splits the load rather than multiplying it.

    This is the convention the published multi-vehicle results use. Under the
    other reading a two-vehicle plan comes out cheaper than the proven
    single-vehicle optimum, which is impossible.
    """
    assert toy.capacity_per_vehicle(1) == 100.0
    assert toy.capacity_per_vehicle(2) == 50.0
    assert toy.capacity_per_vehicle(4) == 25.0
    with pytest.raises(ValueError):
        toy.capacity_per_vehicle(0)


def test_safety_stock_raises_the_floor_without_passing_the_tank_size(toy):
    raised = instances.with_safety_stock(toy, 0.5)
    assert np.allclose(raised.min_level, toy.demand * 0.5)
    assert np.all(raised.min_level <= raised.max_level)
    huge = instances.with_safety_stock(toy, 100.0)
    assert np.all(huge.min_level <= huge.max_level)
    assert toy.min_level.sum() == 0.0, "the original instance must not be mutated"


def test_safety_stock_rejects_a_negative_floor(toy):
    with pytest.raises(ValueError):
        instances.with_safety_stock(toy, -0.1)


def test_published_table_splits_family_and_instance():
    assert instances._split_label("absH3high_1n5.dat") == ("highcost_H3", "abs1n5")
    assert instances._split_label("absH6low_3n30.dat") == ("lowcost_H6", "abs3n30")
    assert instances._split_label("nonsense.dat")[0] is None


def test_every_fetched_instance_has_a_published_reference():
    """If a reference is missing the gap for that instance would be invented."""
    paths = instances.available()
    if not paths:
        import pytest

        pytest.skip("benchmark not fetched; run `tankroute fetch`")
    reference = instances.best_known()
    for path in paths:
        for fleet in (2, 3):
            assert (path.parent.name, path.stem, fleet) in reference


def test_real_instance_matches_its_header(real):
    assert real.n_customers == 5
    assert real.horizon == 3
    assert len(real.coords) == real.n_customers + 1
    assert np.all(real.max_level >= real.demand)


def test_only_the_reference_table_this_model_agrees_with_is_fetched():
    """The archive's single-vehicle table scores a tighter variant of the problem.

    Mixing the two would mean reporting a gap against a cost function that is
    not the one being optimised, which no later care could repair.
    """
    assert "best_known_large" not in instances.SOURCES
    assert set(instances.SOURCES) == {"instances_irp.zip", "best_known_small.txt"}
    assert "single-vehicle" in instances.UNUSED_REFERENCE
