import numpy as np
import pytest

from tankroute.instances import Instance


@pytest.fixture
def toy() -> Instance:
    """Three customers, two periods, arithmetic small enough to check by hand."""
    return Instance(
        name="toy",
        family="test",
        horizon=2,
        vehicle_capacity=100.0,
        coords=np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 10.0], [6.0, 8.0]]),
        supplier_start=200.0,
        supplier_production=50.0,
        supplier_holding=0.1,
        start_level=np.array([20.0, 30.0, 40.0]),
        max_level=np.array([40.0, 60.0, 80.0]),
        min_level=np.array([0.0, 0.0, 0.0]),
        demand=np.array([20.0, 30.0, 40.0]),
        holding=np.array([0.2, 0.3, 0.4]),
    )


@pytest.fixture
def real():
    """A benchmark instance, skipped when the data has not been fetched."""
    from tankroute import instances

    if not (instances.INSTANCE_DIR / "highcost_H3" / "abs1n5.dat").exists():
        pytest.skip("benchmark not fetched; run `tankroute fetch`")
    return instances.load("abs1n5", "highcost_H3")
