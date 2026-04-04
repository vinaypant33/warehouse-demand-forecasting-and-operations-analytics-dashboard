import pytest

from wops.demand import daily_lines
from wops.simulate import simulate


@pytest.fixture(scope="session")
def sim():
    """Four months of the network: enough for 28-day levels and a short backtest."""
    return simulate(days=120, seed=3)


@pytest.fixture(scope="session")
def series(sim):
    return daily_lines(sim.batches)
