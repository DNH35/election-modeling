"""Shared fixtures: simulated worlds from fixed seeds."""

import pytest
from threadpoolctl import threadpool_limits

from electmodel import VoterWorld

SEEDS = [400, 401, 402]


@pytest.fixture(scope="session")
def worlds() -> dict[int, VoterWorld]:
    return {seed: VoterWorld(seed) for seed in SEEDS}


@pytest.fixture(scope="session", autouse=True)
def single_threaded_blas():
    """The scikit-learn fits here are small; multi-threaded BLAS only adds overhead (up to 100x
    on some machines)."""
    with threadpool_limits(limits=1, user_api="blas"):
        yield
