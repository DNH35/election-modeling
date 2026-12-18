import itertools
import math
import time

import numpy as np
import pytest
import torch

from electmodel import (
    poisson_binomial_logpmf,
    prob_majority,
    prob_majority_independent,
    seat_distribution,
    seat_race,
    win_probability,
)


def _brute_counts(P):
    n, k = P.shape
    for votes in itertools.product(range(k), repeat=n):
        yield np.bincount(votes, minlength=k), float(np.prod(P[np.arange(n), votes]))


@pytest.mark.parametrize("n", [0, 1, 5, 10])
def test_seat_distribution_matches_enumeration(n):
    p = np.random.default_rng(n).random(n)
    expected = np.zeros(n + 1)
    for bits in itertools.product([0, 1], repeat=n):
        expected[sum(bits)] += np.prod(np.where(bits, p, 1 - p))
    assert np.allclose(seat_distribution(p), expected, atol=1e-12)


def test_seat_distribution_large():
    big = seat_distribution(np.full(400, 0.3))
    assert abs(big.sum() - 1) < 1e-9 and abs(big @ np.arange(401) - 120) < 1e-6


def test_log_space_dp_is_exact_and_differentiable():
    z = torch.tensor([3.0, -2.0, 0.5, 40.0, -40.0, 1.5], dtype=torch.float64, requires_grad=True)
    q = torch.sigmoid(z).detach().numpy()
    dist = seat_distribution(q)
    for k in range(7):
        assert math.isclose(math.exp(poisson_binomial_logpmf(z, k).item()), dist[k],
                            rel_tol=1e-6, abs_tol=1e-12)
    poisson_binomial_logpmf(z, 3).backward()
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("seed", [400, 401, 402])
def test_prob_majority_matches_monte_carlo(seed):
    race = seat_race(seed)
    start = time.time()
    exact = prob_majority(race["margin"], race["local_sd"], race["national_sd"])
    assert time.time() - start < 10.0  # generous budget: CI runners vary
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(25):
        shared = rng.normal(0, race["national_sd"], (4000, 1))
        local = rng.normal(0, race["local_sd"], (4000, len(race["margin"])))
        hits += ((race["margin"] + shared + local > 0).sum(1) > len(race["margin"]) // 2).sum()
    monte_carlo = hits / 100_000
    assert abs(exact - monte_carlo) < 0.01
    naive = prob_majority_independent(race["margin"], race["local_sd"], race["national_sd"])
    assert abs(naive - monte_carlo) > abs(exact - monte_carlo)


@pytest.mark.parametrize("n,k", [(1, 2), (5, 3), (7, 4), (6, 2)])
def test_win_probability_matches_enumeration(n, k):
    P = np.random.default_rng(n * 10 + k).dirichlet(np.ones(k), n)
    for cand in range(k):
        expected = sum(prob for counts, prob in _brute_counts(P)
                       if all(counts[cand] > counts[j] for j in range(k) if j != cand))
        assert abs(win_probability(P, cand) - expected) < 1e-10


def test_win_probability_scales_to_forty_voters():
    P = np.random.default_rng(1).dirichlet(np.ones(4), 40)
    total = sum(win_probability(P, c) for c in range(4))
    assert 0.5 < total <= 1.0 + 1e-9  # the remainder is ties
