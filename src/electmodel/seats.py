"""Exact seat and vote-count distributions by dynamic programming.

The number of seats won is a sum of independent Bernoullis (a Poisson-binomial). There are 2^n
outcomes, but a DP over districts that keeps only P(s seats so far) is exact in O(n^2):

    new[s] = dist[s] (1 - p_i) + dist[s - 1] p_i.

Forecast errors are not independent across districts: a national polling error moves all of
them together. Conditional on the national error the districts are independent, so the DP runs
for each value of the shared error and the results are integrated over its distribution.
Treating districts as independent with the marginal win probabilities gets every district right
and the total badly wrong (far too confident), because it lets errors cancel that in reality move
together.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm


def seat_distribution(p: np.ndarray) -> np.ndarray:
    """P(exactly s successes), s = 0..n, for independent Bernoullis with probabilities ``p``."""
    dist = np.array([1.0])
    for q in np.asarray(p, float):
        dist = np.r_[dist * (1 - q), 0.0] + np.r_[0.0, dist * q]
    return dist


def prob_majority(margin: np.ndarray, local_sd: float, national_sd: float,
                  n_nodes: int = 101) -> float:
    """P(more than half the seats) when district i is won iff
    ``margin[i] + national + local[i] > 0``, with national ~ N(0, national_sd^2) shared by all
    districts and local[i] ~ N(0, local_sd^2) independent.

    The shared error is integrated on an evenly spaced grid over +-6 standard deviations.
    Gauss-Hermite quadrature looks natural but is inaccurate here: given the national error,
    P(majority) is close to a step function.
    """
    margin = np.asarray(margin, float)
    nodes = np.linspace(-6, 6, n_nodes)
    weights = norm.pdf(nodes)
    weights /= weights.sum()
    need = len(margin) // 2 + 1
    return float(sum(w * seat_distribution(norm.cdf((margin + national_sd * z) / local_sd))[need:].sum()
                     for z, w in zip(nodes, weights, strict=True)))


def prob_majority_independent(margin: np.ndarray, local_sd: float, national_sd: float) -> float:
    """The naive answer: districts treated as independent, each with its marginal probability."""
    p = norm.cdf(np.asarray(margin, float) / math.hypot(local_sd, national_sd))
    return float(seat_distribution(p)[len(p) // 2 + 1:].sum())


def poisson_binomial_logpmf(logits: torch.Tensor, k: int) -> torch.Tensor:
    """log P(exactly k successes) for independent Bernoullis with P(success) = sigmoid(logits).

    The same DP in log space, so it is stable for logits of any magnitude and differentiable by
    autograd: it is an exact likelihood for aggregate counts and can be used as a training loss.
    Uses logsigmoid(z) and logsigmoid(-z) rather than log(1 - sigmoid(z)). The gradient with
    respect to each logit is P(item i succeeded | k successes) - p_i.
    """
    log_dist = torch.zeros(1, dtype=logits.dtype)
    neg_inf = torch.tensor([-math.inf], dtype=logits.dtype)
    for z in logits:
        stay = torch.cat([log_dist + F.logsigmoid(-z), neg_inf])
        move = torch.cat([neg_inf, log_dist + F.logsigmoid(z)])
        log_dist = torch.logaddexp(stay, move)
    return log_dist[k]


def win_probability(proba: np.ndarray, candidate: int) -> float:
    """P(``candidate`` gets strictly more votes than every other candidate), where voter i votes
    for candidate k independently with probability ``proba[i, k]``.

    Exact DP over vote-count vectors: the state is the counts of candidates 0..K-2 (the last is
    implied by the number of voters processed), a dense array of shape (n+1,)^(K-1). Cost
    O(n^K * K), fine for a few dozen voters and four candidates. For large n use a Gaussian
    approximation of the count vector or simulation.
    """
    proba = np.asarray(proba, float)
    n, k = proba.shape
    shape = (n + 1,) * (k - 1)
    dist = np.zeros(shape)
    dist[(0,) * (k - 1)] = 1.0
    for i in range(n):
        new = dist * proba[i, k - 1]
        for j in range(k - 1):
            src = [slice(None)] * (k - 1)
            dst = [slice(None)] * (k - 1)
            src[j], dst[j] = slice(0, n), slice(1, n + 1)
            moved = np.zeros(shape)
            moved[tuple(dst)] = dist[tuple(src)]
            new += moved * proba[i, j]
        dist = new
    counts = list(np.meshgrid(*[np.arange(n + 1)] * (k - 1), indexing="ij"))
    counts.append(n - sum(counts))
    wins = counts[-1] >= 0
    for j in range(k):
        if j != candidate:
            wins &= counts[candidate] > counts[j]
    return float(dist[wins].sum())
