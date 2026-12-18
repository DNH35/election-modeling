"""Ecological inference: an individual vote model learned from precinct totals only.

Ballots are secret, so no individual vote is observed. What is observed is every voter's
features and precinct, and each precinct's published count per candidate. With individual
probabilities p_i = softmax(W x_i + b), a precinct's expected share is the mean of its voters'
p_i. Its count vector is a sum of independent categorical draws; with hundreds of voters per
precinct, a multinomial on the mean share is an accurate approximation of that likelihood:

    loss = - sum_g sum_k count_gk * log(mean_{i in g} p_ik)

(:func:`electmodel.seats.poisson_binomial_logpmf` gives the exact per-candidate likelihood.)

Individual effects are identified only through variation in precinct *composition*: a
rural-heavy precinct votes more like rural voters. A precinct indicator must not be included,
because it lets the model match every precinct exactly with no individual effects at all (the
"everyone votes like their precinct" baseline). The ecological-fallacy caveat applies: precinct
lean that correlates with demographics is attributed to the demographics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from electmodel.features import K, SoftmaxModel, design_matrix, init_softmax_params


class PrecinctTotals:
    """Precinct-level data in tensor form: voter-to-precinct index, sizes and counts."""

    def __init__(self, voter_file: pd.DataFrame, results: pd.DataFrame) -> None:
        precincts, group = np.unique(voter_file["precinct"].to_numpy(), return_inverse=True)
        self.group = torch.from_numpy(group)
        self.size = torch.bincount(self.group, minlength=len(precincts)).float()
        self.counts = torch.tensor(results.reindex(precincts).fillna(0).to_numpy(),
                                   dtype=torch.float32)

    def nll(self, proba: torch.Tensor) -> torch.Tensor:
        """Multinomial negative log-likelihood per vote of the counts, given individual
        probabilities ``proba`` (one row per voter-file row)."""
        share = (torch.zeros(len(self.size), K).index_add_(0, self.group, proba)
                 / self.size[:, None])
        return -(self.counts * share.clamp_min(1e-8).log()).sum() / self.counts.sum()


def fit_from_precinct_results(voter_file: pd.DataFrame, results: pd.DataFrame,
                              steps: int = 600, lr: float = 0.05, l2: float = 1e-4) -> SoftmaxModel:
    """Fit an individual-level multinomial logit to published precinct counts.

    ``voter_file``: features and precinct of everyone who voted. ``results``: vote counts
    (index: precinct, columns: CANDIDATES). Returns a model with ``predict_proba``.
    """
    x = torch.from_numpy(design_matrix(voter_file))
    totals = PrecinctTotals(voter_file, results)
    weight, bias = init_softmax_params(x.shape[1])
    optimizer = torch.optim.Adam([weight, bias], lr=lr)
    for _ in range(steps):
        loss = totals.nll(torch.softmax(x @ weight + bias, 1)) + l2 * weight.pow(2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return SoftmaxModel(weight, bias)
