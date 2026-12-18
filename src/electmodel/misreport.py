"""Learning true votes from misreported survey answers, anchored by official totals.

Observed: features and a possibly wrong self-reported vote for survey respondents, and the true
vote counts of every precinct. Hidden: each respondent's true vote and the reporting channel
T[k, j] = P(reports j | truly voted k). A report has likelihood

    P(report = j | x) = sum_k P(true = k | x) T[k, j].

From the survey alone this is not identifiable: "Dogwood is small and its voters are honest" and
"Dogwood is bigger and 40% of its voters say Birch" fit the reports equally well. The official
counts break the tie, since they fix how many true votes each candidate has in each precinct. The
joint likelihood (survey reports through T, plus the precinct-count likelihood from
:mod:`electmodel.ecological`) identifies both P(true | x) and T. T is initialised near the identity
so that the fit starts from "respondents mostly tell the truth" rather than a relabelled solution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from electmodel.ecological import PrecinctTotals
from electmodel.features import SoftmaxModel, design_matrix, encode_votes, init_softmax_params


class MisreportModel(SoftmaxModel):
    """A model of the true vote, plus the estimated reporting channel ``transition`` (4 x 4,
    rows: true vote, columns: reported vote, rows sum to 1)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, transition: np.ndarray) -> None:
        super().__init__(weight, bias)
        self.transition = transition


def fit_with_misreporting(survey: pd.DataFrame, voter_file: pd.DataFrame, results: pd.DataFrame,
                          steps: int = 800, lr: float = 0.05,
                          l2: float = 1e-4) -> MisreportModel:
    """Jointly fit P(true vote | x) and the misreporting matrix.

    ``survey``: features and ``reported_vote``. ``voter_file`` and ``results``: as in
    :func:`electmodel.ecological.fit_from_precinct_results`.
    """
    x = torch.from_numpy(design_matrix(survey))
    reported = torch.from_numpy(encode_votes(survey["reported_vote"]))
    xf = torch.from_numpy(design_matrix(voter_file))
    totals = PrecinctTotals(voter_file, results)
    weight, bias = init_softmax_params(x.shape[1])
    t_logits = (4.0 * torch.eye(weight.shape[1])).requires_grad_()
    optimizer = torch.optim.Adam([weight, bias, t_logits], lr=lr)
    for _ in range(steps):
        transition = torch.softmax(t_logits, 1)
        p_report = torch.softmax(x @ weight + bias, 1) @ transition
        survey_nll = -p_report.gather(1, reported[:, None]).clamp_min(1e-8).log().mean()
        count_nll = totals.nll(torch.softmax(xf @ weight + bias, 1))
        loss = survey_nll + count_nll + l2 * weight.pow(2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return MisreportModel(weight, bias, torch.softmax(t_logits, 1).detach().numpy().astype(float))
