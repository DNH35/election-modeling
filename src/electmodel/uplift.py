"""Persuasion targeting with an uplift model fitted to a randomized experiment.

The value of contacting a voter is the uplift P(Alder | contacted, x) - P(Alder | not contacted, x),
not P(Alder | x): contacting a sure supporter gains nothing. A vote model cannot estimate uplift.
A randomized experiment can, because contact is independent of everything else. The T-learner
fits P(outcome | x) separately in the contacted and the control arm and ranks voters by the
difference. Because that difference of two fitted models is noisy, both models are kept simple and
regularized.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from electmodel.features import design_matrix, minimize_lbfgs


def _fit_logistic(x: torch.Tensor, y: torch.Tensor, l2: float) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    minimize_lbfgs([w, b], lambda: F.binary_cross_entropy_with_logits(x @ w + b, y)
                   + l2 * w.pow(2).sum())
    return w.detach(), b.detach()


def uplift_scores(experiment: pd.DataFrame, targets: pd.DataFrame, outcome: str = "Alder",
                  l2: float = 1e-3) -> np.ndarray:
    """Estimated change in P(vote == ``outcome``) from contact, for each row of ``targets``.

    ``experiment`` needs the feature columns, ``contacted`` (0/1, randomized) and ``vote``.
    """
    is_outcome = torch.tensor((experiment["vote"] == outcome).to_numpy(), dtype=torch.float32)
    contacted = experiment["contacted"].to_numpy() == 1
    x = torch.from_numpy(design_matrix(experiment))
    xt = torch.from_numpy(design_matrix(targets))
    arm_proba = {}
    for arm in (True, False):
        w, b = _fit_logistic(x[contacted == arm], is_outcome[contacted == arm], l2)
        arm_proba[arm] = torch.sigmoid(xt @ w + b).numpy()
    return arm_proba[True] - arm_proba[False]


def choose_targets(experiment: pd.DataFrame, targets: pd.DataFrame, k: int = 2000,
                   outcome: str = "Alder") -> np.ndarray:
    """The ``voter_id`` of the ``k`` targets with the largest estimated uplift."""
    scores = uplift_scores(experiment, targets, outcome)
    return targets["voter_id"].to_numpy()[np.argsort(-scores)[:k]]
