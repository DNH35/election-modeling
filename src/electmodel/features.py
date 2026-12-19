"""Feature encoding, the shared multinomial-logit model and a small L-BFGS helper."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import torch

from electmodel.simulator import CANDIDATES, EDUCATION, N_REGIONS

K = len(CANDIDATES)
CATEGORICAL = ["region", "education", "urban", "past_vote"]
NUMERIC = ["age", "income", "union_member", "church_weekly"]


def numeric_features(df: pd.DataFrame) -> np.ndarray:
    """Centred and scaled numerics: age, age squared, under-30 flag, log income, union, church."""
    a = (df["age"].to_numpy() - 50) / 15
    return np.c_[a, a ** 2, df["age"].to_numpy() < 30, np.log(df["income"].to_numpy()) - 10.9,
                 df["union_member"].to_numpy(), df["church_weekly"].to_numpy()].astype(float)


def design_matrix(df: pd.DataFrame) -> np.ndarray:
    """A fixed-width float32 design matrix: one-hot categoricals plus scaled numerics.

    The column set does not depend on which levels appear in ``df``, so matrices built from
    different samples line up. The precinct is deliberately excluded: methods that need a
    precinct effect add it explicitly (see :mod:`electmodel.small_area`).
    """
    def onehot(col: str, levels: Sequence[str]) -> np.ndarray:
        return (df[col].astype(str).to_numpy()[:, None] == np.asarray(levels)[None, :]).astype(float)

    return np.hstack([
        onehot("region", [str(r) for r in range(N_REGIONS)]),
        onehot("education", EDUCATION),
        onehot("urban", ["urban", "suburban", "rural"]),
        onehot("past_vote", [*CANDIDATES[:3], "did_not_vote"]),
        numeric_features(df),
    ]).astype(np.float32)


def encode_votes(votes: pd.Series) -> np.ndarray:
    """Candidate names -> integer codes in CANDIDATES order."""
    return votes.map(CANDIDATES.index).to_numpy(copy=True)


def vote_shares(votes: pd.Series) -> np.ndarray:
    """Share of each candidate among ``votes`` (CANDIDATES order)."""
    return votes.value_counts(normalize=True).reindex(CANDIDATES, fill_value=0).to_numpy(copy=True)


def minimize_lbfgs(params: list[torch.Tensor], loss_fn: Callable[[], torch.Tensor],
                   max_iter: int = 300) -> None:
    """Minimize ``loss_fn`` over ``params`` in place with strong-Wolfe L-BFGS."""
    optimizer = torch.optim.LBFGS(params, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    optimizer.step(closure)


class SoftmaxModel:
    """A fitted multinomial logit on :func:`design_matrix` features."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        self.weight, self.bias = weight.detach(), bias.detach()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Vote probabilities, shape (n, 4), columns in CANDIDATES order."""
        x = torch.from_numpy(design_matrix(df))
        return torch.softmax(x @ self.weight + self.bias, 1).numpy().astype(float)


def init_softmax_params(n_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-initialised weight (n_features, K) and bias (K,) with gradients enabled."""
    return (torch.zeros(n_features, K, requires_grad=True), torch.zeros(K, requires_grad=True))
