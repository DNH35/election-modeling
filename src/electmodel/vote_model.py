"""Individual vote prediction from labelled voters, with baselines and aggregation.

The model is used two ways: to rank individuals and to add up expected votes for an area. Both
need calibrated probabilities, so the training objective and the metric are log loss, and area
totals are sums of probabilities, never counts of argmax predictions (a candidate with 10% of
the vote is rarely anyone's single most likely choice, so argmax counts erase it). For the same
reason no class reweighting is applied.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, TargetEncoder

from electmodel.features import (
    CATEGORICAL,
    NUMERIC,
    SoftmaxModel,
    design_matrix,
    encode_votes,
    init_softmax_params,
    minimize_lbfgs,
    numeric_features,
    vote_shares,
)
from electmodel.simulator import CANDIDATES

Predictor = Callable[[pd.DataFrame], np.ndarray]


def overall_share_baseline(train: pd.DataFrame) -> Predictor:
    """Every voter gets the overall training vote shares."""
    shares = vote_shares(train["vote"])
    return lambda df: np.tile(shares, (len(df), 1))


def past_vote_baseline(train: pd.DataFrame) -> Predictor:
    """Every voter gets the vote shares of training voters with the same ``past_vote``."""
    table = (pd.crosstab(train["past_vote"], train["vote"], normalize="index")
             .reindex(columns=CANDIDATES, fill_value=0))
    overall = vote_shares(train["vote"])

    def predict(df: pd.DataFrame) -> np.ndarray:
        p = table.reindex(df["past_vote"]).fillna(pd.Series(overall, index=CANDIDATES)).to_numpy()
        return p * 0.98 + 0.005  # keep every candidate possible
    return predict


def precinct_share_baseline(train: pd.DataFrame, prior_strength: float = 20.0) -> Predictor:
    """Every voter gets their precinct's training shares, shrunk toward the overall shares with
    ``prior_strength`` pseudo-votes (a Dirichlet prior). Unseen precincts get the overall shares."""
    overall = vote_shares(train["vote"])
    counts = (pd.crosstab(train["precinct"], train["vote"])
              .reindex(columns=CANDIDATES, fill_value=0).to_numpy())
    table = (counts + prior_strength * overall) / (counts.sum(1, keepdims=True) + prior_strength)
    lookup = dict(zip(np.unique(train["precinct"]), table, strict=True))
    return lambda df: np.array([lookup.get(p, overall) for p in df["precinct"]])


def fit_vote_model(train: pd.DataFrame, l2: float = 1e-3) -> SoftmaxModel:
    """Multinomial logistic regression with an L2 penalty, fitted by L-BFGS.

    ``train`` needs the feature columns and ``vote``. On 8,000 rows of mostly categorical data
    this beats default gradient-boosted trees, and its probabilities are calibrated.
    """
    x = torch.from_numpy(design_matrix(train))
    y = torch.from_numpy(encode_votes(train["vote"]))
    weight, bias = init_softmax_params(x.shape[1])
    minimize_lbfgs([weight, bias],
                   lambda: F.cross_entropy(x @ weight + bias, y) + l2 * weight.pow(2).sum())
    return SoftmaxModel(weight, bias)


def fit_vote_pipeline(train: pd.DataFrame, C: float = 1.0) -> Pipeline:
    """A scikit-learn multinomial logit that also uses the 150-level ``precinct`` column.

    The precinct is target-encoded with :class:`sklearn.preprocessing.TargetEncoder`, which
    cross-fits in ``fit_transform`` (each row is encoded by folds that did not see its label) and
    shrinks small precincts toward the prior. An in-sample target encoding would leak each
    voter's own label into their features and overfit.
    """
    columns = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", FunctionTransformer(numeric_features), NUMERIC),
        ("precinct", TargetEncoder(target_type="multiclass"), ["precinct"]),
    ])
    model = make_pipeline(columns, LogisticRegression(C=C, max_iter=3000))
    model.fit(train, encode_votes(train["vote"]))
    return model


def aggregate_shares(proba: np.ndarray, groups: np.ndarray | pd.Series) -> pd.DataFrame:
    """Expected vote shares per group: the mean of individual probabilities (index: group,
    columns: CANDIDATES). By linearity of expectation this is the expected share."""
    df = pd.DataFrame(np.asarray(proba, float), columns=CANDIDATES)
    return df.groupby(np.asarray(groups)).mean().rename_axis(getattr(groups, "name", None))


def argmax_shares(proba: np.ndarray, groups: np.ndarray | pd.Series) -> pd.DataFrame:
    """Shares of argmax predictions per group: the biased aggregate, kept for comparison."""
    top = np.eye(len(CANDIDATES))[np.asarray(proba).argmax(1)]
    return aggregate_shares(top, groups)
