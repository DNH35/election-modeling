"""Evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from electmodel.features import encode_votes


def log_loss(proba: np.ndarray, votes: pd.Series) -> float:
    """Mean negative log-likelihood of observed votes (candidate names) under ``proba`` (n, 4)."""
    proba = np.asarray(proba, float)
    y = encode_votes(votes)
    if proba.ndim != 2 or len(proba) != len(y) or not np.allclose(proba.sum(1), 1, atol=1e-4):
        raise ValueError("proba must have one row per vote, each summing to 1")
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1))))


def rmse(estimate: pd.DataFrame | np.ndarray, truth: pd.DataFrame | np.ndarray) -> float:
    """Root mean squared error over all cells."""
    return float(np.sqrt(np.mean((np.asarray(estimate, float) - np.asarray(truth, float)) ** 2)))
