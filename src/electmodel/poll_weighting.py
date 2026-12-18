"""Correcting a non-representative poll with post-stratification (MRP).

Who answers a phone poll is not random: older, more educated, churchgoing and non-urban voters
respond more, so raw poll shares lean toward their candidates. Post-stratification fits
P(vote | features) on the poll (regularized) and averages its predictions over the full voter
file. It is valid when response depends only on features in the model (missing at random given
x). If supporters of one candidate refuse polls *because* of that preference, no demographic
reweighting fixes it; ``past_vote`` helps because it measures the preference more directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from electmodel.features import vote_shares
from electmodel.vote_model import fit_vote_model


def raw_poll_shares(poll: pd.DataFrame) -> np.ndarray:
    """Unweighted vote shares in the poll (CANDIDATES order)."""
    return vote_shares(poll["vote"])


def poststratified_shares(poll: pd.DataFrame, voter_file: pd.DataFrame) -> np.ndarray:
    """Forecast vote shares (CANDIDATES order, sums to 1) by fitting a vote model on ``poll``
    and averaging its predicted probabilities over ``voter_file``."""
    shares = fit_vote_model(poll).predict_proba(voter_file).mean(0)
    return shares / shares.sum()
