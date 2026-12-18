"""Forecasting a race after a candidate withdraws.

A multinomial logit fitted to first choices implies independence of irrelevant alternatives
(IIA): remove a candidate and its voters split in proportion to everyone else's shares. Real
voters move to the most *similar* candidate, and first-choice data cannot reveal that, because it
only shows each voter's top choice. A survey of second choices identifies the substitution
pattern directly: move the withdrawn candidate's share according to
P(second choice | first choice = withdrawn).

If m respondents name the withdrawn candidate first, each transfer fraction has a standard error
of at most 0.5 / sqrt(m) (5 points at m = 100). That error is multiplied by the withdrawn
candidate's share, so even a small survey gives a forecast accurate to about a point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from electmodel.features import vote_shares
from electmodel.simulator import CANDIDATES


def shares_without(sample: pd.DataFrame, survey: pd.DataFrame, dropped: str) -> np.ndarray:
    """Vote shares after ``dropped`` withdraws (CANDIDATES order, 0 for ``dropped``).

    ``sample``: voters with their ``vote`` in the full race. ``survey``: voters with
    ``first_choice`` and ``second_choice``.
    """
    shares = vote_shares(sample["vote"])
    transfer = vote_shares(survey.loc[survey["first_choice"] == dropped, "second_choice"])
    d = CANDIDATES.index(dropped)
    out = shares + shares[d] * transfer
    out[d] = 0.0
    return out / out.sum()


def shares_without_iia(sample: pd.DataFrame, dropped: str) -> np.ndarray:
    """The IIA baseline: the withdrawn candidate's share is split in proportion to the others."""
    out = vote_shares(sample["vote"])
    out[CANDIDATES.index(dropped)] = 0.0
    return out / out.sum()
