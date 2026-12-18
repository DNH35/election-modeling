"""Small-area estimation: precinct vote shares from a poll with about 20 answers per precinct.

Two sources are each weak alone. A precinct's own respondents are unbiased but noisy (about 11
points of standard error with 20 people). A demographic model fitted on the whole poll and
averaged over the precinct's voter file (post-stratification) is precise but blind to the
precinct's lean beyond its demographics. The multilevel model combines them: individual
features plus a per-precinct, per-candidate offset, with the offsets shrunk toward zero by an L2
penalty (a Gaussian random effect). The penalty sets how far 20 answers can move a precinct away
from its demographic prediction; precincts with no respondents get the demographic prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from electmodel.features import (
    K,
    design_matrix,
    encode_votes,
    init_softmax_params,
    minimize_lbfgs,
    vote_shares,
)
from electmodel.simulator import CANDIDATES


def raw_precinct_shares(poll: pd.DataFrame, precincts: np.ndarray) -> pd.DataFrame:
    """Unpooled precinct shares from the poll; precincts without respondents get the overall
    poll shares (index: ``precincts``, columns: CANDIDATES)."""
    raw = (pd.crosstab(poll["precinct"], poll["vote"], normalize="index")
           .reindex(columns=CANDIDATES, fill_value=0.0).reindex(index=precincts))
    raw[raw.isna().any(axis=1)] = vote_shares(poll["vote"])
    return raw


def precinct_shares(poll: pd.DataFrame, voter_file: pd.DataFrame,
                    weight_penalty: float = 1.0, offset_penalty: float = 8.0) -> pd.DataFrame:
    """Multilevel regression and post-stratification (MRP) estimates of every precinct's shares.

    Returns a DataFrame indexed by every precinct in ``voter_file`` with CANDIDATES columns.
    ``offset_penalty`` is the precision of the precinct random effects relative to the
    likelihood; ``offset_penalty=inf`` would reduce to pure demographic post-stratification.
    """
    x = torch.from_numpy(design_matrix(poll))
    y = torch.from_numpy(encode_votes(poll["vote"]))
    precincts = np.unique(voter_file["precinct"])
    g = torch.from_numpy(np.searchsorted(precincts, poll["precinct"].to_numpy()))
    weight, bias = init_softmax_params(x.shape[1])
    offset = torch.zeros(len(precincts), K, requires_grad=True)
    n = len(poll)
    minimize_lbfgs(
        [weight, bias, offset],
        lambda: (F.cross_entropy(x @ weight + bias + offset[g], y, reduction="sum")
                 + weight_penalty * weight.pow(2).sum()
                 + offset_penalty * offset.pow(2).sum()) / n,
        max_iter=400)
    xf = torch.from_numpy(design_matrix(voter_file))
    gf = torch.from_numpy(np.searchsorted(precincts, voter_file["precinct"].to_numpy()))
    with torch.no_grad():
        p = torch.softmax(xf @ weight + bias + offset[gf], 1).numpy()
    out = pd.DataFrame(p, columns=CANDIDATES).groupby(voter_file["precinct"].to_numpy()).mean()
    return out.reindex(precincts)
