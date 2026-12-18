"""Statistical election modelling on a simulated electorate."""

from electmodel.ecological import fit_from_precinct_results
from electmodel.metrics import log_loss, rmse
from electmodel.misreport import fit_with_misreporting
from electmodel.poll_weighting import poststratified_shares, raw_poll_shares
from electmodel.seats import (
    poisson_binomial_logpmf,
    prob_majority,
    prob_majority_independent,
    seat_distribution,
    win_probability,
)
from electmodel.simulator import CANDIDATES, EDUCATION, FEATURES, VoterWorld, seat_race
from electmodel.small_area import precinct_shares, raw_precinct_shares
from electmodel.uplift import choose_targets, uplift_scores
from electmodel.vote_model import (
    aggregate_shares,
    argmax_shares,
    fit_vote_model,
    fit_vote_pipeline,
    overall_share_baseline,
    past_vote_baseline,
    precinct_share_baseline,
)
from electmodel.withdrawal import shares_without, shares_without_iia

__version__ = "0.1.0"

__all__ = [
    "CANDIDATES",
    "EDUCATION",
    "FEATURES",
    "VoterWorld",
    "aggregate_shares",
    "argmax_shares",
    "choose_targets",
    "fit_from_precinct_results",
    "fit_vote_model",
    "fit_vote_pipeline",
    "fit_with_misreporting",
    "log_loss",
    "overall_share_baseline",
    "past_vote_baseline",
    "poisson_binomial_logpmf",
    "poststratified_shares",
    "precinct_share_baseline",
    "precinct_shares",
    "prob_majority",
    "prob_majority_independent",
    "raw_poll_shares",
    "raw_precinct_shares",
    "rmse",
    "seat_distribution",
    "seat_race",
    "shares_without",
    "shares_without_iia",
    "uplift_scores",
    "win_probability",
]
