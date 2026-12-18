"""Exact seat distribution with a correlated national polling error.

    python examples/seat_forecast.py
"""

import numpy as np
from scipy.stats import norm

from electmodel import prob_majority, prob_majority_independent, seat_distribution, seat_race

race = seat_race(seed=401)
margin, local_sd, national_sd = race["margin"], race["local_sd"], race["national_sd"]
print(f"{len(margin)} districts, local error sd {local_sd:.1f} pts, national error sd {national_sd:.1f} pts")

dist = seat_distribution(norm.cdf(margin / np.hypot(local_sd, national_sd)))
print(f"expected seats (independent districts): {dist @ np.arange(len(dist)):.1f}")
correlated = prob_majority(margin, local_sd, national_sd)
independent = prob_majority_independent(margin, local_sd, national_sd)
print(f"P(majority), shared error integrated out: {correlated:.3f}")
print(f"P(majority), districts independent:      {independent:.3f}")
