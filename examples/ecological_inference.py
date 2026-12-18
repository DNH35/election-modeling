"""Learn individual vote probabilities from precinct totals alone, then correct a misreporting survey.

    python examples/ecological_inference.py
"""

import numpy as np

from electmodel import CANDIDATES, VoterWorld, fit_from_precinct_results, fit_with_misreporting, log_loss

world = VoterWorld(seed=1)
test = world.labeled_sample(10000, part=1)
features = test.drop(columns="vote")

data = world.precinct_results()
model = fit_from_precinct_results(data["voter_file"], data["results"])
precinct_share = data["results"].div(data["results"].sum(1), axis=0).loc[test["precinct"]].to_numpy()
print("log loss on individual votes never seen in training")
print(f"  everyone votes like their precinct: {log_loss(precinct_share, test['vote']):.3f}")
print(f"  model fitted to precinct totals:    {log_loss(model.predict_proba(features), test['vote']):.3f}")

survey = world.self_reported_survey(5000)
fit = fit_with_misreporting(survey["survey"], survey["voter_file"], survey["results"])
np.set_printoptions(precision=3, suppress=True)
print("\nP(reported vote | true vote), rows and columns in order", CANDIDATES)
print("estimated:\n", fit.transition)
print("truth:\n", survey["true_transition"])
