"""Fit an individual vote model and turn it into area forecasts.

    python examples/quickstart.py
"""

from electmodel import VoterWorld, aggregate_shares, argmax_shares, fit_vote_model, log_loss

world = VoterWorld(seed=1)
train, test = world.labeled_sample(8000), world.labeled_sample(10000, part=1)

model = fit_vote_model(train)
proba = model.predict_proba(test.drop(columns="vote"))
print(f"held-out log loss: {log_loss(proba, test['vote']):.3f}")

truth = test.groupby("region")["vote"].value_counts(normalize=True).unstack()
print("\nRegion shares from summed probabilities (error vs truth):")
print((aggregate_shares(proba, test["region"]) - truth).round(3))
print("\nRegion shares from counting argmax predictions (error vs truth):")
print((argmax_shares(proba, test["region"]) - truth).round(3))
