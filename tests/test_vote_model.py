import numpy as np
import pandas as pd

from electmodel import (
    CANDIDATES,
    aggregate_shares,
    fit_vote_model,
    fit_vote_pipeline,
    log_loss,
    overall_share_baseline,
    past_vote_baseline,
    precinct_share_baseline,
    rmse,
)


def test_baselines(worlds):
    world = worlds[400]
    train, test = world.labeled_sample(8000), world.labeled_sample(10000, part=1)
    feats = test.drop(columns="vote")
    overall = overall_share_baseline(train)(feats)
    assert np.allclose(overall[0], train["vote"].value_counts(normalize=True).reindex(CANDIDATES))
    p = precinct_share_baseline(train, prior_strength=20)(feats)
    rows = train[train["precinct"] == test["precinct"].iloc[0]]
    counts = rows["vote"].value_counts().reindex(CANDIDATES, fill_value=0).to_numpy()
    assert np.allclose(p[0], (counts + 20 * overall[0]) / (len(rows) + 20))
    assert log_loss(p, test["vote"]) < log_loss(overall, test["vote"])


def test_vote_model_beats_past_vote_and_aggregates(worlds):
    gains, region_errors = [], []
    for world in worlds.values():
        train, test = world.labeled_sample(8000), world.labeled_sample(10000, part=1)
        feats = test.drop(columns="vote")
        proba = fit_vote_model(train).predict_proba(feats)
        gains.append(log_loss(past_vote_baseline(train)(feats), test["vote"]) - log_loss(proba, test["vote"]))
        truth = pd.crosstab(test["region"], test["vote"], normalize="index").reindex(columns=CANDIDATES)
        region_errors.append(np.abs(aggregate_shares(proba, test["region"]) - truth).to_numpy().max())
    assert np.mean(gains) > 0.1
    assert max(region_errors) < 0.05


def test_pipeline_with_target_encoded_precinct(worlds):
    gains = []
    for world in worlds.values():
        train, test = world.labeled_sample(8000), world.labeled_sample(10000, part=1)
        feats = test.drop(columns="vote")
        base = log_loss(precinct_share_baseline(train)(feats), test["vote"])
        gains.append(base - log_loss(fit_vote_pipeline(train).predict_proba(feats), test["vote"]))
    assert np.mean(gains) > 0.30 and min(gains) > 0.18


def test_precinct_aggregation_matches_published_results(worlds):
    world = worlds[401]
    data = world.precinct_results()
    proba = fit_vote_model(world.labeled_sample(8000)).predict_proba(data["voter_file"])
    pred = aggregate_shares(proba, data["voter_file"]["precinct"])
    assert list(pred.columns) == CANDIDATES
    first = data["voter_file"]["precinct"].to_numpy() == pred.index[0]
    assert np.allclose(pred.iloc[0], proba[first].mean(0))
    truth = data["results"].div(data["results"].sum(axis=1), axis=0).loc[pred.index]
    assert rmse(pred, truth) < 0.05
