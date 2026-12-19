import numpy as np

from electmodel import fit_from_precinct_results, log_loss


def test_beats_everyone_votes_like_their_precinct(worlds):
    gains = []
    for world in worlds.values():
        data = world.precinct_results()
        model = fit_from_precinct_results(data["voter_file"], data["results"])
        test = world.labeled_sample(10000, part=1)
        shares = data["results"].div(data["results"].sum(axis=1), axis=0)
        trivial = log_loss(shares.loc[test["precinct"]].to_numpy(), test["vote"])
        gains.append(trivial - log_loss(model.predict_proba(test.drop(columns="vote")), test["vote"]))
    assert np.mean(gains) > 0.12 and min(gains) > 0.0
