import numpy as np
import pytest

from electmodel import fit_vote_model, fit_with_misreporting, log_loss


@pytest.mark.slow  # two joint fits on 60,000 voters per world
def test_recovers_true_votes_and_channel(worlds):
    gains, t_errors = [], []
    for world in worlds.values():
        data = world.self_reported_survey(5000)
        model = fit_with_misreporting(data["survey"], data["voter_file"], data["results"])
        test = world.labeled_sample(10000, part=1)
        feats = test.drop(columns="vote")
        naive = fit_vote_model(data["survey"].rename(columns={"reported_vote": "vote"}))
        gains.append(log_loss(naive.predict_proba(feats), test["vote"])
                     - log_loss(model.predict_proba(feats), test["vote"]))
        assert model.transition.shape == (4, 4) and np.allclose(model.transition.sum(1), 1)
        t_errors.append(abs(model.transition[3, 1] - data["true_transition"][3, 1]))
    assert np.mean(gains) > 0.03 and max(t_errors) < 0.12
