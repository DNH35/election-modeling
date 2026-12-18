import numpy as np

from electmodel import CANDIDATES, shares_without, shares_without_iia


def test_second_choices_predict_the_transfer(worlds):
    errors, iia_errors = [], []
    for world in worlds.values():
        sample, survey = world.labeled_sample(8000), world.second_choice_survey(1000)
        for dropped in ("Birch", "Dogwood"):
            out = shares_without(sample, survey, dropped)
            assert out.shape == (4,) and np.isclose(out.sum(), 1) and out[CANDIDATES.index(dropped)] == 0
            truth = world.true_shares(without=dropped)
            errors.append(np.abs(out - truth).max())
            iia_errors.append(np.abs(shares_without_iia(sample, dropped) - truth).max())
    assert np.mean(errors) < 0.025 and max(errors) < 0.04
    assert np.mean(errors) < np.mean(iia_errors)
