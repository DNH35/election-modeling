import numpy as np

from electmodel import poststratified_shares


def test_poststratification_corrects_a_biased_poll(worlds):
    errors = []
    for world in worlds.values():
        data = world.poll(2000)
        forecast = poststratified_shares(data["poll"], data["voter_file"])
        assert forecast.shape == (4,) and np.isclose(forecast.sum(), 1)
        errors.append(np.abs(forecast - world.true_shares()).max())
    assert np.mean(errors) < 0.025
