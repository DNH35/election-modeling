import numpy as np

from electmodel import choose_targets


def test_uplift_targeting_captures_most_of_the_attainable_gain(worlds):
    scores = []
    for world in worlds.values():
        data = world.canvass_experiment(20000)
        targets = data["targets"]
        picks = np.unique(choose_targets(data["experiment"], targets, 2000))
        assert len(picks) == 2000 and np.isin(picks, targets["voter_id"]).all()
        ids = targets["voter_id"].to_numpy()
        gain = world.canvass_gain(ids)
        scores.append(gain[np.searchsorted(ids, picks)].sum() / np.sort(gain)[-2000:].sum())
    assert np.mean(scores) > 0.5
