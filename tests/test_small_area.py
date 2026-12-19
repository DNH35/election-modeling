import numpy as np

from electmodel import precinct_shares, raw_precinct_shares, rmse


def test_shrinkage_beats_raw_precinct_averages(worlds):
    ratios = []
    for world in worlds.values():
        data = world.small_area_poll(3000)
        truth = world.true_precinct_shares()
        est = precinct_shares(data["poll"], data["voter_file"]).reindex(truth.index)
        assert not est.isna().any().any()
        raw = raw_precinct_shares(data["poll"], truth.index.to_numpy())
        assert np.allclose(raw.sum(axis=1), 1)
        ratios.append(rmse(est, truth) / rmse(raw, truth))
    assert np.mean(ratios) < 0.6
