import numpy as np

from electmodel import CANDIDATES, FEATURES, VoterWorld, seat_race


def test_world_is_deterministic():
    a, b = VoterWorld(7, n_precincts=20, n_per_precinct=50), VoterWorld(7, n_precincts=20, n_per_precinct=50)
    assert a.population.equals(b.population)
    assert a.poll(100)["poll"].equals(b.poll(100)["poll"])


def test_samples_are_disjoint_and_complete(worlds):
    world = worlds[400]
    train, test = world.labeled_sample(8000), world.labeled_sample(10000, part=1)
    assert len(train) == 8000 and len(test) == 10000
    assert not set(train["voter_id"]) & set(test["voter_id"])
    assert list(train.columns) == ["voter_id", *FEATURES, "vote"]
    assert set(train["vote"]) <= set(CANDIDATES)


def test_true_shares_and_results_agree(worlds):
    world = worlds[400]
    data = world.precinct_results()
    counts = data["results"].to_numpy().sum(0)
    assert np.allclose(counts / counts.sum(), world.true_shares())
    without = world.true_shares(without="Dogwood")
    assert without[3] == 0 and np.isclose(without.sum(), 1)


def test_misreport_transition_is_stochastic(worlds):
    t = worlds[400].self_reported_survey(500)["true_transition"]
    assert np.allclose(t.sum(1), 1) and (t >= 0).all()


def test_seat_race_shapes():
    race = seat_race(3)
    assert race["margin"].shape == (435,) and race["local_sd"] > 0 and race["national_sd"] > 0
