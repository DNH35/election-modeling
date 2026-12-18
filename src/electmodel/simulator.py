"""A synthetic electorate with known ground truth.

Each seed draws a new country: 150 precincts in 6 regions, about 60,000 registered voters and four
candidates. Every voter has a latent ideology driven by demographics, region, precinct and personal
noise; each candidate sits at a position on the same axis, and a voter picks the candidate with the
highest random utility. Turnout depends on age, education and past turnout.

Real individual ballots are secret, so no public dataset can be used to check methods that try to
recover them. The simulator exposes the slices of this world that a campaign or pollster would
actually see, plus the ground truth needed to score every method:

    world = VoterWorld(seed=1)
    world.labeled_sample(8000)            # voters with their vote
    world.precinct_results()              # voter file + published precinct counts only
    world.poll(2000)                      # a non-randomly responding phone poll + voter file
    world.second_choice_survey(1000)      # first and second preferences
    world.small_area_poll(3000)           # a random poll, about 20 respondents per precinct
    world.self_reported_survey(5000)      # survey answers where some voters misreport
    world.canvass_experiment(20000)       # a randomized door-knocking experiment
    seat_race(seed)                       # district margins for a seat forecast

Keys starting with ``true_`` and the methods ``true_shares``, ``true_precinct_shares`` and
``canvass_gain`` return ground truth, for evaluation only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CANDIDATES = ["Alder", "Birch", "Cedar", "Dogwood"]
EDUCATION = ["high_school", "some_college", "bachelors", "graduate"]
FEATURES = ["precinct", "region", "age", "education", "urban", "income", "union_member",
            "church_weekly", "past_vote"]
N_REGIONS = 6


class VoterWorld:
    """A simulated country. All datasets drawn from one seed are mutually consistent."""

    def __init__(self, seed: int = 0, n_precincts: int = 150, n_per_precinct: int = 400) -> None:
        rng = np.random.default_rng(seed)
        self.seed = seed
        n_prec = n_precincts
        region_of = rng.integers(0, N_REGIONS, n_prec)
        region_lean = rng.normal(0, 0.35, N_REGIONS)
        precinct_lean = rng.normal(0, 0.2, n_prec)
        # Precincts differ in composition, so precinct results carry information about individuals.
        p_urban = rng.beta(0.7, 0.7, n_prec)
        p_rural = (1 - p_urban) * rng.beta(1.0, 1.5, n_prec)
        age_mean = rng.uniform(35, 60, n_prec)
        edu_mean = rng.uniform(0.6, 2.4, n_prec)
        p_church = rng.beta(2, 4, n_prec)

        precinct = np.repeat(np.arange(n_prec), n_per_precinct)
        n = len(precinct)
        u = rng.random(n)
        urban = np.where(u < p_urban[precinct], "urban",
                         np.where(u < (p_urban + p_rural)[precinct], "rural", "suburban"))
        age = np.clip(rng.normal(age_mean[precinct], 15), 18, 95).astype(int)
        edu = np.clip(np.round(rng.normal(edu_mean[precinct], 0.9)), 0, 3).astype(int)
        income = np.round(np.exp(rng.normal(10.6 + 0.2 * edu + 0.3 * (urban == "urban"), 0.5)), -2)
        union = (rng.random(n) < 0.08 + 0.1 * (edu == 0)).astype(int)
        church = (rng.random(n) < p_church[precinct] + 0.003 * (age - 45)).astype(int)

        # Effects of church, rural, age, education, log income and union membership on ideology.
        w = rng.normal([0.55, 0.45, 0.012, -0.25, 0.6, -0.7], 0.08)
        ideology = (w[0] * church + w[1] * (urban == "rural") - 0.35 * (urban == "urban")
                    + w[2] * (age - 45) + w[3] * (edu - 1.5) + w[4] * (np.log(income) - 10.9)
                    + w[5] * union + region_lean[region_of[precinct]] + precinct_lean[precinct]
                    + rng.normal(0, 0.55, n))
        positions = np.array([-0.8, 0.6, -0.15, 1.4]) + rng.normal(0, 0.1, 4)
        valence = np.array([0.0, 0.0, -0.4, -0.9]) + rng.normal(0, 0.15, 4)
        young = (age < 30).astype(float)
        noise = rng.gumbel(size=(n, 4)) * 0.6
        utility = -1.6 * (ideology[:, None] - positions) ** 2 + valence + noise
        utility[:, 3] += 0.9 * young  # Dogwood appeals to young voters across the spectrum
        vote = utility.argmax(1)

        # The previous election had only Alder, Birch and Cedar, and ideology has drifted since.
        past_ideology = ideology + rng.normal(0, 0.25, n)
        past_u = (-1.6 * (past_ideology[:, None] - positions[:3]) ** 2 + valence[:3]
                  + rng.gumbel(size=(n, 3)) * 0.6)
        voted_last = rng.random(n) < 1 / (1 + np.exp(-(-0.6 + 0.04 * (age - 45) + 0.4 * edu)))
        past_vote = np.where(voted_last, np.array(CANDIDATES[:3])[past_u.argmax(1)], "did_not_vote")
        turnout = 1 / (1 + np.exp(-(-0.4 + 0.03 * (age - 45) + 0.35 * edu + 1.2 * voted_last)))
        voted = rng.random(n) < turnout

        self.population = pd.DataFrame(dict(
            voter_id=np.arange(n), precinct=precinct, region=region_of[precinct], age=age,
            education=np.array(EDUCATION)[edu], urban=urban, income=income, union_member=union,
            church_weekly=church, past_vote=past_vote, voted=voted,
            vote=np.array(CANDIDATES)[vote]))
        self._utility = utility
        self._noise = noise
        self._split = rng.permutation(n)  # disjoint slices for the samples below

    # ------------------------------------------------------------------ ground truth
    def voters(self) -> pd.DataFrame:
        """Everyone who voted, with their vote."""
        return self.population[self.population["voted"]].reset_index(drop=True)

    def true_shares(self, without: str | None = None) -> np.ndarray:
        """Vote shares among those who voted; ``without`` names a candidate who withdraws."""
        u = self._utility[self.population["voted"].to_numpy()].copy()
        if without is not None:
            u[:, CANDIDATES.index(without)] = -np.inf
        return np.bincount(u.argmax(1), minlength=len(CANDIDATES)) / len(u)

    def true_precinct_shares(self) -> pd.DataFrame:
        """Vote shares per precinct (index: precinct, columns: CANDIDATES)."""
        v = self.voters()
        return (pd.crosstab(v["precinct"], v["vote"], normalize="index")
                .reindex(columns=CANDIDATES, fill_value=0.0))

    def canvass_gain(self, ids: np.ndarray, draws: int = 200) -> np.ndarray:
        """Expected extra Alder votes from canvassing each voter, averaged over the voter's noise."""
        ids = np.asarray(ids)
        det = self._utility[ids] - self._noise[ids]
        boost = self._canvass_boost(ids)
        rng = self._rng_for(99)
        gain = np.zeros(len(ids))
        for _ in range(draws):
            u = det + rng.gumbel(size=det.shape) * 0.6
            before = u.argmax(1) == 0
            u[:, 0] += boost
            gain += (u.argmax(1) == 0) & ~before
        return gain / draws

    # ------------------------------------------------------------------ observable datasets
    def labeled_sample(self, n: int = 8000, part: int = 0) -> pd.DataFrame:
        """A random sample of voters with their features and vote. Parts 0-3 are disjoint."""
        return self._voter_rows(part, n)[["voter_id", *FEATURES, "vote"]]

    def precinct_results(self) -> dict:
        """The voter file (features of everyone who voted, no votes) and the published vote
        counts of each precinct (index: precinct, columns: CANDIDATES)."""
        voters = self.voters()
        counts = (pd.crosstab(voters["precinct"], voters["vote"])
                  .reindex(columns=CANDIDATES, fill_value=0))
        return dict(voter_file=voters[["voter_id", *FEATURES]], results=counts,
                    true_votes=voters["vote"].to_numpy())

    def poll(self, n: int = 2000) -> dict:
        """A phone poll of voters and the voter file. Response probability rises with age,
        education and church attendance and falls in urban areas."""
        voters = self.voters()
        edu = voters["education"].map(EDUCATION.index).to_numpy()
        respond = 1 / (1 + np.exp(-(-2.0 + 0.045 * (voters["age"] - 45) + 0.6 * edu
                                     + 0.5 * voters["church_weekly"]
                                     - 0.4 * (voters["urban"] == "urban"))))
        idx = self._rng_for(3).choice(len(voters), size=n, replace=False, p=respond / respond.sum())
        poll = voters.iloc[np.sort(idx)][["voter_id", *FEATURES, "vote"]].reset_index(drop=True)
        return dict(poll=poll, voter_file=voters[["voter_id", *FEATURES]])

    def second_choice_survey(self, n: int = 1000) -> pd.DataFrame:
        """A random sample of voters asked for their first and second choice."""
        rows = self._voter_rows(2, n)
        order = np.argsort(-self._utility[rows["voter_id"].to_numpy()], 1)
        rows = rows[["voter_id", *FEATURES]].copy()
        rows["first_choice"] = np.array(CANDIDATES)[order[:, 0]]
        rows["second_choice"] = np.array(CANDIDATES)[order[:, 1]]
        return rows

    def small_area_poll(self, n: int = 3000) -> dict:
        """A simple random poll of voters (about 20 per precinct) and the voter file."""
        voters = self.voters()
        idx = self._rng_for(5).choice(len(voters), size=n, replace=False)
        poll = voters.iloc[np.sort(idx)][["voter_id", *FEATURES, "vote"]].reset_index(drop=True)
        return dict(poll=poll, voter_file=voters[["voter_id", *FEATURES]])

    def self_reported_survey(self, n: int = 5000) -> dict:
        """A random survey of voters asked whom they voted for, plus the voter file and the
        official precinct counts. A share of Dogwood voters report Birch, and a few percent of
        all respondents name a random other candidate."""
        rng = self._rng_for(6)
        rows = self._voter_rows(3, n)
        shy = rng.uniform(0.25, 0.45)      # Dogwood voters who report Birch
        noise = rng.uniform(0.02, 0.06)    # respondents who name a random other candidate
        true = rows["vote"].map(CANDIDATES.index).to_numpy()
        reported = true.copy()
        reported[(true == 3) & (rng.random(len(true)) < shy)] = 1
        other = rng.random(len(true)) < noise
        reported[other] = (true[other] + rng.integers(1, 4, other.sum())) % 4
        survey = rows[["voter_id", *FEATURES]].copy()
        survey["reported_vote"] = np.array(CANDIDATES)[reported]
        transition = np.full((4, 4), noise / 3) + np.eye(4) * (1 - noise - noise / 3)
        transition[3] *= 1 - shy
        transition[3, 1] += shy
        results = self.precinct_results()
        return dict(survey=survey, voter_file=results["voter_file"], results=results["results"],
                    true_transition=transition, true_shy_rate=shy)

    def canvass_experiment(self, n: int = 20000) -> dict:
        """A randomized experiment: half of ``experiment`` (at random) received a door knock from
        Alder's campaign and ``vote`` is the outcome. ``targets`` are other voters who could be
        canvassed."""
        rng = self._rng_for(8)
        pop = self.voters()
        ids = pop["voter_id"].to_numpy()[rng.permutation(len(pop))]
        exp_ids, target_ids = np.sort(ids[:n]), np.sort(ids[n:2 * n])
        contacted = rng.random(n) < 0.5
        u = self._utility[exp_ids].copy()
        v0 = u.argmax(1)
        u[:, 0] += self._canvass_boost(exp_ids)
        v1 = u.argmax(1)
        experiment = self.population.iloc[exp_ids][["voter_id", *FEATURES]].reset_index(drop=True)
        experiment["contacted"] = contacted.astype(int)
        experiment["vote"] = np.array(CANDIDATES)[np.where(contacted, v1, v0)]
        targets = self.population.iloc[target_ids][["voter_id", *FEATURES]].reset_index(drop=True)
        return dict(experiment=experiment, targets=targets)

    # ------------------------------------------------------------------ internals
    def _rng_for(self, stream: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, stream])

    def _voter_rows(self, part: int, n: int) -> pd.DataFrame:
        idx = self._split[part::4]
        idx = idx[self.population["voted"].to_numpy()[idx]][:n]
        return self.population.iloc[np.sort(idx)].reset_index(drop=True)

    def _canvass_boost(self, ids: np.ndarray) -> np.ndarray:
        """Utility boost for Alder from a knock: larger for under-35s, negative for churchgoers."""
        pop = self.population.iloc[ids]
        return 1.0 + 0.8 * (pop["age"].to_numpy() < 35) - 0.9 * pop["church_weekly"].to_numpy()


def seat_race(seed: int = 0, n_districts: int = 435) -> dict:
    """Forecast margins (Alder minus Birch, in points) for each district, the standard deviation of
    the independent district-level forecast error, and that of the error shared by all districts."""
    rng = np.random.default_rng([seed, 7])
    margin = rng.normal(rng.uniform(-2, 2), 12, n_districts)
    return dict(margin=margin, local_sd=rng.uniform(3, 6), national_sd=rng.uniform(1.5, 4))
