# electmodel

[![CI](https://github.com/DNH35/election-modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/DNH35/election-modeling/actions/workflows/ci.yml)

**Statistical election modelling on a simulated electorate.** Individual ballots are secret, so
there is no public dataset on which to check methods that infer how people voted. `electmodel`
ships a synthetic-electorate simulator with full ground truth and, on top of it, a set of methods
for the problems that come up in real campaign and polling work: learning individual vote models
from precinct totals alone, correcting biased polls, forecasting a race after a candidate drops
out, estimating small areas, fixing misreported survey answers, computing exact seat
distributions under correlated errors, and targeting persuasion with uplift models.

Every method is benchmarked against the naive answer it replaces.

## Results

Means over three simulated worlds (seeds 400-402), from
[`examples/benchmark.py`](examples/benchmark.py). Lower is better except for the uplift row.

| Method | Question it answers | Metric | Naive baseline | Baseline | Method |
|---|---|---|---|---|---|
| Multinomial logit (`fit_vote_model`) | How will each voter vote? | held-out log loss | `past_vote` alone | 1.028 | **0.816** |
| Summed probabilities (`aggregate_shares`) | What share will each region give each candidate? | worst region share error | counting argmax predictions | 0.198 | **0.031** |
| Target-encoded precinct pipeline (`fit_vote_pipeline`) | Can a 150-level feature help without leaking labels? | held-out log loss | shrunk precinct shares | 1.202 | **0.803** |
| Ecological inference (`fit_from_precinct_results`) | How did individuals vote, given only precinct totals? | held-out log loss | everyone votes like their precinct | 1.173 | **0.937** |
| Post-stratification (`poststratified_shares`) | What is the result, given a poll with non-random response? | worst candidate share error | raw poll | 0.073 | **0.013** |
| Second-choice transfer (`shares_without`) | What happens if a candidate withdraws? | worst candidate share error | IIA proportional split | 0.120 | **0.010** |
| Multilevel MRP (`precinct_shares`) | What are the shares in each precinct, from ~20 respondents each? | precinct share RMSE | raw precinct averages | 0.086 | **0.037** |
| Misreport correction (`fit_with_misreporting`) | How did people vote, when some survey answers are wrong? | log loss on true votes | model fitted to the reports | 0.875 | **0.812** |
| Seat DP with shared error (`prob_majority`) | What is P(majority) across 435 districts with correlated errors? | abs. error vs 200k-draw Monte Carlo | districts treated as independent | 0.302 | **0.001** |
| T-learner uplift (`choose_targets`) | Whom should the campaign canvass? | share of best attainable votes gained (top 2,000) | likeliest Alder voters | 0.068 | **0.591** |

The derivations, identifiability arguments and failure modes are in [docs/methods.md](docs/methods.md).

## Install

```bash
git clone https://github.com/DNH35/election-modeling.git
cd election-modeling
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.10+, NumPy, pandas, SciPy, scikit-learn and PyTorch (CPU is enough).

## Quickstart

```python
from electmodel import VoterWorld, aggregate_shares, fit_from_precinct_results, fit_vote_model, log_loss

world = VoterWorld(seed=1)                       # ~60,000 registered voters, 150 precincts
train = world.labeled_sample(8000)
test = world.labeled_sample(10000, part=1)       # disjoint voters

model = fit_vote_model(train)
proba = model.predict_proba(test.drop(columns="vote"))
print(log_loss(proba, test["vote"]))             # 0.748
print(aggregate_shares(proba, test["region"]))   # expected shares per region

# Ballots are secret: learn the same kind of model from precinct totals only.
data = world.precinct_results()
eco = fit_from_precinct_results(data["voter_file"], data["results"])
print(log_loss(eco.predict_proba(test.drop(columns="vote")), test["vote"]))   # 0.831
```

More in [`examples/`](examples):

| Script | What it shows |
|---|---|
| `quickstart.py` | vote model; region totals from summed probabilities vs argmax counts |
| `ecological_inference.py` | learning from precinct totals; recovering a misreporting matrix |
| `seat_forecast.py` | exact seat distribution and P(majority) with a shared national error |
| `benchmark.py` | every method against its baseline (the table above), about a minute on a laptop CPU |

## Tests

```bash
pytest                  # full suite
pytest -m "not slow"    # what CI runs
```

Statistical tests fit each method on three fixed seeds and assert it beats its baseline by a
margin; exact algorithms are checked against brute-force enumeration and Monte Carlo.

## Project structure

```
src/electmodel/
  simulator.py       VoterWorld: synthetic electorate, observable datasets and ground truth; seat_race
  features.py        design matrix, shared softmax model, L-BFGS helper
  metrics.py         log loss, RMSE
  vote_model.py      baselines, multinomial logit, scikit-learn pipeline, aggregation
  ecological.py      individual model from precinct totals
  poll_weighting.py  post-stratification of a biased poll
  withdrawal.py      vote transfer after a withdrawal
  small_area.py      multilevel regression and post-stratification by precinct
  misreport.py       noisy self-reports anchored by official totals
  seats.py           Poisson-binomial DP, correlated-error seat forecasts, multi-candidate win probability
  uplift.py          T-learner uplift scores and targeting
tests/               one test module per source module
examples/            runnable scripts
docs/methods.md      technical write-up
```

## License

MIT. See [LICENSE](LICENSE).
