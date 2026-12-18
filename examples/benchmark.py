"""Score every method against its naive baseline on three simulated worlds (seeds 400-402).

Prints a Markdown table; the README's results table is this script's output.

    python examples/benchmark.py
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from electmodel import (
    CANDIDATES,
    VoterWorld,
    aggregate_shares,
    argmax_shares,
    choose_targets,
    fit_from_precinct_results,
    fit_vote_model,
    fit_vote_pipeline,
    fit_with_misreporting,
    log_loss,
    past_vote_baseline,
    poststratified_shares,
    precinct_share_baseline,
    precinct_shares,
    prob_majority,
    prob_majority_independent,
    raw_poll_shares,
    raw_precinct_shares,
    rmse,
    seat_race,
    shares_without,
    shares_without_iia,
)

SEEDS = [400, 401, 402]
Row = tuple[str, str, str, float, float]


def vote_model(world: VoterWorld) -> list[Row]:
    train, test = world.labeled_sample(8000), world.labeled_sample(10000, part=1)
    feats = test.drop(columns="vote")
    proba = fit_vote_model(train).predict_proba(feats)
    truth = pd.crosstab(test["region"], test["vote"], normalize="index").reindex(columns=CANDIDATES)
    return [
        ("Vote model (multinomial logit)", "held-out log loss", "`past_vote` alone",
         log_loss(proba, test["vote"]), log_loss(past_vote_baseline(train)(feats), test["vote"])),
        ("Region totals from probabilities", "worst region share error", "counting argmax predictions",
         float(np.abs(aggregate_shares(proba, test["region"]) - truth).to_numpy().max()),
         float(np.abs(argmax_shares(proba, test["region"]) - truth).to_numpy().max())),
        ("Pipeline + target-encoded precinct", "held-out log loss", "shrunk precinct shares",
         log_loss(fit_vote_pipeline(train).predict_proba(feats), test["vote"]),
         log_loss(precinct_share_baseline(train)(feats), test["vote"])),
    ]


def ecological(world: VoterWorld) -> list[Row]:
    data = world.precinct_results()
    test = world.labeled_sample(10000, part=1)
    shares = data["results"].div(data["results"].sum(1), axis=0)
    model = fit_from_precinct_results(data["voter_file"], data["results"])
    return [("Ecological inference (totals only)", "held-out log loss", "everyone votes like their precinct",
             log_loss(model.predict_proba(test.drop(columns="vote")), test["vote"]),
             log_loss(shares.loc[test["precinct"]].to_numpy(), test["vote"]))]


def poll(world: VoterWorld) -> list[Row]:
    data = world.poll(2000)
    truth = world.true_shares()
    return [("Post-stratified biased poll", "worst candidate share error", "raw poll",
             float(np.abs(poststratified_shares(data["poll"], data["voter_file"]) - truth).max()),
             float(np.abs(raw_poll_shares(data["poll"]) - truth).max()))]


def withdrawal(world: VoterWorld) -> list[Row]:
    sample, survey = world.labeled_sample(8000), world.second_choice_survey(1000)
    ours, iia = [], []
    for dropped in ("Birch", "Dogwood"):
        truth = world.true_shares(without=dropped)
        ours.append(np.abs(shares_without(sample, survey, dropped) - truth).max())
        iia.append(np.abs(shares_without_iia(sample, dropped) - truth).max())
    return [("Withdrawal via second choices", "worst candidate share error", "IIA (proportional split)",
             float(np.mean(ours)), float(np.mean(iia)))]


def small_area(world: VoterWorld) -> list[Row]:
    data = world.small_area_poll(3000)
    truth = world.true_precinct_shares()
    est = precinct_shares(data["poll"], data["voter_file"]).reindex(truth.index)
    return [("Small-area MRP (~20 per precinct)", "precinct share RMSE", "raw precinct averages",
             rmse(est, truth), rmse(raw_precinct_shares(data["poll"], truth.index.to_numpy()), truth))]


def misreport(world: VoterWorld) -> list[Row]:
    data = world.self_reported_survey(5000)
    test = world.labeled_sample(10000, part=1)
    feats = test.drop(columns="vote")
    model = fit_with_misreporting(data["survey"], data["voter_file"], data["results"])
    naive = fit_vote_model(data["survey"].rename(columns={"reported_vote": "vote"}))
    return [("Misreport correction", "log loss on true votes", "model of the reports",
             log_loss(model.predict_proba(feats), test["vote"]),
             log_loss(naive.predict_proba(feats), test["vote"]))]


def seats(world: VoterWorld) -> list[Row]:
    race = seat_race(world.seed)
    margin, local_sd, national_sd = race["margin"], race["local_sd"], race["national_sd"]
    rng = np.random.default_rng(0)
    shared = rng.normal(0, national_sd, (200_000, 1))
    wins = np.zeros(len(shared))
    for chunk in np.array_split(np.arange(len(shared)), 50):
        local = rng.normal(0, local_sd, (len(chunk), len(margin)))
        wins[chunk] = (margin + shared[chunk] + local > 0).sum(1) > len(margin) // 2
    mc = wins.mean()
    return [("Seat forecast (DP + shared error)", "abs. error in P(majority) vs 200k Monte Carlo",
             "districts treated as independent",
             abs(prob_majority(margin, local_sd, national_sd) - mc),
             abs(prob_majority_independent(margin, local_sd, national_sd) - mc))]


def uplift(world: VoterWorld) -> list[Row]:
    data = world.canvass_experiment(20000)
    targets, experiment = data["targets"], data["experiment"]
    ids = targets["voter_id"].to_numpy()
    gain = world.canvass_gain(ids)
    best = np.sort(gain)[-2000:].sum()
    picks = choose_targets(experiment, targets, 2000)
    likely = fit_vote_model(experiment).predict_proba(targets)[:, 0]
    return [("Uplift targeting (T-learner)", "share of attainable votes gained (top 2,000)",
             "likeliest Alder voters",
             gain[np.searchsorted(ids, np.sort(picks))].sum() / best,
             gain[np.argsort(-likely)[:2000]].sum() / best)]


def main() -> None:
    worlds = [VoterWorld(seed) for seed in SEEDS]
    benchmarks: list[Callable[[VoterWorld], list[Row]]] = [
        vote_model, ecological, poll, withdrawal, small_area, misreport, seats, uplift]
    print("| Method | Metric | Baseline | Method score | Baseline score |")
    print("|---|---|---|---|---|")
    for bench in benchmarks:
        per_world = [bench(world) for world in worlds]
        for i, (name, metric, baseline, *_) in enumerate(per_world[0]):
            ours = np.mean([rows[i][3] for rows in per_world])
            base = np.mean([rows[i][4] for rows in per_world])
            print(f"| {name} | {metric} | {baseline} | {ours:.3f} | {base:.3f} |", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
