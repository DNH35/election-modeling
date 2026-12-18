# Methods

Each section states the data a method sees, what is hidden, the model or likelihood, and the
failure mode of the obvious alternative. Numbers are means over the simulated worlds with seeds
400, 401 and 402, produced by [`examples/benchmark.py`](../examples/benchmark.py).

## The simulated electorate (`simulator.py`)

Real individual ballots are secret, so methods that claim to recover them cannot be checked on
public data. `VoterWorld(seed)` draws a country with 150 precincts in 6 regions, 400 registered
voters per precinct and four candidates (Alder, Birch, Cedar, Dogwood).

- **Ideology** is a linear function of church attendance, urbanicity, age, education, log income
  and union membership, plus a region lean, a precinct lean and personal noise.
- **Vote choice** is a random-utility model: utility is minus the squared distance between the
  voter's ideology and each candidate's position, plus a candidate valence and Gumbel noise.
  Dogwood gets an extra boost among voters under 30.
- **Turnout** is logistic in age, education and whether the voter voted last time.
- **Past vote** comes from a three-candidate election (Dogwood did not run) after some ideological
  drift.

Precincts differ in composition (urban share, age, education, churchgoing), which is what makes
precinct totals informative about individuals. Every dataset method returns the slice of this
world that a campaign or pollster would observe; ground truth is exposed separately
(`true_shares`, `true_precinct_shares`, `canvass_gain`, and keys prefixed `true_`).

## Individual vote prediction (`vote_model.py`)

**Data:** 8,000 voters with features and their vote. **Use:** ranking individuals *and* summing
expected votes per area.

Both uses require calibrated probabilities, which sets the loss and the metric: log loss. Area
forecasts are sums of probabilities (the expected count, by linearity of expectation). Counting
argmax predictions is badly biased: Dogwood wins 9-27% of the vote in these worlds but is rarely
any voter's single most likely choice, so argmax counts erase it. Class reweighting would "fix" the
argmax counts while breaking the probabilities.

`fit_vote_model` is a multinomial logit on one-hot categoricals and scaled numerics (age and its
square, an under-30 flag, log income, union, church), L2-penalised and fitted with L-BFGS.

| | log loss | worst region share error |
|---|---|---|
| `past_vote` alone | 1.028 | |
| multinomial logit | 0.816 | 0.031 (summed probabilities) |
| | | 0.198 (argmax counts) |

**High-cardinality precinct.** `fit_vote_pipeline` adds the 150-level precinct (about 50 training
voters each) through scikit-learn's `TargetEncoder`. Its `fit_transform` cross-fits, so no row is
encoded using its own label, and it shrinks small groups toward the prior. An in-sample target
encoding leaks each voter's label into their features and overfits. The comparison point is the
precinct's own training shares shrunk toward the overall shares with 20 pseudo-votes (log loss
1.202); the pipeline reaches 0.803.

## Ecological inference from precinct totals (`ecological.py`)

**Data:** every voter's features and precinct, and each precinct's published vote counts.
**Hidden:** every individual vote.

With p_i = softmax(W x_i + b), the expected share in precinct g is the mean of p_i over its voters.
The count vector is a sum of independent categorical draws; with 400 voters per precinct a
multinomial on the mean share approximates its likelihood well:

    loss = - Σ_g Σ_k count_gk · log( mean_{i∈g} p_ik )

The exact per-candidate likelihood is a Poisson-binomial, available as the differentiable
`seats.poisson_binomial_logpmf`.

**Identifiability.** Individual effects are identified only through variation in precinct
composition. A precinct indicator must not enter the model: with one free parameter vector per
precinct the optimiser matches every precinct exactly and learns no individual effects, which is
the baseline "everyone votes like their precinct". **Caveat (ecological fallacy):** precinct-level
lean that correlates with demographics is attributed to the demographics.

| | log loss on held-out individual votes |
|---|---|
| everyone votes like their precinct | 1.173 |
| model fitted to totals only | 0.937 |
| (for reference) model fitted to individual labels | 0.816 |

## Reweighting a biased poll (`poll_weighting.py`)

**Data:** a 2,000-person phone poll and the voter file (features of everyone who voted, no
votes). Response probability rises with age, education and church attendance and falls in urban
areas, so the poll leans toward those voters' candidates.

`poststratified_shares` fits the vote model on the poll and averages its predictions over the
voter file (multilevel regression and post-stratification without the multilevel part). The worst
candidate error falls from 0.073 (raw poll) to 0.013, close to the sampling error of a
2,000-person poll. The assumption is that response is ignorable given the modelled features. If
supporters of a candidate refuse polls *because* of that support, no demographic reweighting
fixes it; `past_vote` helps because it proxies the preference itself.

## Candidate withdrawal (`withdrawal.py`)

**Data:** four-way votes for a sample, and first and second choices from a 1,000-voter survey.

A multinomial logit fitted to first choices implies independence of irrelevant alternatives:
the withdrawn candidate's voters split in proportion to everyone else's shares. Voters actually
move to the most similar candidate (95-99% of Dogwood's surveyed voters name Birch second), and first choices alone
cannot reveal that. `shares_without` moves the withdrawn share according to the empirical
P(second choice | first choice = withdrawn).

| | worst candidate error (mean over Birch and Dogwood withdrawing) |
|---|---|
| IIA proportional split | 0.120 |
| second-choice transfer | 0.010 |

## Small-area estimation (`small_area.py`)

**Data:** a random poll of 3,000 voters (about 20 per precinct) and the voter file. **Goal:**
vote shares for every precinct, including those with no respondents.

A precinct's own 20 answers are unbiased but have a standard error near 11 points; a demographic
model post-stratified over the precinct's voter file is precise but blind to local lean.
`precinct_shares` fits one multinomial logit with individual features plus a per-precinct,
per-candidate offset, both L2-penalised; the offset penalty is a Gaussian random-effect prior and
decides how far 20 answers move a precinct from its demographic prediction. Predictions are then
averaged over each precinct's voter file. Precinct share RMSE: 0.086 for raw precinct averages,
0.037 for the multilevel model. The penalty can be tuned by cross-validation on the poll or by
estimating the between-precinct variance.

## Misreported votes (`misreport.py`)

**Data:** a 5,000-voter survey of self-reported votes, the voter file, and the official precinct
counts. In the simulator 25-45% of Dogwood voters report Birch and 2-6% of all respondents name a
random other candidate; neither rate is given to the method.

The report likelihood is P(report = j | x) = Σ_k P(true = k | x) T[k, j]. The survey alone cannot
distinguish "Dogwood is small and honest" from "Dogwood is larger and many of its voters say
Birch". The precinct counts pin down how many true votes each candidate has, so the joint
objective (survey likelihood through T plus the precinct-count likelihood from the ecological
model) identifies both P(true | x) and T. T is parameterised as a row-softmax initialised near
the identity, so the fit starts from mostly-truthful reporting rather than a relabelled solution.

Log loss on true votes: 0.875 for a model trained directly on the reports, 0.812 with the
correction. Without official counts one would need a validated subsample or an explicit
assumption such as diagonal dominance of T.

## Seat forecasts (`seats.py`)

**Exact seat distribution.** With independent win probabilities p_i the number of seats is a
Poisson-binomial. A DP over districts that tracks P(s seats so far) is exact in O(n²) instead of
enumerating 2^n outcomes: `new[s] = dist[s](1 − p_i) + dist[s − 1] p_i`.

**Correlated errors.** District i is won if `margin_i + national + local_i > 0`, with a national
error shared by all districts. Districts are independent *given* the national error, so
`prob_majority` runs the DP for each value of that error on a 101-point grid over ±6 standard
deviations and integrates. A low-order Gauss-Hermite rule is a poor fit here because P(majority |
national error) is nearly a step function. Treating districts as independent with their marginal
probabilities lets errors cancel that in reality move together:

| | absolute error in P(majority) vs a 200,000-draw Monte Carlo |
|---|---|
| districts independent | 0.302 |
| DP with the shared error integrated out | 0.001 |

**Log space and gradients.** `poisson_binomial_logpmf` runs the same recursion in log space with
`logsigmoid(z)` and `logsigmoid(−z)` (never `log(1 − sigmoid(z))`), so it is stable for any
logit and differentiable by autograd. Its gradient with respect to each logit is
P(item i succeeded | k successes) − p_i, the forward-backward posterior computed by backprop.

**Multi-candidate wins.** `win_probability` computes P(a candidate gets strictly more votes than
every rival) for independent voters with K-way probabilities, by a DP over vote-count vectors
(the last count is implied). Cost grows as n^K, so it suits small electorates; for large ones a
Gaussian approximation to the count vector or simulation is the practical choice.

## Persuasion targeting (`uplift.py`)

**Data:** a randomized experiment in which half of 20,000 voters received a door knock from
Alder's campaign, and 20,000 other voters who could be canvassed. **Goal:** choose 2,000 of them
to maximise the expected Alder votes gained.

The value of a knock is the uplift P(Alder | contacted, x) − P(Alder | not contacted, x).
Contacting the likeliest Alder voters gains almost nothing; they vote Alder anyway. A vote model
cannot estimate uplift; randomization can, because contact is independent of everything else.
`uplift_scores` is a T-learner: separate regularized logistic models in each arm, ranked by the
difference. In the simulator the knock works better on voters under 35 and backfires with weekly
churchgoers, heterogeneity that only the experiment reveals.

| | share of the best attainable gain |
|---|---|
| likeliest Alder voters | 0.068 |
| T-learner uplift | 0.591 |

A model-free check on real data: split the experiment and compare Alder's share between contacted
and uncontacted voters within the top-ranked decile of the held-out half.
