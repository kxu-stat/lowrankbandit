# Practical guidance

The defaults are meant to work without tuning. This page shows what each setting does on a simulated example, says
when to change it, and lists what to check when a run does not behave as expected.

## Before the run

- **Put the features on comparable scales.** Center and scale the arm features and the context so that their
  entries are of order one. One penalty level then suits every direction of the interaction.
- **Give the number of rounds you plan to run.** The exploration length and the penalty level depend on it through
  `horizon`.
- **Give strong known predictors their own coefficients.** Main effects and further covariates are fitted without
  a penalty (`main_effects`, `n_covariates`), and the low-rank interaction is left to capture what is specific to
  the pair of arm and context.
- **For intervals, decide before the first round.** Collect with the two-track policy from the start, and fix the
  targets in advance.

## What the settings do

The example is the simulated ad platform of the [home page](../index.md#see-it-run): 8 ad features, 8 user
features, an interaction of rank 2, 8 candidate ads per round, and Gaussian rewards with noise standard deviation
0.5. One setting is changed at a time. The filled point is the base case: the package's default where the setting
has one, and the value of the example otherwise. Choose a setting to see its effect.

<div id="lrb-settings" data-src="../../assets/settings_data.json">The explorer needs JavaScript.</div>

For the settings of the arm choices, each point is an average over 50 streams of 3,000 rounds, with a bar of two
standard errors. For the settings of the inference, the charts summarize the 95% intervals of one target over 500
streams, at 4,000 rounds unless the number of rounds is the setting.

<div class="lrb-notes" markdown>

<div data-for="exploration" markdown>
**Exploration length** (`c_tau`, or `tau` for a number of rounds). The constants from 1/80 to 2/5 give 3, 5, 10,
20, 39 and 78 exploration rounds here. The regret is flat around the default and rises when the exploration is
long, because every exploration round shows a random ad: 128 with 78 rounds, against 70 with the default 10. A
very short exploration costs little on average, but the runs differ more from one another. The accuracy of the
final estimate does not depend on the exploration length.

*Keep the default. Double it (`c_tau=1/10`) when the candidates of a round are often nearly tied.*
</div>

<div data-for="penalty" markdown>
**Penalty constant** (`c_lam`). By default it is chosen by cross-validation inside the run (CV in the chart). A
fixed constant that is too large is the one setting that ruins a run. With `c_lam=1` half of the interaction is
shrunk away and the regret is 1,831. With 8 the estimate is zero, the ads are in effect chosen at random, and the
regret is 3,855. A constant near zero gives up the benefit of low rank: 112, against 70 with cross-validation.
Constants between 1/64 and 1/8 are close to cross-validation, whose grid runs from 1/64 to 1.

*Keep cross-validation. If you fix the constant to save time, stay at 1/8 or below, and check that the estimate is
not zero.*
</div>

<div data-for="noise" markdown>
**Noise level.** This is a feature of the data, not a setting, and it tells what to expect. The relative error of
the estimate is proportional to the noise standard deviation: 2.6%, 5.2%, 10.1% and 20.6% at 0.25, 0.5, 1 and 2.
The regret grows with it: 51, 70, 138 and 346.

*Nothing to tune: the penalty level scales with the noise level estimated from the exploration.*
</div>

<div data-for="candidates" markdown>
**Candidates per round** (\(K\)). The regret grows slowly with the number of candidates, by about 20 for each
doubling here, because more candidates bring more near ties. The estimate is slightly more accurate with more
candidates.

*Nothing to tune.*
</div>

<div data-for="rounds" markdown>
**Number of rounds.** The intervals cover the truth in 95.2%, 94.8%, 95.4% and 95.0% of the streams at 1,000,
2,000, 4,000 and 8,000 rounds. Their half-width is 0.40, 0.32, 0.24 and 0.18: each doubling of the rounds
multiplies it by about 0.77.

*To plan a study, simulate rounds that resemble yours and read the half-width off the simulation, as in the last
step of the [Workflow](../workflow.md). The half-width also depends on the target
([Targets and loadings](targets.md#what-sets-the-length-of-an-interval)).*
</div>

<div data-for="rank" markdown>
**Rank** (`rank`). This is the setting that the intervals depend on. A rank that is too small makes them invalid:
with rank 1 instead of 2, the coverage falls to 45%, and the standardized error has a standard deviation of 5.2
instead of 1. A rank that is too large keeps the coverage and widens the intervals: by 17% with rank 3, by 29%
with rank 4, and by 47% with rank 8, which assumes nothing about the rank. The option `rank="gic"` gives the
same intervals as the true rank here.

*If the rank is not known, use `rank="gic"`, or prefer a rank that is too large to one that is too small.*
</div>

<div data-for="split" markdown>
**Split** (`n0`). The five choices give the same coverage, between 95% and 96%, and the same half-width, 0.245 to
within 0.001.

*Keep the default.*
</div>

</div>

## Run time

Both algorithms refit the model after every round, so the time of a round grows with the size \(d_1 d_2\) of the
interaction. Indicative times of the Python package on one core:

| \(d_1 = d_2\) | Algorithm 1, per round | 3,000 rounds |
|---|---|---|
| 8 | 0.6 ms | 2 s |
| 16 | 1.5 ms | 5 s |
| 32 | 30 ms | 90 s |

The two-track policy takes slightly longer, and `two_track_inference` less than a second.

## If a run does not behave as expected

- **The regret grows at a constant rate.** Look at the estimate (`policy.estimate()`). If it is zero or nearly so,
  the penalty is too large: use cross-validation instead of a fixed `c_lam`, and check that the features are
  centered and of order one.
- **The first rounds cost more than the later ones.** These are the exploration rounds, in which the arm is drawn
  at random. Their number is `policy.tau`.
- **The intervals are wide.** Their length is set by the noise, the number of rounds and the tangent component of
  the target ([Targets and loadings](targets.md#what-sets-the-length-of-an-interval)). More rounds help at the
  rate shown above.
- **A simulation check gives a coverage below the stated level.** The usual causes are a rank that is too small,
  and too few rounds for the size of the problem: each track should have many more rounds than
  \(r_0^2(d_1 + d_2)^2\). Binary rewards carry less information per round and need more rounds than Gaussian ones.
- **The rank is unknown.** Use `rank="gic"`, or look at the singular values of the interaction in the pilot
  estimate (`data["pilot"]`).
- **The error `the horizon has been reached`.** The two-track policy gives both tracks the same number of rounds,
  so it can use one round fewer than the `horizon` it was created with. Loop over `policy.horizon`.
