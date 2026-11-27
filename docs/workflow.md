# Workflow

The steps of an analysis with `lowrankbandit`, in the order in which they are taken. Each step names the function
or the argument that carries it out.

## 0. Problem formulation

Two questions define the analysis.

- **During the run:** which of the \(K\) candidate arms to show in each round, so that little reward is lost.
- **After the run:** what the collected data say about a quantity fixed in advance, such as the effect of an ad
  on a kind of user, with a confidence interval.

If only the first question matters, use Algorithm 1 (`GreedyPolicy`). If the second matters too, collect the data
with the two-track policy of Algorithm 2 (`TwoTrackPolicy`) from the first round on. The choice cannot be made
afterward, because the intervals rely on how the data were collected.

The method fits a problem with these features.

- **Arms with features and one shared parameter.** The reward of every arm depends on its features through the
  same coefficients. Problems with a separate coefficient vector per arm are a different model.
- **Candidates and contexts that change.** Each round brings a new context and \(K\) candidates with their own
  features. With more arm features than candidates, only changing candidates can inform every direction.
- **Continuous or binary rewards.** Also counts of successes out of a fixed number of trials.
- **Rounds with a clear best candidate.** The greedy choices are informative on the rounds where one candidate
  leads the others clearly. If the candidates are nearly tied in most rounds, explore longer (`c_tau`).
- **For intervals: targets fixed in advance and enough rounds.** Each track should have many more rounds than
  \(r_0^2 (d_1 + d_2)^2\), with \(r_0\) the rank of the interaction.

## 1. Rounds

Describe each round by arrays.

| Quantity | Shape | |
|---|---|---|
| arm features \(m_{t,a}\) | \(K \times d_1\) | one row per candidate |
| context \(x_t\) | \(d_2\) | the user, the page, the time |
| further covariates \(c_{t,a}\) | \(K \times q\) | optional |
| reward \(y_t\) | a number | of the arm shown only |

The nuclear-norm penalty treats all directions of the features alike, so put the features on comparable scales,
for example by standardizing them. The number of candidates \(K\) is the same in every round.

## 2. Reward model

Choose the family and the terms of the linear predictor (see [The model](guide/model.md)).

=== "Python"

    ```python
    import lowrankbandit as lrb

    policy = lrb.TwoTrackPolicy(d1, d2, horizon=n,
                                family="binomial",      # clicks; "gaussian" for continuous rewards
                                main_effects=True,      # m' theta_m + x' theta_x
                                n_covariates=q)         # c' gamma
    ```

=== "R"

    ```r
    library(lowrankbandit)

    policy <- two_track_policy(d1, d2, horizon = n,
                               family = "binomial",     # clicks; "gaussian" for continuous rewards
                               main_effects = TRUE,     # m' theta_m + x' theta_x
                               n_covariates = q)        # c' gamma
    ```

The horizon \(n\), the number of rounds, is needed at the start: the exploration length and the penalty level
depend on it.

## 3. Settings

The defaults need no tuning: the exploration length and the penalty level have the forms given by the theory, and
the constant of the penalty is chosen by cross-validation inside the run. [Settings](guide/settings.md) lists every
default and the argument that changes it.

## 4. Collection

In every round, pass the candidates and the context to `choose`, show the arm it returns, and pass the reward to
`observe`.

=== "Python"

    ```python
    for t in range(policy.horizon):
        a = policy.choose(arms[t], contexts[t])     # the index of the arm to show, from 0
        y = show(a)                                  # your system returns the reward
        policy.observe(y)
    ```

=== "R"

    ```r
    for (t in 1:policy$horizon) {
      a <- policy$choose(arms[t, , ], contexts[t, ])  # the index of the arm to show, from 1
      y <- show(a)                                    # your system returns the reward
      policy$observe(y)
    }
    ```

The loop runs over `policy.horizon`, the number of rounds that the policy uses. The two-track policy gives both
tracks the same number of rounds, so this can be one less than the `horizon` it was created with.

With `GreedyPolicy`, `estimate()` returns the current estimate at any time after the exploration.

## 5. Targets

Write each quantity of interest as a loading \(A\), so that the target is \(\langle A, \theta^* \rangle\). Fix the
targets before looking at the rewards. [Targets and loadings](guide/targets.md) gives the common cases.

=== "Python"

    ```python
    import numpy as np

    data = policy.data()                                          # the records of the two tracks
    A = lrb.interaction_loading(np.outer(m1 - m2, x), data["p0"])  # ads m1 and m2 compared for user x
    ```

=== "R"

    ```r
    data <- policy$data()                                         # the records of the two tracks
    A <- interaction_loading((m1 - m2) %o% x, data$p0)            # ads m1 and m2 compared for user x
    ```

## 6. Inference

Call `two_track_inference` with the data, the loadings and the rank of the interaction.

=== "Python"

    ```python
    res = lrb.two_track_inference(data, A, rank=2)        # rank="gic" chooses the rank from the data
    ```

=== "R"

    ```r
    res <- two_track_inference(data, A, rank = 2)         # rank = "gic" chooses the rank from the data
    ```

Two further arguments have defaults that rarely need changing: `n0`, the split of each track between the
preliminary fit and the refit, and `level`, the confidence level, 0.95 by default.

## 7. Results

For each target, the result holds the estimate, its standard error and the ends of the interval.

=== "Python"

    ```python
    res["estimate"], res["se"], res["lower"], res["upper"]
    ```

=== "R"

    ```r
    c(res$estimate, res$se, res$lower, res$upper)
    ```

Under the binomial family the target is on the log-odds scale. The result also holds each fold's estimate and
standard error, and the split that was used.

## 8. A check on simulated data

Before a live run, it is worth running the same analysis on simulated rounds with your dimensions, number of
candidates and horizon, where the truth is known: `simulate_stream` draws the rounds, and repeating the run on
several streams shows how often the intervals cover. The [ad platform example](examples/ad_platform.ipynb) does
this.
