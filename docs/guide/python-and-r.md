# Python and R

The two packages implement the same computations. Every function has the same name in both languages, in the
naming style of each, with the same arguments and defaults.

| Python | R | |
|---|---|---|
| `GreedyPolicy` | `greedy_policy()` | Algorithm 1 |
| `TwoTrackPolicy` | `two_track_policy()` | the data collection of Algorithm 2 |
| `two_track_inference` | `two_track_inference()` | estimates, standard errors and intervals |
| `interaction_loading`, `vec` | `interaction_loading()`, `vec()` | loadings of targets |
| `fit_nuclear` | `fit_nuclear()` | the penalized estimator on given rows |
| `simulate_stream`, `Stream`, `run`, `low_rank_truth` | `simulate_stream()`, `stream()`, `run()`, `low_rank_truth()` | simulated rounds |

A policy is an object with the methods `choose`, `observe` and `estimate` or `data`: `policy.choose(...)` in
Python, `policy$choose(...)` in R.

## Same numbers

The two packages have the same defaults and, given the same rounds and the same exploration arms, return the same
numbers. The tests check this on six shared cases (Gaussian and binomial rewards, with and without main effects,
square and rectangular \(\Theta\), fixed and cross-validated penalty), comparing the arms chosen in every round, the
cross-validation choices, the estimates and the standard errors.

Two differences in use:

- Arms are numbered from 0 in Python and from 1 in R.
- Random numbers. In Python, the policies and `simulate_stream` take a `seed` and `low_rank_truth` an `rng`, each
  feeding its own NumPy generator. In R these functions draw from R's generator, which `set.seed` fixes (the
  policies' `seed` argument calls `set.seed`). The same seed therefore gives different streams and exploration arms
  in the two languages; pass the same stream and `explore_arms` to compare them.
