# Release notes

## 0.1.0

First release, in Python and R.

- `GreedyPolicy` / `greedy_policy()`: Algorithm 1, a short uniform exploration followed by greedy choices from a
  nuclear-norm-penalized GLM estimate.
- `TwoTrackPolicy` / `two_track_policy()` and `two_track_inference`: Algorithm 2, two-track data collection and
  confidence intervals for linear functionals of the parameter.
- Gaussian and binomial rewards, optional main effects and further covariates.
- The two languages share their defaults and, on the same rounds, return the same numbers.
