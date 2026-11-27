# Algorithm 1: choosing arms

`GreedyPolicy` (Python) and `greedy_policy()` (R) choose the arm of each round. The policy explores for a short
time, then always shows the arm that its current fit rates highest.

The policy at a glance, as in the paper's figure:

<video class="lrb-video" controls muted playsinline preload="metadata" poster="../../animations/greedy_overview.png">
  <source src="../../animations/greedy_overview.mp4" type="video/mp4">
</video>

## The three steps

1. **Explore.** For the first \(\tau = \lceil c_\tau (d_1 + d_2 + p_0) \log(n d_1 d_2) \rceil\) rounds, show an arm
    drawn uniformly at random.

2. **Fit.** Estimate \(\theta\) by nuclear-norm-penalized maximum likelihood on the \(s\) rounds so far,

    \[
    \hat\theta_s = \arg\min_\theta \; \frac1s \sum_{i \le s} \big\{\psi(\langle z_i, \theta\rangle) - y_i
    \langle z_i, \theta\rangle\big\} + \lambda_s \|\Theta\|_* ,
    \]

    where \(z_i\) and \(y_i\) are the design row and the reward of the arm shown in round \(i\), and the level
    of the penalty is

    \[
    \lambda_s = c\, \hat\sigma \sqrt{\frac{(d_1 + d_2)\log(n d_1 d_2)}{s}} .
    \]

3. **Choose greedily.** Show the arm with the largest fitted predictor \(\langle z_{t,a}, \hat\theta\rangle\),
    observe its reward, refit, and repeat.

The nuclear norm \(\|\Theta\|_*\) is the sum of the singular values of \(\Theta\). Penalizing it pulls the estimate
toward low rank without asking for the rank. The scale \(\hat\sigma\) is computed once from the exploration rounds,
and the constant \(c\) is chosen by cross-validation on the run's own data whenever the sample size doubles.
[Settings](settings.md) gives both rules.

## Why greedy choices control regret

When the fitted rewards are accurate for all candidates, even a mistaken choice has an expected reward close to
the best one. Regret is therefore controlled by the estimation error, round after round, and the question becomes
whether the estimate stays accurate when the policy itself decides which observations it gets.

## Why a short exploration is enough

The second animation follows one simulated run of 3,000 rounds: the exploration, the greedy rounds, and what
keeps the estimate improving.

<video class="lrb-video" controls muted playsinline preload="metadata" poster="../../animations/greedy.png">
  <source src="../../animations/greedy.mp4" type="video/mp4">
</video>

Greedy data can starve the estimate. If an early fit undervalues ads with certain features, the policy rarely
shows them and collects little evidence to correct the error. Many policies guard against this by exploring
throughout the run, and pay for it in regret.

Algorithm 1 explores only at the start, because of one mechanism:

> On rounds where one arm clearly leads the others, an accurate fit selects it whatever the earlier rewards were.
> The policy then collects exactly the observations that an oracle choosing the best arm would collect.

Contexts and candidate sets change from round to round, so these best-arm observations keep covering every
direction of the parameter, and the estimate keeps improving at the rate of low-rank regression. The more accurate
estimate in turn agrees with the best arm on more rounds. The exploration only has to make the first fit accurate
enough to start this loop, and for a rank-\(r_0\) interaction that takes a number of rounds of the order of
\(r_0(d_1 + d_2)\), up to logarithms, not \(d_1 d_2\).

## In practice

- **The horizon is an input.** The exploration length and the penalty level use the number of rounds \(n\), so the
  policy is created with `horizon=n`.
- **One refit per round.** Each refit starts from the previous estimate, which keeps the refits fast.
- **The estimate.** `estimate()` returns the current \(\hat\theta\), main effects first, then
  \(\operatorname{vec}\hat\Theta\).
- **Intervals.** When confidence intervals are wanted afterward, collect the data with the two-track policy of
  [Algorithm 2](inference.md), which `two_track_inference` requires.

## What is guaranteed

The paper proves the following, under conditions on the features and the rewards and up to logarithmic factors.

- **Exploration.** A number of exploration rounds of the order of \(r_0(d_1 + d_2)\) is enough for the greedy
  choices to agree with the best arm on every round with a clear lead, with high probability, for the whole run.
- **Estimation.** After \(s\) rounds, the squared error of the estimate is of the order of
  \(r_0(d_1 + d_2)/s\), the rate of low-rank regression with independent observations.
- **Regret.** The cumulative regret grows like \(\sqrt{n}\) at most, and like a power of \(\log n\) when near
  ties between the two best arms are rare.

The main condition is that the rounds on which one arm clearly leads identify every direction of the parameter.
The precise statements are in the paper.

## References

- Xu, K., Han, Y. and Zhao, Z. (2026). Regret minimization and statistical inference for low-rank contextual
  generalized linear bandits, with applications to advertising and product design. Manuscript.
- Negahban, S. and Wainwright, M. J. (2011). Estimation of (near) low-rank matrices with noise and
  high-dimensional scaling. *The Annals of Statistics*, 39(2), 1069-1097.
- Bastani, H., Bayati, M. and Khosravi, K. (2021). Mostly exploration-free algorithms for contextual bandits.
  *Management Science*, 67(3), 1329-1349.
