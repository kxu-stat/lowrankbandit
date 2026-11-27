# For statisticians

The other pages show how to use the package. This page is for readers who want to know why Algorithm 2 is built the
way it is. If you know the one-step, or debiased, estimator of a target in a regression with many coefficients,
your first question is probably why it is not used here. The page answers in three steps: what that estimator
needs, where greedy data collection breaks it, and what each part of Algorithm 2 repairs. One small experiment,
which you can run, carries the argument. The proofs are in the paper.

!!! note "In short"
    The usual correction needs a fit that is independent of the residuals correcting it, and weights that are
    independent of the errors they multiply. Greedy collection breaks both. Algorithm 2 restores the first with two
    tracks and the second with weights formed round by round, and it uses the low rank to shorten the interval.

## The usual correction and what it needs

Take a linear model, \(y_t = \langle z_t, \theta^* \rangle + \varepsilon_t\), and a target
\(\mu^* = \langle A, \theta^* \rangle\). A generalized linear model adds a curvature weight to every round and
changes nothing in what follows.

Let \(\hat\theta\) be a penalized estimate. Its fitted value \(\langle A, \hat\theta \rangle\) is shrunk by the
penalty, and its bias is in general of the order of the estimation error, which is larger than a standard error.
The usual remedy adds a weighted sum of residuals:

\[
\hat\mu = \langle A, \hat\theta \rangle + \sum_t \omega_t \{ y_t - \langle z_t, \hat\theta \rangle \} .
\]

Subtracting the truth gives the identity on which everything below rests:

\[
\hat\mu - \mu^* = \sum_t \omega_t \varepsilon_t
+ \Big\langle A - \sum_t \omega_t z_t ,\ \hat\theta - \theta^* \Big\rangle .
\]

The first term is noise. The second is what remains of the error of \(\hat\theta\). A confidence interval follows
when the weights meet two requirements.

1. **Matching.** The sum \(\sum_t \omega_t z_t\) reproduces \(A\) in the directions in which \(\hat\theta\) can be
   wrong, so that the second term is negligible.
2. **A central limit theorem for the noise.** The weights do not depend on the errors they multiply, and the total
   variance \(\sigma^2 \sum_t \omega_t^2\) settles to a value that can be estimated.

With independent rounds and \(\hat\theta\) fitted on separate data, the batch weights

\[
\omega_t = z_t^\top \Big( \sum_s z_s z_s^\top \Big)^{-1} A
\]

meet both. The matching is exact, and given the designs the noise is a sum of independent centered terms. This is
the one-step estimator. With more rounds than coefficients it is the least-squares estimate, and with fewer an
approximate inverse takes the place of the inverse (Zhang and Zhang, 2014; van de Geer et al., 2014; Javanmard and
Montanari, 2014).

## An experiment: batch weights on greedy data

Greedy collection touches the second requirement. The design of a round is chosen with the estimate of that
moment, which contains the earlier errors. The batch weight of an early round involves every design, including
those chosen after its error was observed.

A design from the paper makes the consequence visible. There is one arm feature \(m\), one context \(x\), two
candidates per round, and the reward is

\[
y = \theta_m m + \theta_x x + \Theta\, m x + \varepsilon ,
\]

with \((\theta_m, \theta_x, \Theta) = (0, 0, 1/2)\) and standard normal \(\varepsilon\).

| Share of rounds | \(x\) | \(m\) of candidate 1 | \(m\) of candidate 2 | Better candidate |
|---|---|---|---|---|
| 3/4 | \(0\) | \(2\) | \(0\) | neither: a tie |
| 1/8 | \(1\) | \(C\) | \(C - 1\) | candidate 1, by 1/2 |
| 1/8 | \(-1\) | \(C + 1\) | \(C\) | candidate 2, by 1/2 |

Here \(C\) is \(-1\) or \(1\) with equal probability. The target is the main effect \(\theta_m\), whose true value
is zero. The rounds are collected by the two-track policy after 20 exploration rounds, and two estimates are
computed from the same records: the batch one-step correction and Algorithm 2. With three coefficients and a
linear model, the batch correction is the least-squares estimate from the exploration and one track, whatever
the initial estimate, and the two tracks are averaged.

<div id="lrb-ties" data-src="../../assets/ties_data.json">The experiment needs JavaScript.</div>

Each histogram shows the errors of 1,000 streams divided by their standard deviation, with the standard normal
density as the dashed curve.

- The errors of the batch correction are centered about 0.8 standard deviations below zero and skewed to the
  left. More rounds do not help: the mean is −0.73, −0.79, −0.77 and −0.81 at 1,000, 2,000, 4,000 and 8,000
  rounds. About four of five estimates fall below the truth.
- The errors of Algorithm 2 are centered, with means 0.00, 0.08, 0.03 and 0.01, and close to normal. Its 95%
  intervals miss the truth about equally often on the two sides.

For the batch correction, a 95% interval built with the actual standard deviation of the estimate would cover the
truth in 87% of the streams. The interval of least squares covers more often, because its standard error
overstates that standard deviation, but it lies below the truth two to seven times as often as above it.

### What goes wrong

On a tie round, candidate 2 has \(m = 0\) and \(x = 0\). Its reward is pure noise and carries no information
about any coefficient. Candidate 1 has \(m = 2\), and its reward measures \(\theta_m\) directly. The greedy policy
shows candidate 1 exactly when its current estimate of \(\theta_m\) is positive.

Information about \(\theta_m\) therefore arrives while the estimate is too high, and stops while it is too low. An
estimate that is too high is corrected quickly, because every tie round then measures \(\theta_m\). An estimate
that is too low is corrected only by the rounds without a tie, one in four. In the experiment the policy shows
the uninformative candidate on about three tie rounds in four. This is the negative bias of adaptively collected
data (Nie et al., 2018; Shin et al., 2021).

In terms of the two requirements, a run of negative errors is followed by few informative rounds, the matrix
\(\sum_s z_s z_s^\top\) stays small, and the batch weights of those errors are large. After a run of positive
errors it is the opposite. The weights are thus correlated with the errors they multiply. Moreover, the
information collected by the end, which sets the variance of least squares, is itself random: it depends on how
long the estimate stayed on each side of zero. The classical theory of least squares with adaptive designs
requires this information to settle to a nonrandom limit (Lai and Wei, 1982).

The size of the effect depends on how often a round has no clear lead. This design makes such rounds frequent, so
that the effect can be seen. When they are rare, the batch correction can be close to normal, but a guarantee
cannot rest on that.

### Three remedies that do not apply

- **Sample splitting.** Fitting on one part of the data and computing the batch weights on another makes the fit
  independent of the residuals. It does not make the weights independent of the errors they multiply, because the
  rounds of the second part were chosen greedily too. In the experiment, taking the weights from the other track
  gives the same estimate.
- **Inverse-propensity weights.** They need every candidate to have a known, positive probability of being shown
  (Hadad et al., 2021). Under a greedy choice the probabilities are zero and one. Inference by reweighting
  therefore requires a policy that keeps choosing at random, and pays for it in regret.
- **More rounds.** The shift is a constant fraction of the standard deviation, as the experiment shows.

## Predictable weights

The requirement that failed is the second one, so Algorithm 2 changes how the weights are formed. Let
\(\rho_{t-1}\) be the part of the loading that the first \(t - 1\) rounds have left unmatched, starting from
\(\rho_0 = A\). The weight of round \(t\) is a ridge regression of this remainder on the design of the round:

\[
\omega_t = \frac{\langle z_t, \rho_{t-1} \rangle}{\lambda + \| z_t \|^2} , \qquad
\rho_t = \rho_{t-1} - \omega_t z_t .
\]

Two properties take the place of the two that the batch weights lost.

**The weights do not look ahead.** The weight \(\omega_t\) depends on the designs up to round \(t\) and on nothing
after it: it is predictable, in the language of martingales. Given the past and the design of the round,
\(\varepsilon_t\) still has mean zero. The products \(\omega_t \varepsilon_t\) are therefore martingale differences,
whatever rule chose the designs.

**The total variance does not depend on the designs.** Expanding \(\| \rho_t \|^2\) at every step and summing gives

\[
\sum_t \omega_t^2 \, \big( 2\lambda + \| z_t \|^2 \big) = \| A \|^2 - \| \rho_n \|^2 .
\]

When \(\lambda\) is large relative to \(\| z_t \|^2\) and the loading is matched by the end, \(\sum_t \omega_t^2\)
is close to \(\| A \|^2 / (2\lambda)\), whatever designs the policy selects. The designs decide when the loading
is matched. They do not decide how much variance the matching adds. A martingale central limit theorem then
applies, and it needs no limit for the design.

In the experiment, a tie round on which candidate 2 is shown gets weight zero. A stretch of such rounds delays the
matching and inflates no other weight.

These weights extend the sequential weights proposed for adaptive linear regression (Deshpande et al., 2018;
Khamaru et al., 2025) to generalized linear models and to the tangent space described below.

**What it costs.** Every round removes a small fraction, of order \(1/\lambda\), of what is left to match. For
the unmatched part to be negligible after \(n\) rounds, \(\lambda\) can be at most of order \(n / \log n\), which
is the choice of Algorithm 2. The variance is then of order \(\log n / n\) instead of \(1/n\). In the experiment,
the standard deviation of the batch estimate is about 40% of that of Algorithm 2. The lower bound of the paper
shows that an interval that is valid over the whole class of models cannot be shorter than that of Algorithm 2 by
more than a factor of order \(\sqrt{\log n}\).

## Two tracks

Both requirements were met for a fit \(\hat\theta\) from separate data. What the argument needs is a fit that is
fixed for the residuals that correct it. With independent rounds any split of the data provides this, and cross-fitting
uses both parts in both roles (Chernozhukov et al., 2018). Under greedy collection a split made afterwards
provides nothing: every round was chosen with all the rewards before it, on both sides of the split. Only the
order of time is left. The later rounds of a run can correct a fit from its earlier rounds, never the reverse,
and the earlier rounds would then enter no correction.

Algorithm 2 therefore builds the split into the collection. After a shared exploration, two tracks take the
rounds in turn, and each track chooses with the exploration and its own rounds only. Given the exploration, the
two records are independent. The fit of one track is a fixed quantity for the other, each track corrects the fit
of the other, and every round is used once for fitting and once for correcting.

This is why intervals have to be planned before the first round. It also has a cost in regret, because each track
learns from half of the rounds. The [first example](../examples/ad_platform.ipynb) compares the two policies.

## The tangent space

Nothing so far has used the low rank. It enters through the first requirement. Matching \(A\) in every coordinate
of a \(d_1 \times d_2\) interaction means matching in \(d_1 d_2\) directions, and every matched direction adds
noise. But \(\hat\theta\) does not have to be corrected in all of them. An estimate of rank \(r_0\) differs from
a truth of rank \(r_0\), to first order, only along the tangent space of the matrices of rank \(r_0\), which has
\(r_0 (d_1 + d_2 - r_0)\) dimensions. With \(\hat P\) the projection on the tangent space of the estimate, the
recursion above is run with \(\hat P A\) in place of \(A\) and \(\hat P z_t\) in place of \(z_t\).

Two things follow. The standard error is proportional to \(\| \hat P A \|\), the part of the loading inside the
tangent space, instead of \(\| A \|\)
([Targets and loadings](targets.md#what-sets-the-length-of-an-interval)). And the number of rounds that the
procedure needs is governed by the dimension of the tangent space, not by the number of coefficients.

In the example of the [settings explorer](practice.md#what-the-settings-do), where \(d_1 = d_2 = 8\) and the rank
is 2, the tangent space has 28 of the 64 dimensions. Asked to match all 64 (`rank=8`), Algorithm 2 gives intervals
that are 47% longer.

## The refit

Matching inside the tangent space leaves the part of \(\hat\theta - \theta^*\) outside it uncorrected. For two
matrices of rank \(r_0\), this part is of second order: its size is that of the squared estimation error. This is
small, but it has to be small relative to the standard error, which is proportional to \(\| \hat P A \|\) and can
be much smaller than \(\| A \|\) when most of the loading lies outside the tangent space. A bound on the size of
the error is then not enough. The error has to be small in the direction of the loading.

Step 2 of Algorithm 2 provides this. It refits the penalized estimate inside its tangent space, without a
penalty, on rounds that the penalized fit did not use, with predictable weights of the same kind, and then
truncates the result to rank \(r_0\) again. The correction of Step 3 starts from this refitted estimate.

## Summary

| The classical argument needs | Under greedy collection and low rank | Algorithm 2 |
|---|---|---|
| a fit that is fixed for the residuals that correct it | a split made afterwards does not separate the rounds | two tracks, independent given the exploration, each correcting the other |
| weights that do not depend on the errors they multiply | batch weights involve designs chosen after the errors | weights formed before the reward of the round is used |
| a total variance that settles | the information collected is random | a ridge recursion whose total variance does not depend on the designs selected |
| matching in every coordinate | \(d_1 d_2\) coordinates, each adding noise | matching inside the tangent space |
| a negligible uncorrected error | it must be small relative to a standard error proportional to \(\| \hat P A \|\) | a refit inside the tangent space, then truncation |
| selection probabilities, for reweighting | zero or one | none are used |

With independent observations and a fit from separate data, the tangent space and the refit would suffice. The
two tracks and the predictable weights are what greedy collection adds.

## Run the experiment

The code below runs the experiment on 200 streams of 2,000 rounds, in one to two minutes. It prints the mean of
the errors divided by their standard deviation: about −0.8 for the batch correction, give or take 0.1 with 200
streams, and about zero for Algorithm 2.

=== "Python"

    ```python
    import numpy as np
    import lowrankbandit as lrb

    theta = np.array([0.0, 0.0, 0.5])        # (theta_m, theta_x, Theta)
    A = np.array([1.0, 0.0, 0.0])            # the target is theta_m, which is zero
    n, streams = 2000, 200


    def tie_stream(n, rng):
        state = rng.choice(3, size=n, p=[3 / 4, 1 / 8, 1 / 8])
        C = rng.choice([-1.0, 1.0], size=n)
        x = np.array([0.0, 1.0, -1.0])[state]
        m1 = np.where(state == 0, 2.0, np.where(state == 1, C, C + 1))
        m2 = np.where(state == 0, 0.0, np.where(state == 1, C - 1, C))
        arms = np.stack([m1, m2], axis=1)[:, :, None]
        return lrb.Stream(arms, x[:, None], theta, noise=rng.standard_normal(n),
                          main_effects=True)


    def least_squares(Z, y):
        return A @ np.linalg.solve(Z.T @ Z, Z.T @ y)


    batch, ours = np.zeros(streams), np.zeros(streams)
    for b in range(streams):
        stream = tie_stream(n, np.random.default_rng(b))
        policy = lrb.TwoTrackPolicy(1, 1, horizon=n, main_effects=True, tau=20,
                                    c_lam=1 / 16, seed=b)
        lrb.run(policy, stream)
        data = policy.data()
        tracks = [least_squares(np.vstack([data["Z_ex"], data["Z"][j]]),
                                np.concatenate([data["y_ex"], data["y"][j]]))
                  for j in range(2)]
        batch[b] = np.mean(tracks)
        ours[b] = lrb.two_track_inference(data, A, rank=1)["estimate"]

    for name, error in [("batch correction", batch), ("Algorithm 2", ours)]:
        print(f"{name:17s} mean / sd of the error: {error.mean() / error.std():+.2f}")
    ```

=== "R"

    ```r
    library(lowrankbandit)

    theta <- c(0, 0, 0.5)                    # (theta_m, theta_x, Theta)
    A <- c(1, 0, 0)                          # the target is theta_m, which is zero
    n <- 2000; streams <- 200

    tie_stream <- function(n) {
      state <- sample(3, n, replace = TRUE, prob = c(3 / 4, 1 / 8, 1 / 8))
      C <- sample(c(-1, 1), n, replace = TRUE)
      x <- c(0, 1, -1)[state]
      m1 <- ifelse(state == 1, 2, ifelse(state == 2, C, C + 1))
      m2 <- ifelse(state == 1, 0, ifelse(state == 2, C - 1, C))
      stream(array(c(m1, m2), c(n, 2, 1)), matrix(x), theta, noise = rnorm(n),
             main_effects = TRUE)
    }
    least_squares <- function(Z, y) sum(A * solve(crossprod(Z), crossprod(Z, y)))

    set.seed(1)
    batch <- ours <- numeric(streams)
    for (b in 1:streams) {
      policy <- two_track_policy(1, 1, horizon = n, main_effects = TRUE, tau = 20,
                                 c_lam = 1 / 16)
      run(policy, tie_stream(n))
      data <- policy$data()
      tracks <- sapply(1:2, function(j)
        least_squares(rbind(data$Z_ex, data$Z[[j]]), c(data$y_ex, data$y[[j]])))
      batch[b] <- mean(tracks)
      ours[b] <- two_track_inference(data, A, rank = 1)$estimate
    }

    ratio <- function(error) mean(error) / sd(error)
    cat(sprintf("batch correction  mean / sd of the error: %+.2f\n", ratio(batch)))
    cat(sprintf("Algorithm 2       mean / sd of the error: %+.2f\n", ratio(ours)))
    ```

## References

- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. and Robins, J. (2018).
  Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1),
  C1-C68.
- Deshpande, Y., Mackey, L., Syrgkanis, V. and Taddy, M. (2018). Accurate inference for adaptive linear models.
  *International Conference on Machine Learning*, 1194-1203.
- Hadad, V., Hirshberg, D. A., Zhan, R., Wager, S. and Athey, S. (2021). Confidence intervals for policy
  evaluation in adaptive experiments. *Proceedings of the National Academy of Sciences*, 118(15), e2014602118.
- Javanmard, A. and Montanari, A. (2014). Confidence intervals and hypothesis testing for high-dimensional
  regression. *Journal of Machine Learning Research*, 15(82), 2869-2909.
- Khamaru, K., Deshpande, Y., Lattimore, T., Mackey, L. and Wainwright, M. J. (2025). Near-optimal inference in
  adaptive linear regression. *The Annals of Statistics*, 53(6), 2329-2355.
- Lai, T. L. and Wei, C. Z. (1982). Least squares estimates in stochastic regression models with applications to
  identification and control of dynamic systems. *The Annals of Statistics*, 10(1), 154-166.
- Nie, X., Tian, X., Taylor, J. and Zou, J. (2018). Why adaptively collected data have negative bias and how to
  correct for it. *International Conference on Artificial Intelligence and Statistics*, 1261-1269.
- Shin, J., Ramdas, A. and Rinaldo, A. (2021). On the bias, risk, and consistency of sample means in multi-armed
  bandits. *SIAM Journal on Mathematics of Data Science*, 3(4), 1278-1300.
- van de Geer, S., Bühlmann, P., Ritov, Y. and Dezeure, R. (2014). On asymptotically optimal confidence regions
  and tests for high-dimensional models. *The Annals of Statistics*, 42(3), 1166-1202.
- Xu, K., Han, Y. and Zhao, Z. (2026). Regret minimization and statistical inference for low-rank contextual
  generalized linear bandits, with applications to advertising and product design. Manuscript.
- Zhang, C.-H. and Zhang, S. S. (2014). Confidence intervals for low dimensional parameters in high dimensional
  linear models. *Journal of the Royal Statistical Society: Series B*, 76(1), 217-242.
