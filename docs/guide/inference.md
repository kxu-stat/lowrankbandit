# Algorithm 2: inference

`TwoTrackPolicy` collects the data and `two_track_inference` turns them into estimates, standard errors and
confidence intervals for linear functionals \(\mu^* = \langle A, \theta^* \rangle\) of the true parameter, such as
the effect of one ad on one user. [Targets and loadings](targets.md) shows how to write \(A\).

The procedure at a glance, as in the paper's figure:

<video class="lrb-video" controls muted playsinline preload="metadata" poster="../../animations/two_track_overview.png">
  <source src="../../animations/two_track_overview.mp4" type="video/mp4">
</video>

## Why the fitted value is not enough

Evaluating the target at the penalized estimate, \(\langle A, \hat\theta \rangle\), is natural but gives no valid
interval, for two reasons.

- **The penalty biases the estimate.** With many coefficients, this bias can be large relative to the standard
  error of the target. The usual remedy adds a correction: a weighted sum of the residuals, with weights that undo
  the bias in the direction of \(A\).
- **The data were collected greedily.** A surprisingly high or low reward changes later choices, so the designs
  of later rounds depend on earlier errors. Weights computed from all designs at once then depend on the errors
  they multiply, and the corrections built for independent observations lose their justification. In a design of
  the paper where the arms tie on most rounds, such a correction has an error centered between 0.7 and 0.9 of
  its standard deviation below zero. The error of Algorithm 2 is centered at zero.

Algorithm 2 keeps the idea of a residual correction and changes how it is built.

## The four steps

**Step 1 (collection).** The first \(\tau\) rounds, \(\mathcal{S}_o\), are a shared uniform exploration. After it,
two greedy tracks take the rounds in turn, \(n_{\rm tr}\) rounds each. Each track runs Algorithm 1 on
\(\mathcal{S}_o\) and its own rounds only. The analysis uses the tracks twice: fold \(j \in \{1, 2\}\) estimates
with track \(j\) and corrects with the other track, \(j'\).

**Step 2 (fold fit).** Fit on \(\mathcal{S}_o\) and the first \(n_0\) rounds of track \(j\) (the preliminary fit),
and truncate the interaction to rank \(r_0\). Refit within the tangent space of this truncated fit on the remaining
\(n_{\rm ref} = n_{\rm tr} - n_0\) rounds of track \(j\), by a predictable recursion with ridge
\(\lambda_{\rm ref} = n_{\rm ref}\hat\kappa / (2 C_{\rm ref} \log n_{\rm ref})\), and truncate again. This gives
\(\hat\theta^{(j)}\).

**Step 3 (correction on the other track).** Over the \(n_{\rm tr}\) rounds of track \(j'\), a second predictable
recursion with ridge \(\lambda_{\rm cal} = n_{\rm tr}\hat\kappa / (2 C_{\rm cal} \log n_{\rm tr})\) gives weights
\(\omega_t\), and

\[
\mu^{(j)} = \langle A, \hat\theta^{(j)} \rangle + \sum_{t \in j'} \{ y_t - \psi'(\langle z_t, \hat\theta^{(j)}
\rangle)\}\, \omega_t ,
\]

\[
\big(V^{(j)}\big)^2 = \sum_{t \in j'} \{ y_t - \psi'(\langle z_t, \hat\theta^{(j)} \rangle)\}^2 \omega_t^2 .
\]

**Step 4 (aggregation).** \(\hat\mu = (\mu^{(1)} + \mu^{(2)})/2\) and \(\hat V_N = \tfrac12 \sqrt{(V^{(1)})^2 +
(V^{(2)})^2}\). The interval at level \(1 - \delta\) (`level`) is \(\hat\mu \pm \Phi^{-1}(1 - \delta/2)\, \hat V_N\),
with \(\Phi\) the standard normal distribution function.

The information constant \(\hat\kappa\) of both ridges is the average eigenvalue of the exploration rounds'
curvature-weighted Gram matrix on the tangent space. [Settings](settings.md) lists the constants and the choices
of \(n_0\).

## Why each ingredient

The second animation gives the reason for each ingredient, and ends with the intervals of simulated runs.

<video class="lrb-video" controls muted playsinline preload="metadata" poster="../../animations/two_track.png">
  <source src="../../animations/two_track.mp4" type="video/mp4">
</video>

**The tangent space.** A rank-\(r_0\) estimate can move, to first order, in only \(r_0(d_1 + d_2 - r_0)\)
directions. They form the tangent space, of dimension \(p_T = p_0 + r_0(d_1 + d_2 - r_0)\) with the main effects. The correction therefore has to match the loading
\(A\) in these directions only, not in all \(d_1 d_2\) coordinates. Low rank thus reduces the dimension of the
correction as it reduces the dimension of the estimation, and the length of the interval scales with the part of
\(A\) that lies in the tangent space.

**The refit.** The correction removes the error of the estimate inside the estimated tangent space only. What
remains is of second order in size, but it must also be small in the direction of the loading, because the
standard error is proportional to the tangent component of the loading and can be small. Step 2 therefore refits
the preliminary estimate within its tangent space, without a penalty, and truncates it to rank \(r_0\) again.

**Two tracks.** Given the exploration, the rounds of one track do not depend on the other. An estimate from
track \(j\) is therefore a fixed quantity for track \(j'\), and can be corrected with the residuals of track \(j'\)
as if it came from separate data. Estimation is separated from correction although both use greedily collected
rounds. Exchanging the roles and averaging uses every round once for each purpose.

**Predictable weights.** Each weight \(\omega_t\) is computed from the designs up to round \(t\) and from earlier
rewards, before \(y_t\) is used. The correction is then a sum of martingale differences, whose normalized sum is
asymptotically normal whatever the dependence between rounds. No convergence of the design to a fixed limit is
needed.

With independent observations and a preliminary fit from separate data, the tangent space and the refit would
suffice. The two tracks and the predictable weights are what adaptive collection adds.

[For statisticians](statisticians.md) develops these reasons step by step. It starts from the usual debiased
estimator and an experiment in which that estimator fails.

## What you get, and what you must provide

- The result holds, for each target, `estimate`, `se`, `lower` and `upper`, and the quantities behind them: the
  split `n0` and each fold's estimate and standard error.
- The intervals are asymptotically valid for targets fixed in advance. Choose the loadings without looking at the
  rewards of the run.
- The data must come from the two-track policy. Rounds logged by another policy do not have the structure that
  Steps 2 and 3 rely on.

## What is guaranteed

For a target fixed in advance and an interaction of fixed rank, the paper proves the following.

- **Validity.** When the number of rounds of each track grows faster than \(r_0^2(d_1 + d_2)^2\), up to
  logarithmic factors, \((\hat\mu - \mu^*)/\hat V_N\) is asymptotically standard normal, so the interval covers
  at its stated level. This needs no selection probabilities, and no convergence of the design to a fixed limit.
- **Length.** The length of the interval is proportional to the tangent component of the loading (see
  [Targets and loadings](targets.md#what-sets-the-length-of-an-interval)) and decreases like
  \(\sqrt{\log n / n}\).
- **Optimality.** No interval that is valid over the same models can be shorter by more than a factor of the
  order of \(\sqrt{\log n}\).

The guarantee is asymptotic. The last step of the [Workflow](../workflow.md) shows how to check the coverage on
simulated rounds that resemble yours. The precise statements are in the paper.

## References

- Xu, K., Han, Y. and Zhao, Z. (2026). Regret minimization and statistical inference for low-rank contextual
  generalized linear bandits, with applications to advertising and product design. Manuscript.
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. and Robins, J. (2018).
  Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1),
  C1-C68.
- Khamaru, K., Deshpande, Y., Lattimore, T., Mackey, L. and Wainwright, M. J. (2025). Near-optimal inference in
  adaptive linear regression. *The Annals of Statistics*, 53(6), 2329-2355.
