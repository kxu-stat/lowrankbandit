# Targets and loadings

Algorithm 2 gives an interval for a linear functional of the parameter,

\[
\mu^* = \langle A, \theta^* \rangle ,
\]

where the vector \(A\), the loading, says which combination of coefficients you care about. The parameter stacks
the main effects first and then the columns of the interaction, \(\theta = (\gamma, \theta_m, \theta_x,
\operatorname{vec}\Theta)\), as described in [The model](model.md).

## Targets on the interaction

Most questions concern the interaction. Write the target as a \(d_1 \times d_2\) matrix \(A_\Theta\), so that
\(\mu^* = \langle A_\Theta, \Theta^* \rangle = \sum_{ij} (A_\Theta)_{ij} \Theta^*_{ij}\), and let
`interaction_loading` put it in the right place, with zeros for the \(p_0\) main-effect coefficients.

| Question | \(A_\Theta\) |
|---|---|
| one coefficient \(\Theta^*_{ij}\) | \(e_i e_j^\top\) |
| the effect \(m^\top \Theta^* x\) of an ad \(m\) on a user \(x\) | \(m x^\top\) |
| two ads \(m_1, m_2\) compared for a user \(x\) | \((m_1 - m_2)\, x^\top\) |
| an ad \(m\) for the average user of a group | \(m \bar x^\top\), with \(\bar x\) the group's mean features |

=== "Python"

    ```python
    import numpy as np
    import lowrankbandit as lrb

    data = policy.data()                                    # after a two-track run
    A = lrb.interaction_loading(np.outer(m1 - m2, x), data["p0"])
    res = lrb.two_track_inference(data, A, rank=2)
    ```

=== "R"

    ```r
    data <- policy$data()                                   # after a two-track run
    A <- interaction_loading((m1 - m2) %o% x, data$p0)
    res <- two_track_inference(data, A, rank = 2)
    ```

## Several targets at once

Stack the loadings as the rows of a matrix. The result then holds one estimate, standard error and interval per
row. Each interval has the stated level on its own, not jointly with the others.

=== "Python"

    ```python
    A = np.vstack([lrb.interaction_loading(np.outer(m1, x), data["p0"]),
                   lrb.interaction_loading(np.outer(m2, x), data["p0"]),
                   lrb.interaction_loading(np.outer(m1 - m2, x), data["p0"])])
    res = lrb.two_track_inference(data, A, rank=2)
    res["estimate"], res["lower"], res["upper"]             # arrays of length 3
    ```

=== "R"

    ```r
    A <- rbind(interaction_loading(m1 %o% x, data$p0),
               interaction_loading(m2 %o% x, data$p0),
               interaction_loading((m1 - m2) %o% x, data$p0))
    res <- two_track_inference(data, A, rank = 2)
    cbind(res$estimate, res$lower, res$upper)               # three rows
    ```

## Targets that involve main effects

With main effects in the model, the comparison of two ads for a user has a main-effect part and an interaction
part: the difference of their linear predictors is
\((m_1 - m_2)^\top \theta_m + (m_1 - m_2)^\top \Theta\, x\). Write the full loading in the order of the parameter.
With \(q\) further covariates, whose values are taken equal for the two ads here:

=== "Python"

    ```python
    diff = m1 - m2
    A = np.concatenate([np.zeros(q),                        # gamma
                        diff,                               # theta_m
                        np.zeros(d2),                       # theta_x
                        lrb.vec(np.outer(diff, x))])        # vec(Theta)
    ```

=== "R"

    ```r
    diff <- m1 - m2
    A <- c(rep(0, q),                                       # gamma
           diff,                                            # theta_m
           rep(0, d2),                                      # theta_x
           vec(diff %o% x))                                 # vec(Theta)
    ```

The [main effects example](../examples/main_effects.ipynb) reports both the full comparison and its interaction
part.

## What sets the length of an interval

The standard error of a target is proportional to the *tangent component* of its loading,

\[
\big\| \mathcal{P}_{\mathcal T}(A_\Theta) \big\|_F ,
\qquad
\mathcal{P}_{\mathcal T}(A_\Theta) = U U^\top A_\Theta + A_\Theta V V^\top - U U^\top A_\Theta V V^\top ,
\]

where \(U\) and \(V\) hold the left and right singular vectors of \(\Theta^*\). This is the part of the target
that a rank-\(r_0\) matrix can change to first order, and it can be much smaller than \(\|A_\Theta\|_F\).

The table gives six targets of one two-track run of the [ad platform example](../examples/ad_platform.ipynb)
(\(d_1 = d_2 = 10\), rank 2, 3,000 rounds). The tangent component varies fiftyfold across them, and the ratio of the
standard error to it stays between 0.020 and 0.028.

| Target | \(\|A_\Theta\|_F\) | tangent component | standard error | ratio |
|---|---|---|---|---|
| ad 1 for the user, \(m_1 x^\top\) | 10.83 | 5.81 | 0.134 | 0.023 |
| ad 2 for the user, \(m_2 x^\top\) | 14.11 | 7.94 | 0.168 | 0.021 |
| their comparison, \((m_1 - m_2) x^\top\) | 14.25 | 7.71 | 0.156 | 0.020 |
| a matrix of independent normal entries | 9.73 | 5.97 | 0.135 | 0.023 |
| the entry with the largest tangent component | 1.00 | 0.89 | 0.020 | 0.023 |
| the entry with the smallest tangent component | 1.00 | 0.16 | 0.004 | 0.028 |

So an interval is short when the target lies mostly outside the row and column spaces of the interaction, and
long when it lies inside them. To see where a target of yours stands, compute its tangent component from a fitted
interaction. The result of `two_track_inference` holds the estimate of each fold:

=== "Python"

    ```python
    def tangent_component(A_Theta, Theta_hat, rank):
        U, _, Vt = np.linalg.svd(Theta_hat)
        PU = U[:, :rank] @ U[:, :rank].T                    # projector on the column space
        PV = Vt[:rank].T @ Vt[:rank]                        # projector on the row space
        return np.linalg.norm(PU @ A_Theta + A_Theta @ PV - PU @ A_Theta @ PV)

    Theta_hat = res["theta"][0][-d1 * d2:].reshape(d1, d2, order="F")   # the first fold's interaction
    tangent_component(np.outer(m1 - m2, x), Theta_hat, rank=2)
    ```

=== "R"

    ```r
    tangent_component <- function(A_Theta, Theta_hat, rank) {
      s <- svd(Theta_hat, nu = rank, nv = rank)
      PU <- s$u %*% t(s$u)                                  # projector on the column space
      PV <- s$v %*% t(s$v)                                  # projector on the row space
      norm(PU %*% A_Theta + A_Theta %*% PV - PU %*% A_Theta %*% PV, "F")
    }

    Theta_hat <- matrix(tail(res$theta[[1]], d1 * d2), d1, d2)       # the first fold's interaction
    tangent_component((m1 - m2) %o% x, Theta_hat, rank = 2)
    ```

## Two rules

- **Fix the targets in advance.** The intervals are valid for loadings chosen without looking at the rewards of
  the run. A target picked because its estimate looks large is no longer covered at the stated level.
- **Mind the scale.** Under the binomial family the target is on the log-odds scale. Exponentiate the ends of an
  interval for a comparison to read it as an odds ratio.
