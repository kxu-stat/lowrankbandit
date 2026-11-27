# The model

## Rounds

In round \(t = 1, \ldots, n\) the policy sees \(K\) candidate arms, with features
\(m_{t,a} \in \mathbb{R}^{d_1}\), and a context \(x_t \in \mathbb{R}^{d_2}\). It shows one arm \(a_t\) and observes
the reward \(y_t\) of that arm only. On an ad platform, the arms are the candidate ads retrieved for the page, the
context describes the arriving user, and the reward is a click or the revenue that follows. The candidates change
from round to round. Their number \(K\) does not.

## Rewards

The reward of arm \(a\) follows a generalized linear model with linear predictor

\[
u_{t,a} \;=\; c_{t,a}^\top \gamma \;+\; m_{t,a}^\top \theta_m \;+\; x_t^\top \theta_x \;+\; m_{t,a}^\top \Theta\, x_t .
\]

The last term is the interaction of the arm with the context, through the matrix
\(\Theta \in \mathbb{R}^{d_1 \times d_2}\). The first three are main effects: of further covariates \(c_{t,a}\)
of the arm, of the arm's features and of the context. They are optional and are not penalized.

The expected reward is \(\psi'(u_{t,a})\). The package covers two families:

| Family | Reward | \(\psi(u)\) | Expected reward |
|---|---|---|---|
| `"gaussian"` | continuous, such as revenue | \(u^2/2\) | \(u\) |
| `"binomial"` | clicks out of \(N\) trials (`trials`) | \(N \log(1 + e^u)\) | \(N / (1 + e^{-u})\) |

## Low rank

The matrix \(\Theta\) alone has \(d_1 d_2\) coefficients, so a fit without structure needs a number of rounds that
grows with \(d_1 d_2\). The package takes \(\Theta\) to have a low rank \(r_0\): the interaction then acts through
\(r_0\) products of a latent score of the ad and a latent score of the user, the structure behind matrix
factorization in recommender systems. A matrix of rank \(r_0\) has \(r_0(d_1 + d_2 - r_0)\) free parameters instead
of \(d_1 d_2\). With 16 features on each side and rank 2, that is 60 instead of 256.

Algorithm 1 does not need the rank: its nuclear-norm penalty finds the low-rank structure. Algorithm 2 takes the
rank as an input, or chooses it from the data.

## One parameter vector

The functions stack all coefficients into one vector, main effects first:

\[
\theta = (\gamma,\; \theta_m,\; \theta_x,\; \operatorname{vec}\Theta), \qquad
z_{t,a} = (c_{t,a},\; m_{t,a},\; x_t,\; \operatorname{vec}(m_{t,a} x_t^\top)),
\]

so that \(u_{t,a} = \langle z_{t,a}, \theta \rangle\). Here \(\operatorname{vec}\) stacks the columns of a matrix,
and \(p_0\) denotes the number of main-effect coefficients, which is 0 in the model with the interaction only.
An estimate returned by the package is such a vector \(\hat\theta\). [Targets and loadings](targets.md) shows how to
address its parts.

## Regret

The regret of a policy over \(n\) rounds is the expected reward it loses against the best arm of each round,

\[
\sum_{t \le n} \Big\{ \max_{a} \psi'(u_{t,a}) - \psi'(u_{t,a_t}) \Big\} .
\]

It is known only in simulations, where the true parameter is known.
