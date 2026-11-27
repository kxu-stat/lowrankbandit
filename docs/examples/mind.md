# Case study: news recommendation with MIND

The paper applies both algorithms to MIND, the Microsoft News Dataset (Wu et al., 2020). This page follows that
study along the steps of the [Workflow](../workflow.md), as a model for an analysis that starts from logged data.
The numbers are those of the paper, and the code is in the repository's
[`reproduction/realdata/`](https://github.com/kxu-stat/lowrankbandit/tree/main/reproduction/realdata) folder. The
data are not redistributed. That folder's README says where to download them.

## The problem

A reader opens the news page, the site has a list of candidate articles for this reader, and it decides which one
to show first. Two questions follow the [problem formulation](../workflow.md#0-problem-formulation).

- **During the run:** which of the \(K = 10\) candidate articles to show, so that few clicks are lost.
- **After the run:** how much more the readers of a category, such as news or sports, click on its articles than
  the average user does, and how much of this difference is specific to the match of article and reader.

## Rounds and features

A round is an impression. MIND-small has 156,965 impressions of 50,000 users. The study keeps the 27,087 users
with at least ten articles in their recent history, and draws the rounds from their 86,045 impressions with at
least ten displayed articles.

| Quantity | In MIND | Dimension |
|---|---|---|
| arm features \(m_{t,a}\) | principal components of the GloVe encoding of the article's title | 16 |
| context \(x_t\) | the same encoding averaged over the reader's last 50 articles | 16 |
| further covariates \(c_{t,a}\) | an intercept, the share of the reader's history in the article's category, the log size of the list | 3 |
| reward | a click on the article shown | binary |

Both feature vectors are standardized and scaled to a common norm, so that the penalty treats their directions
alike, and the two nonconstant covariates are standardized too. The share of the reader's history in the article's category is a
strong predictor that needs no low-rank structure, so it enters as a covariate with its own coefficient.

## Reward model

Clicks are binary, and the model has every term of [the model](../guide/model.md):

\[
\operatorname{logit} \mathbb{P}(\text{click}) = c_{t,a}^\top \gamma + m_{t,a}^\top \theta_m + x_t^\top \theta_x +
m_{t,a}^\top \Theta\, x_t ,
\]

with 35 unpenalized coefficients and a \(16 \times 16\) interaction of rank 2. In the package, this model is

```python
policy = lrb.TwoTrackPolicy(d1=16, d2=16, horizon=n, family="binomial",
                            main_effects=True, n_covariates=3)
```

## An evaluation with a known truth

A log records the click of the article that was shown, not of the articles that a new policy would have shown.
Regret and coverage also need the true parameter. The study therefore keeps the features of the data and draws
the clicks from a model fitted to them: a rank-two logistic fit to the 4.26 million labeled pairs of the log. A
policy then sees only the click of the article it shows, and its regret and the true value of every target are
known.

Clicks are rare in the log. As is common for click data, the study uses the click model of a log that keeps every
click and a quarter of the other pairs. Under the logistic model, this adds \(\log 4\) to the intercept and
leaves every other coefficient unchanged, so the ranking of the candidates and the targets below are the same.
The mean click probability rises from 5.2% to 17.1%, and each round carries more information.

## Choosing articles

Algorithm 1 runs with its defaults: 55 exploration rounds out of 40,000, and the penalty level by cross-validation
inside the run. It is compared with logistic OFUL, which fits all coefficients without the low rank, and with
GLM-ESTR, which is told a rank. Both are run over their authors' grids of tuning constants, and their best
configuration is reported.

| Policy | Mean regret at 40,000 rounds, in expected clicks |
|---|---|
| Algorithm 1 | 440 |
| the two-track policy of Algorithm 2 | 1.57 times that of Algorithm 1 |
| logistic OFUL, best configuration | 821 |
| GLM-ESTR, best configuration | 958 |

The regret of Algorithm 1 is about 90% below that of a uniformly random choice. Giving it the longer exploration
that GLM-ESTR selects changes its regret only moderately. The two-track policy, which the intervals below
require, stays below both competitors.

## Targets

For each of the eight largest categories, the study compares the readers of the category with the average user,
at the category's average article \(m_k\). With \(x_k\) and \(\bar x\) the mean features of the category's readers
and of all users, and \(c_k\) and \(\bar c_k\) the corresponding mean covariates, the four targets are

\[
\begin{aligned}
\mu_{k,1} &= (c_k - \bar c_k)^\top \gamma + (x_k - \bar x)^\top \theta_x + m_k^\top \Theta (x_k - \bar x), \\
\mu_{k,2} &= (x_k - \bar x)^\top \theta_x + m_k^\top \Theta (x_k - \bar x), \\
\mu_{k,3} &= m_k^\top \Theta (x_k - \bar x), \\
\mu_{k,4} &= m_k^\top \theta_m + x_k^\top \theta_x + m_k^\top \Theta x_k .
\end{aligned}
\]

The first is the log odds ratio of the readers against the average user. The second is its part from the
reader's features, and the third its interaction part. The fourth is the readers' click log odds.

Each is a linear functional of the parameter, with a loading written in the order of the parameter as in
[Targets and loadings](../guide/targets.md#targets-that-involve-main-effects). All of them are fixed before the
run, from the features alone.

## Intervals

Algorithm 2 runs with rank 2, so that the correction works in a tangent space of dimension
\(35 + 2\,(16 + 16 - 2) = 95\) instead of \(35 + 256\). Over 1,000 streams, at 40,000 rounds:

- the 95% intervals of the 32 targets cover the truth in 93.3% to 96.5% of the streams,
- the standardized errors have standard deviations between 0.99 and 1.01 for the four targets of the news
  category, and their histograms are close to the normal curve.

For the news category, the readers' log odds ratio is 0.262 in the generating model. Its interval has a mean
half-width of 0.122 and excludes zero in 99% of the streams. Its interaction part is 0.008, with a mean half-width
of 0.027, and its interval excludes zero in 8.2% of the streams. The intervals thus detect that readers of news
click more on news articles, and they do not attribute this to the interaction. In the generating model the
difference comes from the covariates, which include the share of news in the reader's history: they contribute
0.293, the reader's main effect \(-0.039\), and the interaction 0.008.

## What carries over to your own data

- **Build features on comparable scales.** Standardize the arm features and the context. Reduce high-dimensional
  encodings, such as text embeddings, to a moderate number of components first.
- **Give known strong predictors their own coefficients.** They enter as covariates or main effects, without a
  penalty, and the low-rank interaction is left to capture what is specific to the pair.
- **Evaluate with a model fitted to the log.** Draw the rewards from it, and both the regret and the coverage can
  be measured on rounds that resemble the real ones.
- **Decompose the target.** Intervals for the parts of a comparison show where an effect comes from.
