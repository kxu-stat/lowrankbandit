---
hide:
  - navigation
  - toc
---

# lowrankbandit

<div class="lrb-hero" markdown>

![](assets/logo.svg)

<p class="lrb-name">lowrankbandit</p>

<p class="lrb-tagline">Greedy contextual bandits with a low-rank interaction, and asymptotically valid confidence
intervals from the data they collect. In Python and R.</p>

[Getting started](getting-started.md){ .md-button .md-button--primary }
[Examples](examples/index.md){ .md-button }
[GitHub](https://github.com/kxu-stat/lowrankbandit){ .md-button }

</div>

An ad platform shows one of \(K\) candidate ads to each arriving user. Whether the user responds depends on how the
ad's features interact with the user's, through a \(d_1 \times d_2\) matrix of interaction effects that is typically
of low rank. `lowrankbandit` learns this matrix while it chooses the ads, and afterward gives confidence intervals
for questions about it, such as how much more a given user responds to one ad than to another. The intervals are
asymptotically valid although every choice was made greedily from the data.

The package implements the methods of *Regret Minimization and Statistical Inference for Low-Rank Contextual
Generalized Linear Bandits, with Applications to Advertising and Product Design*, by Ke Xu, Yuefeng Han and Zifeng
Zhao.

## See it run

A simulated platform with 8 candidate ads per round, 8 features on each side and an interaction of rank 2. The
first tab replays one run of 3,000 rounds. The second shows the intervals from 500 such runs.

<div id="lrb-demo" data-src="assets/demo_data.json">The demo needs JavaScript.</div>

## The interface

In outline, with `arms`, `contexts`, `reward_of` and the loading `A` standing for your own data.
[Getting started](getting-started.md) has a complete example that runs as it is.

=== "Python"

    ```python
    import lowrankbandit as lrb

    policy = lrb.TwoTrackPolicy(d1, d2, horizon=n)
    for t in range(policy.horizon):
        a = policy.choose(arms[t], contexts[t])  # K x d1 arms, d2 context
        policy.observe(reward_of(a))             # show arm a, record reward

    res = lrb.two_track_inference(policy.data(), A, rank=2)
    print(res["estimate"], res["lower"], res["upper"])
    ```

=== "R"

    ```r
    library(lowrankbandit)

    policy <- two_track_policy(d1, d2, horizon = n)
    for (t in 1:policy$horizon) {
      a <- policy$choose(arms[t, , ], contexts[t, ])  # K x d1 arms, d2 context
      policy$observe(reward_of(a))                    # show arm a, record reward
    }
    res <- two_track_inference(policy$data(), A, rank = 2)
    print(c(res$estimate, res$lower, res$upper))
    ```

## Where to start

<div class="grid cards" markdown>

-   :material-rocket-launch-outline:{ .lg .middle } **[Getting started](getting-started.md)**

    ---

    New to the package? Run both algorithms on a simulated ad platform, in Python or R.

-   :material-format-list-numbered:{ .lg .middle } **[Workflow](workflow.md)**

    ---

    The steps of an analysis in order, from your own rounds to a confidence interval.

-   :material-book-open-variant:{ .lg .middle } **[User guide](guide/index.md)**

    ---

    The model, the two algorithms and the reason behind each of their steps.

-   :material-chart-line:{ .lg .middle } **[Examples](examples/index.md)**

    ---

    Complete analyses with their output, which also run in the browser on Colab.

-   :material-language-python:{ .lg .middle } **[Python API](reference/python.md)**

    ---

    Every function of the Python package, with its arguments and defaults.

-   :material-language-r:{ .lg .middle } **[R API](https://kxu-stat.github.io/lowrankbandit/R/reference/)**

    ---

    The same functions in the R package.

</div>

## The two algorithms

### Algorithm 1: choosing arms

A short uniform exploration, then always the arm that the current fit rates highest, with a nuclear-norm-penalized
GLM refitted every round. On rounds where one arm clearly leads, an accurate fit already selects it, so the greedy
choices keep supplying the information that the estimate needs, and no further exploration is required.
[More in the user guide](guide/greedy.md).

=== "The procedure"

    <video class="lrb-video" controls muted playsinline preload="metadata" poster="animations/greedy_overview.png">
      <source src="animations/greedy_overview.mp4" type="video/mp4">
    </video>

=== "In action"

    <video class="lrb-video" controls muted playsinline preload="metadata" poster="animations/greedy.png">
      <source src="animations/greedy.mp4" type="video/mp4">
    </video>

### Algorithm 2: inference

Two greedy tracks take the rounds in turn after a shared exploration. The estimate from one track is corrected with
the residuals of the other, within the tangent space of low-rank matrices and with weights fixed before each reward
is seen. The result is an asymptotically normal estimate of a linear functional fixed in advance.
[More in the user guide](guide/inference.md). The page [For statisticians](guide/statisticians.md) explains why
the usual debiased estimator does not apply to greedily collected data.

=== "The procedure"

    <video class="lrb-video" controls muted playsinline preload="metadata" poster="animations/two_track_overview.png">
      <source src="animations/two_track_overview.mp4" type="video/mp4">
    </video>

=== "In action"

    <video class="lrb-video" controls muted playsinline preload="metadata" poster="animations/two_track.png">
      <source src="animations/two_track.mp4" type="video/mp4">
    </video>

## Main features

- **Rewards.** Gaussian rewards and binomial rewards with the logit link, such as clicks.
- **Model.** A low-rank interaction of arm features and context, with optional unpenalized main effects of both
  and of further covariates.
- **No rank needed to choose arms.** Algorithm 1 uses the nuclear-norm penalty, with its level chosen by
  cross-validation inside the run. No tuning is asked of the user.
- **Targets.** Intervals for linear functionals of the parameter fixed in advance: one coefficient, the effect
  of an ad on a user, a comparison of two ads.
- **Python and R.** The same functions, arguments and defaults. Given the same rounds and exploration arms, the
  two packages choose the same arms and return the same estimates, which the tests check.
- **Few dependencies.** numpy and scipy in Python. Rcpp and RcppEigen in R.

## Source code and maintenance

The source is on GitHub at [kxu-stat/lowrankbandit](https://github.com/kxu-stat/lowrankbandit), under the MIT
license, with the Python package in `python/`, the R package in `R/` and the code of the paper's numerical study
in `reproduction/`. Questions and bug reports are welcome as
[GitHub issues](https://github.com/kxu-stat/lowrankbandit/issues). The package is maintained by
[Ke Xu](https://kxu-stat.github.io/).

## Citation

If you use the package, please cite the paper:

```bibtex
@unpublished{xu2026lowrankbandit,
  title  = {Regret Minimization and Statistical Inference for Low-Rank Contextual Generalized Linear Bandits,
            with Applications to Advertising and Product Design},
  author = {Xu, Ke and Han, Yuefeng and Zhao, Zifeng},
  year   = {2026},
  note   = {Manuscript}
}
```
