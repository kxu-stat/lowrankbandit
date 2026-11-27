# Examples

Complete analyses on simulated rounds, meant to be read in order: the first is a full analysis from the rounds to
the intervals, and each of the others adds one thing. Every page says what you will learn from it, shows the real
output of its code, and ends with what to remember and things to try. Its "Open in Colab" button runs it in the
browser without installing anything.

<div class="grid cards lrb-gallery" markdown>

-   [![Cumulative regret of Algorithm 1](../assets/examples/ad_platform.png)](ad_platform.ipynb)

    **[1. An ad platform](ad_platform.ipynb)**

    Choose ads with Algorithm 1, report intervals with Algorithm 2, and check how often they cover.

-   [![Click rates](../assets/examples/binary_clicks.png)](binary_clicks.ipynb)

    **[2. Binary clicks](binary_clicks.ipynb)**

    The logistic model for click and no click, with intervals for log odds and odds ratios.

-   [![Intervals for three targets](../assets/examples/main_effects.png)](main_effects.ipynb)

    **[3. Main effects and covariates](main_effects.ipynb)**

    Main effects of ads and users, further covariates, rounds built from arrays, and targets that mix them.

-   [![Regret of three policies](../assets/examples/regret_baselines.png)](regret_baselines.ipynb)

    **[4. Regret against baselines](regret_baselines.ipynb)**

    Algorithm 1 against the same greedy policy without the low-rank penalty and against random choice.

</div>

## In R

The same analyses with the R package are in
[`R/inst/examples`](https://github.com/kxu-stat/lowrankbandit/tree/main/R/inst/examples), one script per example.
After installation they are also found with `system.file("examples", package = "lowrankbandit")`.

## The paper's study

[Case study: news recommendation with MIND](mind.md) follows the paper's application to real news impressions step
by step: the features, the model, the evaluation with a known truth, the targets and the results.

The simulations and the MIND study of the paper are larger than these examples and run on a cluster. Their code is
described in [Reproducing the paper](../reproducing.md).
