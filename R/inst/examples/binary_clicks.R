# Binary clicks: the logistic model.
#
#     Rscript binary_clicks.R    (or: source(system.file("examples", "binary_clicks.R", package = "lowrankbandit")))
#
# The R version of the example at https://kxu-stat.github.io/lowrankbandit/examples/binary_clicks/ .  R draws its
# own random numbers, so the rounds, and hence the numbers, differ from those of the Python version.
library(lowrankbandit)
set.seed(1)

# the rounds: 8 candidate ads, 6 features on each side, an interaction of rank 1; rewards are clicks
d1 <- 6; d2 <- 6; K <- 8; n <- 20000
Theta <- low_rank_truth(d1, d2, rank = 1, signal = 2)
s <- simulate_stream(n, d1, d2, K, Theta, family = "binomial")

# collection: the two-track policy with the binomial family
policy <- two_track_policy(d1, d2, horizon = n, family = "binomial")
rounds <- policy$horizon                                       # both tracks get the same number of rounds
clicks <- numeric(rounds)
for (t in 1:rounds) {
  a <- policy$choose(s$arms[t, , ], s$contexts[t, ])
  clicks[t] <- s$reward(t, a)                                  # 1 for a click, 0 otherwise
  policy$observe(clicks[t])
}
probability <- t(sapply(1:rounds, s$means))                    # the click probability of every candidate
cat(sprintf("click rate of the policy:      %.3f\n", mean(clicks)))
cat(sprintf("random choice among the %d ads: %.3f\n", K, mean(probability)))
cat(sprintf("always the best ad:            %.3f\n", mean(apply(probability, 1, max))))

# intervals on the log-odds scale: a user x, two ads m1 and m2, and their comparison
m1 <- rnorm(d1); m2 <- rnorm(d1); x <- rnorm(d2)
data <- policy$data()
A <- rbind(interaction_loading(m1 %o% x, data$p0),
           interaction_loading(m2 %o% x, data$p0),
           interaction_loading((m1 - m2) %o% x, data$p0))
res <- two_track_inference(data, A, rank = 1)
truth <- as.vector(A %*% vec(Theta))
print(round(data.frame(estimate = res$estimate, lower = res$lower, upper = res$upper, truth = truth,
                       row.names = c("ad 1", "ad 2", "ad 1 - ad 2")), 3))

# the comparison as an odds ratio
cat(sprintf("odds ratio of ad 1 against ad 2: %.2f, 95%% interval [%.2f, %.2f], truth %.2f\n",
            exp(res$estimate[3]), exp(res$lower[3]), exp(res$upper[3]), exp(truth[3])))
