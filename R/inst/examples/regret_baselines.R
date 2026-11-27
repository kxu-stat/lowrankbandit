# Regret against baselines.
#
#     Rscript regret_baselines.R (or: source(system.file("examples", "regret_baselines.R", package = "lowrankbandit")))
#
# The R version of the example at https://kxu-stat.github.io/lowrankbandit/examples/regret_baselines/ .  R draws
# its own random numbers, so the rounds, and hence the numbers, differ from those of the Python version.
library(lowrankbandit)
set.seed(2)

# three ways of choosing, on the same rounds: Algorithm 1, the same greedy policy with a near-zero penalty
# (c = 1e-4), and random choice among the candidates; 20 streams of 3,000 rounds (several minutes)
d1 <- 10; d2 <- 10; K <- 20; n <- 3000; streams <- 20
regret <- array(0, c(3, streams, n), list(c("Algorithm 1", "near-zero penalty", "random choice"), NULL, NULL))
for (b in 1:streams) {
  Theta <- low_rank_truth(d1, d2, rank = 2)
  s <- simulate_stream(n, d1, d2, K, Theta, noise_sd = 0.5)
  explore <- sample.int(K, n, replace = TRUE)                  # the same exploration arms for both greedy policies
  regret[1, b, ] <- run(greedy_policy(d1, d2, horizon = n, explore_arms = explore), s)
  regret[2, b, ] <- run(greedy_policy(d1, d2, horizon = n, c_lam = 1e-4, explore_arms = explore), s)
  regret[3, b, ] <- sapply(1:n, function(t) s$regret(t, sample.int(K, 1)))
}
total <- apply(regret, c(1, 2), sum)
print(round(cbind("cumulative regret" = rowMeans(total), "standard error" = apply(total, 1, sd) / sqrt(streams)), 1))

# the mean cumulative regret of the two greedy policies
if (interactive()) {
  curves <- apply(apply(regret, c(1, 2), cumsum), c(1, 2), mean)   # rounds x policies
  matplot(curves[, 1:2], type = "l", lty = 1, lwd = 2, col = c("#1f5fa8", "#d9822b"),
          xlab = "round", ylab = "cumulative regret")
  legend("bottomright", rownames(regret)[1:2], lty = 1, lwd = 2, col = c("#1f5fa8", "#d9822b"), bty = "n")
}
