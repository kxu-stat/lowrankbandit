# An ad platform: choosing ads, then reporting intervals.
#
#     Rscript ad_platform.R      (or: source(system.file("examples", "ad_platform.R", package = "lowrankbandit")))
#
# The R version of the example at https://kxu-stat.github.io/lowrankbandit/examples/ad_platform/ .  R draws its own
# random numbers, so the rounds, and hence the numbers, differ from those of the Python version.
library(lowrankbandit)
set.seed(2)

# the rounds: 20 candidate ads with 10 features each, one user with 10 features, an interaction of rank 2
d1 <- 10; d2 <- 10; K <- 20; n <- 3000
Theta <- low_rank_truth(d1, d2, rank = 2)
s <- simulate_stream(n, d1, d2, K, Theta, noise_sd = 0.5)

# choosing ads: Algorithm 1
policy <- greedy_policy(d1, d2, horizon = n)
regret <- numeric(n)
for (t in 1:n) {
  a <- policy$choose(s$arms[t, , ], s$contexts[t, ])           # the ad to show (1, ..., K)
  policy$observe(s$reward(t, a))                               # its reward
  regret[t] <- s$regret(t, a)                                  # known here, because Theta is
}
error <- sqrt(sum((policy$estimate() - vec(Theta))^2) / sum(Theta^2))
cat(sprintf("exploration rounds: %d\n", policy$tau))
cat(sprintf("cumulative regret: %.1f, of which %.1f in the last 1,000 rounds\n", sum(regret), sum(tail(regret, 1000))))
cat(sprintf("best ad shown in %.0f%% of the rounds\n", 100 * mean(regret == 0)))
cat(sprintf("relative error of the estimate of Theta: %.3f\n", error))

# collecting for inference: the two-track policy (run() is the loop above in one call)
two_track <- two_track_policy(d1, d2, horizon = n)
regret_two_track <- run(two_track, s)
data <- two_track$data()
cat(sprintf("cumulative regret: one track %.1f, two tracks %.1f\n", sum(regret), sum(regret_two_track)))

# targets: a user x, two ads m1 and m2, and their comparison
m1 <- rnorm(d1); m2 <- rnorm(d1); x <- rnorm(d2)
A <- rbind(interaction_loading(m1 %o% x, data$p0),
           interaction_loading(m2 %o% x, data$p0),
           interaction_loading((m1 - m2) %o% x, data$p0))

# intervals: Algorithm 2
res <- two_track_inference(data, A, rank = 2)
print(round(data.frame(estimate = res$estimate, lower = res$lower, upper = res$upper,
                       truth = as.vector(A %*% vec(Theta)), row.names = c("ad 1", "ad 2", "ad 1 - ad 2")), 3))

# do the intervals cover?  The whole run repeated on new rounds (a few minutes)
A_diff <- interaction_loading((m1 - m2) %o% x, 0)
streams <- 50
T <- numeric(streams)
for (b in 1:streams) {
  Theta_b <- low_rank_truth(d1, d2, rank = 2)
  policy_b <- two_track_policy(d1, d2, horizon = n)
  run(policy_b, simulate_stream(n, d1, d2, K, Theta_b, noise_sd = 0.5))
  res_b <- two_track_inference(policy_b$data(), A_diff, rank = 2)
  T[b] <- (res_b$estimate - sum(A_diff * vec(Theta_b))) / res_b$se
}
cat(sprintf("intervals that contain the truth: %d of %d\n", sum(abs(T) <= 1.96), streams))
cat(sprintf("standardized estimates: mean %.2f, standard deviation %.2f\n", mean(T), sd(T)))
