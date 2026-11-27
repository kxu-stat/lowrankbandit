# Main effects and covariates.
#
#     Rscript main_effects.R     (or: source(system.file("examples", "main_effects.R", package = "lowrankbandit")))
#
# The R version of the example at https://kxu-stat.github.io/lowrankbandit/examples/main_effects/ .  R draws its
# own random numbers, so the rounds, and hence the numbers, differ from those of the Python version.
library(lowrankbandit)
set.seed(2)

# the rounds, from arrays: features of the candidates and of the users, and two further covariates per candidate
d1 <- 6; d2 <- 6; K <- 8; q <- 2; n <- 4000
arms <- array(rnorm(n * K * d1), c(n, K, d1))
contexts <- matrix(rnorm(n * d2), n, d2)
covariates <- array(rnorm(n * K * q), c(n, K, q))

# the parameter, in the order (gamma, theta_m, theta_x, vec(Theta))
gamma <- c(0.5, -0.3)
theta_m <- 0.3 * rnorm(d1); theta_x <- 0.3 * rnorm(d2)
Theta <- low_rank_truth(d1, d2, rank = 1)
theta <- c(gamma, theta_m, theta_x, vec(Theta))
s <- stream(arms, contexts, theta, noise = 0.5 * rnorm(n), covariates = covariates, main_effects = TRUE)

# collection: the policy is told which terms the model has; in your own loop, call
# policy$choose(arms, context, covariates)
policy <- two_track_policy(d1, d2, horizon = n, main_effects = TRUE, n_covariates = q)
regret <- run(policy, s)
data <- policy$data()
cat(sprintf("main-effect coefficients: %d\n", data$p0))
cat(sprintf("exploration rounds: %d\n", policy$tau))
cat(sprintf("cumulative regret: %.1f\n", sum(regret)))

# targets: two ads compared for a user (with the same covariates), the interaction part of this comparison,
# and the coefficient of the first covariate
m1 <- rnorm(d1); m2 <- rnorm(d1); x <- rnorm(d2)
diff <- m1 - m2
A_full <- c(rep(0, q), diff, rep(0, d2), vec(diff %o% x))
A_interaction <- interaction_loading(diff %o% x, data$p0)
A_covariate <- c(1, rep(0, data$p0 + d1 * d2 - 1))
A <- rbind(A_full, A_interaction, A_covariate)

# intervals
res <- two_track_inference(data, A, rank = 1)
print(round(data.frame(estimate = res$estimate, lower = res$lower, upper = res$upper,
                       truth = as.vector(A %*% theta),
                       row.names = c("ad 1 - ad 2", "its interaction part", "first covariate")), 3))
