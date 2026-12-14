# Unit tests: Theorem 1 vs Proposition 1 recursion, weight bounds, exact MSE.
# Run from the code/ directory:  Rscript test_core.R

source("tweedie_gmm.R")
set.seed(1)

# 1) Kalman recursion reproduces Theorem 1 for gamma(l) = v rho^l, incl. missing years
I <- 500; T <- 6
q <- matrix(exp(rnorm(I * T, 0, 0.7)), I, T)
mask <- matrix(runif(I * T) > 0.2, I, T)
v <- 0.7; rho <- 0.6; a <- 2
gam <- v * rho^(0:T)
w_direct <- bl_weights(gam, a, q, mask)
w_kal <- kalman_weights(v, rho, a, q, mask)$w
cat("max |w_direct - w_kalman| =", max(abs(w_direct - w_kal)), "\n")
stopifnot(max(abs(w_direct - w_kal)) < 1e-7)
cat("min weight", min(w_kal[mask]), " max weight sum", max(rowSums(w_kal)), "< rho =", rho, "\n")
stopifnot(all(w_kal[mask] > 0), all(rowSums(w_kal) < rho))

# 2) exchangeable limit
stopifnot(max(abs(exch_weights(v, a, q, mask) - bl_weights(rep(v, T + 1), a, q, mask))) < 1e-8)

# 3) recency: constant mu -> increasing weights; counterexample with varying mu
wc <- kalman_weights(v, rho, a, matrix(1.3, 1, T), matrix(TRUE, 1, T))$w
cat("constant-mu weights", round(wc, 4), "\n")
stopifnot(all(diff(drop(wc)) > 0))
wv <- kalman_weights(0.5, 0.8, 1, matrix(c(0.01, 25), 1), matrix(TRUE, 1, 2))$w
cat("counterexample weights (d_1 small, d_2 large):", round(wv, 4), "\n")

# 4) simulated MSE of the oracle-parameter predictor matches the exact formula
v0 <- 0.5; r1 <- 0.7; phi <- 10; p <- 1.5
lp <- logar1_params(v0, r1)
gam <- gamma_logar1(0:5, lp["s2w"], lp["rhow"])
a0 <- phi * exp(lp["s2w"] * p * (p - 1) / 2)
sims <- exs <- numeric(40)
for (r in 1:40) {
  d <- simulate_panel(I = 20000, T = 5, phi = phi, p = p, s2w = lp["s2w"], rhow = lp["rhow"])
  mu <- d$mu; qq <- mu[, 1:5]^(p - 2); e <- d$Z[, 1:5] / mu[, 1:5] - 1
  w <- bl_weights(gam, a0, qq, d$mask)
  P <- premium(mu[, 6], w, e)
  sims[r] <- mean((d$Z[, 6] - P)^2)
  exs[r] <- mean(exact_mse(gam, a0, qq, mu[, 6]^(p - 2), mu[, 6], w, d$mask))
}
cat(sprintf("simulated MSE %.3f (MC se %.3f)  exact %.3f\n", mean(sims), sd(sims) / sqrt(40), mean(exs)))
stopifnot(abs(mean(sims) - mean(exs)) < 3 * sd(sims) / sqrt(40))
# identified set of gamma(T) (Proposition 2) and the PSD repair of the NP extension
rng <- gamma_T_range(c(1, 0.1, 0.9))
cat(sprintf("identified set for gamma(3) given (1, 0.1, 0.9): [%.4f, %.4f]\n", rng[1], rng[2]))
stopifnot(abs(rng[1] + 1 / 11) < 1e-10, abs(rng[2] - 0.2888889) < 1e-6)
ne <- np_extend(c(1, 99, 0.1, 0.9))                 # eta = (gamma0, a, gamma1, gamma2)
stopifnot(ne$repaired, abs(ne$gam[4] - rng[2]) < 1e-10,
          min(eigen(toeplitz(ne$gam))$values) > -1e-10)
lp <- logar1_params(0.5, 0.7); g <- gamma_logar1(0:5, lp[1], lp[2])
B <- solve(toeplitz(g[1:5])); mid <- -sum(B[5, 1:4] * g[2:5]) / B[5, 5]
stopifnot(abs(mean(gamma_T_range(g[1:5])) - mid) < 1e-10)
# Tweedie series density: total mass and mean
for (pp in c(1.2, 1.5)) {
  y <- seq(5e-4, 600, by = 1e-3)
  dd <- exp(ldtweedie(y, rep(12, length(y)), 10, pp))
  mass <- sum(dd) * 1e-3 + exp(ldtweedie(0, 12, 10, pp)); mn <- sum(y * dd) * 1e-3
  cat(sprintf("Tweedie density p=%.1f: mass %.4f, mean %.3f\n", pp, mass, mn))
  stopifnot(abs(mass - 1) < 1e-3, abs(mn - 12) < 1e-2)
}
cat("all tests passed\n")
