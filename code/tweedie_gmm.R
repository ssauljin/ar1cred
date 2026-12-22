# Tweedie evolutionary credibility with a second-order stationary latent process.
#
# Core library: data-generating process, stage-1 Tweedie quasi-likelihood GLM,
# stage-2 semi-parametric GMM / minimum-distance estimation of the latent
# autocovariance gamma(l) and the nugget constant a = phi * E[theta^p],
# Wald tests, and the credibility premium of Theorem 1 (direct solve) and
# Proposition 1 (Kalman recursion).
#
# Notation follows the manuscript:
#   mu_it = exp(x_it' beta)          GLM mean
#   e_it  = Z_it / mu_it - 1         standardized residual
#   q_it  = mu_it^(p-2)              so that Var(e_it | x) = gamma(0) + a q_it
#   eta   = (gamma(0), a, gamma(1), ..., gamma(T-1))   nonparametric moment vector
#
# Panels are stored as I x (T+1) matrices (column T+1 is the hold-out year);
# covariates as an I x (T+1) x d array; `mask` is an I x T logical matrix of
# observed training years.

# ----------------------------------------------------------------------------
# Data-generating process
# ----------------------------------------------------------------------------

logar1_params <- function(v, r1) {
  # theta-scale (Var theta, lag-1 correlation) -> log-scale (sigma_W^2, rho_W)
  s2w <- log1p(v)
  c(s2w = s2w, rhow = log1p(v * r1) / s2w)
}

gamma_logar1 <- function(l, s2w, rhow) expm1(s2w * rhow^l)

rtweedie <- function(mu, phi, p) {
  # compound Poisson-gamma draw with E Z = mu and Var Z = phi mu^p (1 < p < 2)
  lam <- mu^(2 - p) / (phi * (2 - p))
  shape <- (2 - p) / (p - 1)
  scale <- phi * (p - 1) * mu^(p - 1)
  n <- rpois(length(mu), lam)
  z <- numeric(length(mu))
  pos <- n > 0
  z[pos] <- rgamma(sum(pos), shape = n[pos] * shape, scale = scale[pos])
  dim(z) <- dim(mu)
  z
}

simulate_panel <- function(I = 2000, T = 5, beta = c(2.5, 0.5, -0.5), phi = 10,
                           p = 1.5, s2w = 0.5, rhow = 0.7, sd_b = 0.6, sd_u = 0.8,
                           s2u = 0, expo = NULL) {
  # x1_it = b_i + u_it (time-varying), x2_i ~ Bernoulli(0.5) (fixed);
  # log theta_it = U_i + W_it - (s2u + s2w)/2, where W is a stationary Gaussian
  # AR(1) with variance s2w and autocorrelation rhow, and U_i ~ N(0, s2u) is a
  # permanent component (s2u = 0 by default), so that E theta = 1.
  # rhow = 1 gives a static factor, rhow = 0 an independent one.
  # expo: optional I x (T+1) exposure matrix; then Z is the pure premium with
  # Var(Z | theta) = phi (mu theta)^p / expo.
  Tp <- T + 1
  x1 <- matrix(rnorm(I, 0, sd_b), I, Tp) + matrix(rnorm(I * Tp, 0, sd_u), I, Tp)
  x2 <- matrix(rbinom(I, 1, 0.5), I, Tp)
  X <- array(c(rep(1, I * Tp), x1, x2), dim = c(I, Tp, 3))
  mu <- exp(beta[1] + beta[2] * x1 + beta[3] * x2)
  W <- matrix(0, I, Tp)
  sd <- sqrt(s2w)
  W[, 1] <- rnorm(I, 0, sd)
  inn <- sqrt(max(1 - rhow^2, 0)) * sd
  for (t in 2:Tp) W[, t] <- rhow * W[, t - 1] + inn * rnorm(I)
  if (s2u > 0) W <- W + rnorm(I, 0, sqrt(s2u))
  theta <- exp(W - (s2w + s2u) / 2)
  if (is.null(expo)) expo <- matrix(1, I, Tp)
  Z <- rtweedie(mu * theta, phi / expo, p)
  list(X = X, mu = mu, theta = theta, Z = Z, mask = matrix(TRUE, I, T), T = T, expo = expo)
}

# ----------------------------------------------------------------------------
# Stage 1: Tweedie quasi-likelihood GLM under working independence
# ----------------------------------------------------------------------------

flatten_obs <- function(X, mask) {
  # stack the observed training years into an n x d design matrix
  T <- ncol(mask)
  d <- dim(X)[3]
  Xo <- sapply(seq_len(d), function(j) X[, 1:T, j][mask])
  matrix(Xo, ncol = d)
}

fit_glm <- function(X, Z, mask, p, maxit = 50, tol = 1e-10, expo = NULL) {
  # Fisher scoring for the log-link Tweedie quasi-score sum w x (Z - mu) mu^(1-p),
  # with prior weights w = exposure (1 by default)
  T <- ncol(mask)
  Xo <- flatten_obs(X, mask)
  Zo <- Z[, 1:T][mask]
  wo <- if (is.null(expo)) rep(1, length(Zo)) else expo[, 1:T][mask]
  beta <- c(log(sum(wo * Zo) / sum(wo)), rep(0, ncol(Xo) - 1))
  for (it in seq_len(maxit)) {
    mu <- drop(exp(Xo %*% beta))
    score <- crossprod(Xo, wo * (Zo - mu) * mu^(1 - p))
    info <- crossprod(Xo * (wo * mu^(2 - p)), Xo)
    step <- drop(solve(info, score))
    beta <- beta + step
    if (max(abs(step)) < tol) break
  }
  beta
}

lin_pred <- function(X, beta, cols) {
  # X[, cols, ] %*% beta for every policy-year, as an I x length(cols) matrix
  eta <- 0
  for (j in seq_along(beta)) eta <- eta + X[, cols, j] * beta[j]
  matrix(eta, nrow = dim(X)[1])
}

glm_score_parts <- function(X, Z, mask, beta, p, expo = NULL) {
  # per-policy quasi-score s_i (I x d) and the averaged expected Hessian S
  T <- ncol(mask)
  wo <- if (is.null(expo)) 1 else expo[, 1:T]
  mu <- exp(lin_pred(X, beta, 1:T))
  ZT <- Z[, 1:T]; ZT[!mask] <- 0
  r <- wo * (ZT - mu) * mu^(1 - p) * mask
  wt <- wo * mu^(2 - p) * mask
  d <- length(beta)
  s <- sapply(seq_len(d), function(j) rowSums(X[, 1:T, j] * r))
  S <- matrix(0, d, d)
  for (j in 1:d) for (k in 1:d) S[j, k] <- -sum(X[, 1:T, j] * X[, 1:T, k] * wt)
  list(s = matrix(s, ncol = d), S = S / dim(X)[1])
}

# ----------------------------------------------------------------------------
# Stage 2: moments and the nonparametric (exactly identified) estimator
# ----------------------------------------------------------------------------

moment_blocks <- function(e, q, mask, v_w, a_w, weighted = TRUE, q_w = q) {
  # Per-policy b_i and A_i such that m_i(eta) = b_i - A_i eta.
  # Ordering of eta: (gamma(0), a, gamma(1), ..., gamma(T-1)).
  # Weights: w_itl = 1/(s_it^2 s_i,t+l^2), omega_it = 1/s_it^4, s^2 = a q_w + v
  # (q_w is held fixed when differentiating with respect to beta).
  T <- ncol(e)
  K <- T + 1
  m <- mask * 1
  if (weighted) {
    s2 <- pmax(a_w * q_w + v_w, 1e-8)
    om <- m / s2^2
  } else {
    s2 <- matrix(1, nrow(q), ncol(q))
    om <- m
  }
  e2 <- e^2
  b <- matrix(0, nrow(e), K)
  A <- matrix(0, nrow(e), K)                 # diagonal entries for lag rows
  b[, 1] <- rowSums(om * e2)
  b[, 2] <- rowSums(om * q * e2)
  Ad <- cbind(rowSums(om), rowSums(om * q), rowSums(om * q * q))   # (11, 12, 22)
  for (l in 1:(T - 1)) {
    i1 <- 1:(T - l)
    i2 <- (1 + l):T
    w <- m[, i1, drop = FALSE] * m[, i2, drop = FALSE] /
      (s2[, i1, drop = FALSE] * s2[, i2, drop = FALSE])
    b[, 2 + l] <- rowSums(w * e[, i1, drop = FALSE] * e[, i2, drop = FALSE])
    A[, 2 + l] <- rowSums(w)
  }
  list(b = b, A = A, Ad = Ad)
}

abar <- function(blk) {
  K <- ncol(blk$A)
  M <- diag(colMeans(blk$A))
  a <- colMeans(blk$Ad)
  M[1:2, 1:2] <- matrix(c(a[1], a[2], a[2], a[3]), 2)
  M
}

contrib <- function(blk, eta) {
  m <- blk$b
  m[, 1] <- m[, 1] - blk$Ad[, 1] * eta[1] - blk$Ad[, 2] * eta[2]
  m[, 2] <- m[, 2] - blk$Ad[, 2] * eta[1] - blk$Ad[, 3] * eta[2]
  K <- ncol(m)
  m[, 3:K] <- m[, 3:K] - sweep(blk$A[, 3:K, drop = FALSE], 2, eta[3:K], "*")
  m
}

np_estimate <- function(X, Z, mask, beta, p, weighted = TRUE, n_iter = 3, stage1 = TRUE,
                        expo = NULL) {
  # Nonparametric moment estimator of eta with stage-1-corrected covariance.
  # Returns eta_hat, its covariance V (already divided by I) and helpers.
  T <- ncol(mask)
  I <- nrow(mask)
  mu <- exp(lin_pred(X, beta, 1:(T + 1)))
  muT <- mu[, 1:T, drop = FALSE]
  mu_next <- mu[, T + 1]
  ZT <- Z[, 1:T, drop = FALSE]
  ZT[!mask] <- 0
  e <- ifelse(mask, ZT / muT - 1, 0)
  ex <- if (is.null(expo)) 1 else expo[, 1:T]
  q <- muT^(p - 2) / ex                     # nugget scale a q_it (exposure-adjusted)
  v_w <- 1; a_w <- 1
  if (weighted) {
    # crude start: unweighted pass
    blk <- moment_blocks(e, q, mask, 0, 0, weighted = FALSE)
    eta <- solve(abar(blk), colMeans(blk$b))
    v_w <- max(eta[1], 0.02); a_w <- max(eta[2], 0.02)
  }
  for (it in seq_len(if (weighted) n_iter else 1)) {
    blk <- moment_blocks(e, q, mask, v_w, a_w, weighted)
    Abar <- abar(blk)
    eta <- solve(Abar, colMeans(blk$b))
    if (weighted) { v_w <- max(eta[1], 0.02); a_w <- max(eta[2], 0.02) }
  }
  m <- contrib(blk, eta)
  if (stage1) {
    # derivative of the averaged moment with respect to beta, weights held fixed
    d <- length(beta)
    G <- matrix(0, ncol(m), d)
    h <- 1e-5
    for (j in 1:d) {
      vals <- lapply(c(1, -1), function(sgn) {
        bb <- beta; bb[j] <- bb[j] + sgn * h
        mu_h <- exp(lin_pred(X, bb, 1:T))
        e_h <- ifelse(mask, ZT / mu_h - 1, 0)
        colMeans(contrib(moment_blocks(e_h, mu_h^(p - 2) / ex, mask, v_w, a_w, weighted, q_w = q), eta))
      })
      G[, j] <- (vals[[1]] - vals[[2]]) / (2 * h)
    }
    sc <- glm_score_parts(X, Z, mask, beta, p, expo)
    m <- m - sc$s %*% solve(sc$S, t(G))
  }
  m <- sweep(m, 2, colMeans(m))
  Omega <- crossprod(m) / I
  Ainv <- solve(Abar)
  V <- Ainv %*% Omega %*% t(Ainv) / I
  list(eta = eta, V = V, e = e, q = q, mu = muT, mu_next = mu_next, v_w = v_w, a_w = a_w,
       m = m, Abar = Abar, blk = blk)
}

# ----------------------------------------------------------------------------
# Parametric latent structures and minimum-distance (efficient GMM) fit
# ----------------------------------------------------------------------------

clip <- function(x, lo, hi) min(max(x, lo), hi)

# Each structure gives gamma(l; nat), the map from unconstrained u to natural
# parameters (nat = (..., a)), and a starting value read off eta_hat.
# Box on the unconstrained scale: log v (or log sigma_W^2) in [log 1e-4, log 100],
# logit rho in [-10, 10], log a in [log 1e-4, log 1e4]. Without a box, BFGS can
# drift to degenerate solutions (a -> 0, rho -> 1) where Q is flat.
LOWER3 <- c(log(1e-4), -10, log(1e-4))
UPPER3 <- c(log(100), 10, log(1e4))

S1 <- list(  # theta-scale AR(1): gamma(l) = v rho^l
  name = "S1", npar = 3, shift = 2, lower = LOWER3, upper = UPPER3,
  gam = function(l, n) n[1] * n[2]^l,
  to_nat = function(u) c(exp(u[1]), plogis(u[2]), exp(u[3])),
  start = function(eta) c(log(max(eta[1], 1e-3)),
                          qlogis(clip(eta[3] / max(eta[1], 1e-3), 0.05, 0.95)),
                          log(max(eta[2], 1e-3))))

S2 <- list(  # log-AR(1): gamma(l) = exp(s2w rhow^l) - 1
  name = "S2", npar = 3, shift = 2, lower = LOWER3, upper = UPPER3,
  gam = function(l, n) expm1(n[1] * n[2]^l),
  to_nat = function(u) c(exp(u[1]), plogis(u[2]), exp(u[3])),
  start = function(eta) c(log(log1p(max(eta[1], 1e-3))),
                          qlogis(clip(log1p(max(eta[3], 1e-4)) / log1p(max(eta[1], 1e-3)), 0.05, 0.95)),
                          log(max(eta[2], 1e-3))))

S3 <- list(  # exchangeable (static): gamma(l) = v
  name = "S3", npar = 2, lower = LOWER3[c(1, 3)], upper = UPPER3[c(1, 3)],
  gam = function(l, n) rep(n[1], length(l)),
  to_nat = function(u) c(exp(u[1]), exp(u[2])),
  start = function(eta) c(log(max(mean(eta[-(1:2)]), 1e-3)), log(max(eta[2], 1e-3))))

S1_lagonly <- function(a_fixed) list(  # S1 fitted to the lag moments only; a fixed
  # (a_fixed is the NP estimate, kept inside the same box as for the other structures)
  name = "S1lag", npar = 2, shift = 2, lower = LOWER3[1:2], upper = UPPER3[1:2],
  gam = S1$gam,
  to_nat = function(u) c(exp(u[1]), plogis(u[2]), min(max(a_fixed, 1e-4), 1e4)),
  start = function(eta) S1$start(eta)[1:2])

struct_eta <- function(S, nat, T) {
  g <- S$gam(0:(T - 1), nat)
  c(g[1], nat[length(nat)], g[-1])
}

num_jac <- function(f, x, h = 1e-6) {
  f0 <- f(x)
  J <- matrix(0, length(f0), length(x))
  for (j in seq_along(x)) {
    hj <- h * max(1, abs(x[j]))
    xp <- x; xm <- x
    xp[j] <- xp[j] + hj; xm[j] <- xm[j] - hj
    J[, j] <- (f(xp) - f(xm)) / (2 * hj)
  }
  J
}

md_fit <- function(S, eta_hat, V, idx = seq_along(eta_hat), u0 = NULL, shifts = c(0, 1, -1),
                   extra = NULL) {
  # Minimum-distance fit Q(psi) = (eta_hat - eta(psi))' V^{-1} (eta_hat - eta(psi)).
  # The moment conditions are linear in eta, so this is the efficient two-step
  # GMM estimator, and Q at the minimum is Hansen's J statistic.
  # idx selects a subset of eta (e.g. lags only); extra is a list of additional
  # starting values on the unconstrained scale (see static_starts).
  T <- length(eta_hat) - 1
  Vi <- solve(V[idx, idx, drop = FALSE])
  eh <- eta_hat[idx]
  Q <- function(u) {
    d <- eh - struct_eta(S, S$to_nat(u), T)[idx]
    val <- suppressWarnings(drop(t(d) %*% Vi %*% d))
    if (is.finite(val)) val else 1e300
  }
  if (is.null(u0)) u0 <- S$start(eta_hat)
  starts <- c(lapply(shifts, function(shift) {
    st <- u0
    if (!is.null(S$shift)) st[S$shift] <- st[S$shift] + shift
    st
  }), extra)
  best <- NULL
  for (st in starts) {
    st <- pmin(pmax(st, S$lower), S$upper)
    res <- optim(st, Q, method = "L-BFGS-B", lower = S$lower, upper = S$upper,
                 control = list(factr = 10, pgtol = 0, maxit = 1000))
    if (is.null(best) || res$value < best$value) best <- res
  }
  nat <- S$to_nat(best$par)
  free <- seq_len(S$npar)
  H <- num_jac(function(n) struct_eta(S, c(n, nat[-free]), T)[idx], nat[free])
  Vnat <- tryCatch(solve(t(H) %*% Vi %*% H), error = function(err) matrix(NA, S$npar, S$npar))
  df <- length(idx) - S$npar
  list(nat = nat, u = best$par, Vnat = Vnat, J = best$value, df = df,
       pJ = if (df > 0) pchisq(best$value, df, lower.tail = FALSE) else NA)
}

static_starts <- function(eta_hat, V) {
  # Starting values at the static edge (rho near 1) of S1, S2 and lag-only S1.
  # S3 is the limit of S1 and S2 as rho -> 1, so the minimized criterion of S1
  # and S2 cannot exceed that of S3. With a weak signal and gamma_hat(0) < 0 the
  # starting values read off eta_hat can end in the other corner (v -> 0) and
  # violate this; starting from the S3 fit as well rules it out.
  s3 <- md_fit(S3, eta_hat, V)$nat
  g <- eta_hat[-(1:2)]; w <- colSums(solve(V[-(1:2), -(1:2), drop = FALSE]))
  v_lag <- max(sum(w * g) / sum(w), 1e-4)     # GLS estimate of a common lag covariance
  list(S1 = c(log(s3[1]), 9, log(s3[2])), S2 = c(log(log1p(s3[1])), 9, log(s3[2])),
       S1lag = c(log(v_lag), 9))
}

wald_tests <- function(eta_hat, V) {
  # Wald tests on the NP estimates eta = (gamma(0), a, gamma(1), ..., gamma(T-1)):
  #   flat:   gamma(1) = ... = gamma(T-1)          (flat positive-lag covariances, T-2 df)
  #   static: gamma(0) = gamma(1) = ... = gamma(T-1) (full exchangeable S3, T-1 df)
  #   nodep:  gamma(1) = ... = gamma(T-1) = 0       (no serial covariance at the observed lags, T-1 df)
  K <- length(eta_hat); L <- K - 2
  wald <- function(R) {
    Rg <- R %*% eta_hat
    W <- drop(t(Rg) %*% solve(R %*% V %*% t(R), Rg))
    c(W = W, p = pchisq(W, nrow(R), lower.tail = FALSE))
  }
  R0 <- matrix(0, L, K); for (j in 1:L) R0[j, 2 + j] <- 1
  out <- list()
  w <- wald(R0); out$W_nodep <- w[["W"]]; out$p_nodep <- w[["p"]]
  idx <- c(1, 3:K)                         # gamma(0), gamma(1), ..., gamma(T-1)
  Rs <- matrix(0, L, K); for (j in 1:L) { Rs[j, idx[j]] <- 1; Rs[j, idx[j + 1]] <- -1 }
  w <- wald(Rs); out$W_static <- w[["W"]]; out$p_static <- w[["p"]]
  if (L >= 2) {
    w <- wald(Rs[-1, , drop = FALSE]); out$W_flat <- w[["W"]]; out$p_flat <- w[["p"]]
  }
  out
}

np_extend <- function(eta_hat) {
  # Nonparametric gamma(0..T): observed lags from eta_hat, gamma(T) by the
  # geometric tail rule, then projected onto the interval of values for which
  # the (T+1)-dimensional Toeplitz matrix is positive semidefinite (Proposition 2).
  # If the observed Toeplitz matrix itself is not positive definite, gamma(0)
  # (the least reliable estimate, driven by the squared residuals) is raised
  # until the minimum eigenvalue equals 5% of gamma(0).
  g <- c(eta_hat[1], eta_hat[-(1:2)])        # gamma(0..T-1)
  n <- length(g)
  repaired_base <- FALSE
  toep <- function(x) outer(seq_along(x), seq_along(x), function(s, t) x[abs(s - t) + 1])
  a <- min(max(eta_hat[2], 1e-4), 1e4)     # nugget kept in the same box as for S1-S3
  if (g[1] <= 0) return(list(gam = c(g * 0, 0), a = a, repaired = TRUE, base = TRUE, lo = 0, hi = 0))
  lmin <- min(eigen(toep(g), symmetric = TRUE, only.values = TRUE)$values)
  if (lmin <= 0) {
    # raising gamma(0) by delta raises every eigenvalue by delta
    delta <- (0.05 * g[1] - lmin) / 0.95
    g[1] <- g[1] + delta; repaired_base <- TRUE
  }
  tail <- if (n >= 3 && g[n - 1] > 0 && g[n] > 0) g[n] * min(g[n] / g[n - 1], 1) else
          if (n == 2 && g[2] > 0) g[2]^2 / g[1] else 0
  rng <- gamma_T_range(g)
  gT <- min(max(tail, rng[1]), rng[2])
  list(gam = c(g, gT), a = a, repaired = repaired_base || (gT != tail), base = repaired_base,
       lo = rng[1], hi = rng[2], tail = tail)
}

gamma_T_range <- function(g) {
  # Interval of gamma(T) such that Toeplitz(gamma(0..T)) is PSD, given
  # gamma(0..T-1) with Toeplitz(gamma(0..T-1)) positive definite:
  # gamma(0) - u' Gamma_T^{-1} u >= 0 with u = (gamma(1), ..., gamma(T)).
  n <- length(g)
  B <- solve(outer(1:n, 1:n, function(s, t) g[abs(s - t) + 1]))
  u1 <- g[-1]                                 # gamma(1..T-1)
  A2 <- B[n, n]; A1 <- sum(B[n, 1:(n - 1)] * u1); A0 <- drop(t(u1) %*% B[1:(n - 1), 1:(n - 1)] %*% u1) - g[1]
  disc <- max(A1^2 - A2 * A0, 0)
  c((-A1 - sqrt(disc)) / A2, (-A1 + sqrt(disc)) / A2)
}

# ----------------------------------------------------------------------------
# Unknown power parameter p and the policy-level bootstrap
# ----------------------------------------------------------------------------

diag3 <- function(est, p_mu_log) {
  # per-policy third diagonal moment sum_t omega (e^2 - gamma0 - a q) q log mu
  s2 <- pmax(est$a_w * est$q + est$v_w, 1e-8)
  om <- est$mask_num / s2^2
  r <- est$e^2 - est$eta[1] - est$eta[2] * est$q
  rowSums(om * r * est$q * p_mu_log)
}

estimate_p <- function(X, Z, mask, expo = NULL, grid = seq(1.05, 1.95, by = 0.05)) {
  # p solves the third diagonal moment E[sum_t omega (e^2 - gamma0 - a q) q log mu] = 0,
  # i.e. minimizes the 1-df J statistic of the diagonal block with the extra
  # instrument q log mu. Returns p and the criterion on the grid.
  crit <- function(p) {
    beta <- fit_glm(X, Z, mask, p, expo = expo)
    est <- np_estimate(X, Z, mask, beta, p, stage1 = FALSE, expo = expo)
    est$mask_num <- mask * 1
    m3 <- diag3(est, log(est$mu))
    nrow(mask) * mean(m3)^2 / var(m3)
  }
  cg <- vapply(grid, crit, numeric(1))
  k <- which.min(cg)
  lo <- grid[max(k - 1, 1)]; hi <- grid[min(k + 1, length(grid))]
  opt <- optimize(crit, c(lo, hi), tol = 1e-4)
  list(p = opt$minimum, J = opt$objective, grid = grid, crit = cg)
}

ldtweedie <- function(y, mu, phi, p, jcap = 5000) {
  # Tweedie log density for 1 < p < 2 by the series of Dunn and Smyth (2005);
  # phi may be a vector (phi / exposure).
  n <- length(y); phi <- rep_len(phi, n)
  out <- -mu^(2 - p) / (phi * (2 - p))            # log P(Y = 0)
  pos <- y > 0
  if (!any(pos)) return(out)
  y1 <- y[pos]; m1 <- mu[pos]; f1 <- phi[pos]
  al <- (2 - p) / (1 - p)
  logz <- -al * log(y1) + al * log(p - 1) - (1 - al) * log(f1) - log(2 - p)
  jm <- pmax(1, round(y1^(2 - p) / (f1 * (2 - p))))
  J <- min(max(jm) * 2 + 60, jcap)
  half <- 10 * ceiling(sqrt(jm)) + 30
  lo <- pmax(1, jm - half)
  w <- max(pmin(J, jm + half) - lo) + 1
  jj <- outer(lo, 0:(w - 1), "+")                  # window of series terms per observation
  lw <- jj * logz - lgamma(jj + 1) - lgamma(-jj * al)
  lw[jj > J] <- -Inf
  mx <- apply(lw, 1, max)
  logW <- mx + log(rowSums(exp(lw - mx)))
  out[pos] <- -log(y1) + logW + (y1 * m1^(1 - p) / (1 - p) - m1^(2 - p) / (2 - p)) / f1
  out
}

profile_p <- function(X, Z, mask, expo = NULL, grid = seq(1.1, 1.9, by = 0.1)) {
  # Marginal Tweedie profile likelihood for p (working independence, latent
  # factor ignored). Because Var(Z) = a mu^p + v mu^2, the estimate is biased
  # toward 2 when v > 0. For each p: beta by the quasi-score, phi by ML.
  T <- ncol(mask)
  Zo <- Z[, 1:T][mask]
  wo <- if (is.null(expo)) rep(1, length(Zo)) else expo[, 1:T][mask]
  ll <- function(p) {
    beta <- fit_glm(X, Z, mask, p, expo = expo)
    mu <- exp(lin_pred(X, beta, 1:T))[mask]
    f <- function(lphi) -sum(ldtweedie(Zo, mu, exp(lphi) / wo, p))
    phi0 <- sum(wo * (Zo - mu)^2 / mu^p) / length(Zo)
    -optimize(f, log(phi0) + c(-3, 3))$objective
  }
  lg <- vapply(grid, ll, numeric(1))
  k <- which.max(lg)
  if (k == 1 || k == length(grid)) return(list(p = grid[k], grid = grid, ll = lg))
  opt <- optimize(function(p) -ll(p), grid[c(k - 1, k + 1)], tol = 1e-3)
  list(p = opt$minimum, grid = grid, ll = lg)
}

stacked_V <- function(X, Z, mask, beta, p, est, expo = NULL, estimate_p = TRUE, h = 1e-5) {
  # Sandwich covariance of eta_hat from the stacked just-identified system
  #   psi_i = (GLM quasi-score; diagonal moments with instruments (1, q[, q log mu]); lag moments)
  # in theta = (beta, eta[, p]), with the precision weights held fixed. With
  # estimate_p = TRUE the uncertainty of p_hat propagates into V.
  T <- ncol(mask); I <- nrow(mask); d <- length(beta); K <- T + 1
  ex <- if (is.null(expo)) 1 else expo[, 1:T]
  ZT <- Z[, 1:T, drop = FALSE]; ZT[!mask] <- 0
  q_w <- est$q; v_w <- est$v_w; a_w <- est$a_w
  s2 <- pmax(a_w * q_w + v_w, 1e-8); om <- mask / s2^2
  psi <- function(th) {
    b <- th[1:d]; eta <- th[d + 1:K]; pp <- if (estimate_p) th[d + K + 1] else p
    sc <- glm_score_parts(X, Z, mask, b, pp, expo)$s
    mu <- exp(lin_pred(X, b, 1:T))
    e <- ifelse(mask, ZT / mu - 1, 0)
    q <- mu^(pp - 2) / ex
    m <- contrib(moment_blocks(e, q, mask, v_w, a_w, TRUE, q_w = q_w), eta)
    out <- cbind(sc, m)
    if (estimate_p) out <- cbind(out, rowSums(om * (e^2 - eta[1] - eta[2] * q) * q * log(mu)))
    out
  }
  th0 <- c(beta, est$eta, if (estimate_p) p)
  P0 <- psi(th0)
  H <- matrix(0, ncol(P0), length(th0))
  for (j in seq_along(th0)) {
    hj <- h * max(1, abs(th0[j]))
    tp <- th0; tm <- th0; tp[j] <- tp[j] + hj; tm[j] <- tm[j] - hj
    H[, j] <- (colMeans(psi(tp)) - colMeans(psi(tm))) / (2 * hj)
  }
  P0 <- sweep(P0, 2, colMeans(P0))
  Hi <- solve(H)
  Vfull <- Hi %*% (crossprod(P0) / I) %*% t(Hi) / I
  list(V = Vfull[d + 1:K, d + 1:K], Vfull = Vfull, se_p = if (estimate_p) sqrt(Vfull[d + K + 1, d + K + 1]))
}

boot_md <- function(est, S, fit, B = 399, transform = function(n) n, extra = NULL) {
  # Policy-level bootstrap of the minimum-distance fit. Each draw resamples
  # policyholders, recomputes eta* from the resampled (stage-1-corrected)
  # contributions, and refits the structure (V held fixed), starting from the
  # original fit and from the values in extra (see static_starts).
  I <- nrow(est$m)
  draws <- matrix(NA, B, length(transform(fit$nat)))
  for (b in 1:B) {
    id <- sample.int(I, I, replace = TRUE)
    Ab <- abar(list(A = est$blk$A[id, , drop = FALSE], Ad = est$blk$Ad[id, , drop = FALSE]))
    eb <- est$eta + tryCatch(solve(Ab, colMeans(est$m[id, , drop = FALSE])), error = function(e) NA)
    if (anyNA(eb)) next
    fb <- md_fit(S, eb, est$V, u0 = fit$u, shifts = 0, extra = extra)
    draws[b, ] <- transform(fb$nat)
  }
  draws
}

# ----------------------------------------------------------------------------
# Premiums
# ----------------------------------------------------------------------------

BIG <- 1e10

batch_solve <- function(M, c) {
  # Solve M[i, , ] w_i = c_i for every i by vectorized Gaussian elimination
  # (M is I x T x T symmetric positive definite, c is I x T).
  T <- dim(M)[2]
  for (k in 1:T) {
    piv <- M[, k, k]
    if (k < T) for (r in (k + 1):T) {
      f <- M[, r, k] / piv
      M[, r, k:T] <- M[, r, k:T] - f * M[, k, k:T]
      c[, r] <- c[, r] - f * c[, k]
    }
  }
  w <- matrix(0, nrow(c), T)
  for (k in T:1) {
    s <- c[, k]
    if (k < T) for (j in (k + 1):T) s <- s - M[, k, j] * w[, j]
    w[, k] <- s / M[, k, k]
  }
  w
}

bl_weights <- function(gam, a, q, mask) {
  # Theorem 1 weights w = (Gamma_T + D_T)^{-1} c_T for every policy.
  # gam = gamma(0..T); unobserved years get an (effectively) infinite nugget.
  I <- nrow(q); T <- ncol(q)
  G <- outer(1:T, 1:T, function(s, t) gam[abs(s - t) + 1])
  d <- ifelse(mask, a * q, BIG)
  M <- array(rep(G, each = I), dim = c(I, T, T))
  for (t in 1:T) M[, t, t] <- M[, t, t] + d[, t]
  cc <- gam[T - (1:T) + 2]                  # (gamma(T), ..., gamma(1))
  w <- batch_solve(M, matrix(cc, I, T, byrow = TRUE))
  ifelse(mask, w, 0)
}

exch_weights <- function(v, a, q, mask) {
  # Corollary 1(ii) (exchangeable) weights via Sherman-Morrison
  r <- ifelse(mask, v / (a * q), 0)
  r / (1 + rowSums(r))
}

kalman_weights <- function(v, rho, a, q, mask) {
  # Proposition 1: updating-type recursion for the theta-scale AR(1) structure.
  # Returns the implied weights (by propagating unit vectors) and the gains.
  I <- nrow(q); T <- ncol(q)
  xhat <- matrix(0, I, T)
  P <- rep(v, I)
  K <- matrix(0, I, T)
  for (t in 1:T) {
    Kt <- ifelse(mask[, t], P / (P + a * q[, t]), 0)
    K[, t] <- Kt
    xhat <- (1 - Kt) * xhat
    xhat[, t] <- xhat[, t] + Kt
    xhat <- rho * xhat
    P <- rho^2 * (1 - Kt) * P + (1 - rho^2) * v
  }
  list(w = xhat, K = K)
}

premium <- function(mu_next, w, e) mu_next * (1 + rowSums(w * e))

tweedie_deviance <- function(y, m, p) {
  m <- pmax(m, 1e-10)
  2 * (y^(2 - p) / ((1 - p) * (2 - p)) - y * m^(1 - p) / (1 - p) + m^(2 - p) / (2 - p))
}

# ----------------------------------------------------------------------------
# Exact population MSE of linear predictors (unit test of the simulation)
# ----------------------------------------------------------------------------

exact_mse <- function(gam, a, q, q_next, mu_next, w, mask) {
  # E[(Z_{T+1} - P)^2 | x] for P = mu_{T+1}(1 + w'e), true moments (gam, a)
  T <- ncol(q)
  G <- outer(1:T, 1:T, function(s, t) gam[abs(s - t) + 1])
  d <- ifelse(mask, a * q, 0)
  cc <- gam[T - (1:T) + 2]
  quad <- rowSums((w %*% G) * w) + rowSums(w^2 * d)
  mu_next^2 * (gam[1] + a * q_next - 2 * drop(w %*% cc) + quad)
}

best_exchangeable <- function(gam, a, q, q_next, mu_next, mask) {
  # oracle-parameter best exchangeable (static) predictor: optimize the static v
  obj <- function(lv) mean(exact_mse(gam, a, q, q_next, mu_next,
                                     exch_weights(exp(lv), a, q, mask), mask))
  res <- optimize(obj, c(log(1e-4), log(50)), tol = 1e-6)
  list(v = exp(res$minimum), mse = res$objective)
}
