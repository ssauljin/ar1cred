# Simulation study (Studies A and B) for main_ver3.tex.
#
# Usage (from the code/ directory):
#   Rscript sim.R [reps] [cores]      # default 500 replications, 4 cores
# Writes one .rds file per design cell into ../results/.

source("tweedie_gmm.R")
library(parallel)

OUT <- file.path("..", "results")
BETA <- c(2.5, 0.5, -0.5)

make_cell <- function(name, v = 0.5, r1 = 0.7, I = 2000, T = 5, phi = 10, p = 1.5,
                      beta = BETA) {
  list(name = name, v = v, r1 = r1, I = I, T = T, phi = phi, p = p, beta = beta)
}

all_cells <- function() {
  cells <- list()
  for (v in c(0.1, 0.25, 0.5, 1, 2)) for (r1 in c(0.3, 0.5, 0.7, 0.9))
    cells[[length(cells) + 1]] <- make_cell(sprintf("grid_v%g_r%g", v, r1), v = v, r1 = r1)
  # more heterogeneous GLM means (last row of the estimator-variant table)
  cells[[length(cells) + 1]] <- make_cell("hetero", beta = c(2.0, 1.5, -0.5))
  cells
}

truth <- function(cell) {
  lp <- logar1_params(cell$v, cell$r1)
  gam <- gamma_logar1(0:cell$T, lp[["s2w"]], lp[["rhow"]])
  a <- cell$phi * exp(lp[["s2w"]] * cell$p * (cell$p - 1) / 2)
  list(s2w = lp[["s2w"]], rhow = lp[["rhow"]], gam = gam, a = a)
}

v_and_r1 <- function(name, nat) {
  if (name == "S1") return(c(nat[1], nat[2]))
  if (name == "S2") return(c(expm1(nat[1]), expm1(nat[1] * nat[2]) / expm1(nat[1])))
  c(nat[1], 1)
}

ci_cover <- function(f, name, v0, r10) {
  # Wald intervals (log scale for v, natural scale for r(1)) by the delta method
  g <- function(n) { vr <- v_and_r1(name, n); c(log(vr[1]), vr[2]) }
  J <- num_jac(g, f$nat)
  se <- sqrt(pmax(diag(J %*% f$Vnat %*% t(J)), 0))
  est <- g(f$nat)
  c(cov_v = abs(est[1] - log(v0)) <= 1.96 * se[1], cov_r1 = abs(est[2] - r10) <= 1.96 * se[2])
}

one_rep <- function(cell, seed) {
  set.seed(seed)
  T <- cell$T; p <- cell$p
  tr <- truth(cell)
  r10 <- tr$gam[2] / tr$gam[1]
  d <- simulate_panel(I = cell$I, T = T, beta = cell$beta, phi = cell$phi, p = p,
                      s2w = tr$s2w, rhow = tr$rhow)
  X <- d$X; Z <- d$Z; mask <- d$mask
  out <- list(zero_share = mean(Z[, 1:T][mask] == 0))

  mu_true <- d$mu
  target <- mu_true[, T + 1] * d$theta[, T + 1]
  Znext <- Z[, T + 1]
  e_true <- ifelse(mask, Z[, 1:T] / mu_true[, 1:T] - 1, 0)
  q_true <- mu_true[, 1:T]^(p - 2)

  record <- function(tag, P) {
    out[[paste0("pe_", tag)]] <<- mean((P - target)^2)
    out[[paste0("mse_", tag)]] <<- mean((Znext - P)^2)
    out[[paste0("dev_", tag)]] <<- mean(tweedie_deviance(Znext, pmax(P, 1e-6 * mu_true[, T + 1]), p))
    out[[paste0("nonpos_", tag)]] <<- sum(P <= 0)
  }

  # oracle predictors (true beta, true moments)
  record("oracle_param", premium(mu_true[, T + 1], bl_weights(tr$gam, tr$a, q_true, mask), e_true))
  be <- best_exchangeable(tr$gam, tr$a, q_true, mu_true[, T + 1]^(p - 2), mu_true[, T + 1], mask)
  record("oracle_exch", premium(mu_true[, T + 1], exch_weights(be$v, tr$a, q_true, mask), e_true))

  beta <- fit_glm(X, Z, mask, p)
  est <- np_estimate(X, Z, mask, beta, p)
  eta <- est$eta; V <- est$V
  e <- est$e; q <- est$q; mu_next <- est$mu_next
  record("naive", mu_next)

  # nonparametric gamma with a geometric tail for gamma(T)
  g <- c(eta[1], eta[-(1:2)])
  n <- length(g)
  tail <- if (g[n - 1] > 0 && g[n] > 0) g[n] * min(g[n] / g[n - 1], 1) else 0
  record("NP", premium(mu_next, bl_weights(c(g, tail), eta[2], q, mask), e))
  out$np_v <- eta[1]; out$np_a <- eta[2]; out$np_g1 <- eta[3]
  out$np_cov_g1 <- abs(eta[3] - tr$gam[2]) <= 1.96 * sqrt(V[3, 3])
  wt <- wald_tests(eta, V)
  out$p_static <- wt$p_static; out$p_nodep <- wt$p_nodep

  for (S in list(S1, S2, S3)) {
    f <- md_fit(S, eta, V)
    a <- f$nat[length(f$nat)]
    w <- switch(S$name,
                S1 = kalman_weights(f$nat[1], f$nat[2], a, q, mask)$w,
                S2 = bl_weights(S$gam(0:T, f$nat), a, q, mask),
                S3 = exch_weights(f$nat[1], a, q, mask))
    record(if (S$name == "S3") "static" else S$name, premium(mu_next, w, e))
    vr <- v_and_r1(S$name, f$nat)
    out[[paste0(S$name, "_v")]] <- vr[1]
    out[[paste0(S$name, "_r1")]] <- vr[2]
    out[[paste0(S$name, "_pJ")]] <- f$pJ
    if (S$name != "S3") {
      cv <- ci_cover(f, S$name, tr$gam[1], r10)
      out[[paste0(S$name, "_cov_v")]] <- cv[["cov_v"]]
      out[[paste0(S$name, "_cov_r1")]] <- cv[["cov_r1"]]
      out[[paste0(S$name, "_boundary")]] <- (f$nat[2] > 0.99) || (vr[1] < 1e-3)
    }
  }

  # lag-only variant: (v, rho) from the lag moments, a from the NP diagonal block
  f <- md_fit(S1, eta, V, idx = 2:length(eta))
  record("S1lag", premium(mu_next, kalman_weights(f$nat[1], f$nat[2], f$nat[3], q, mask)$w, e))
  out$S1lag_v <- f$nat[1]; out$S1lag_r1 <- f$nat[2]
  # equal-weight (unweighted) moments
  est_u <- np_estimate(X, Z, mask, beta, p, weighted = FALSE)
  f <- md_fit(S1, est_u$eta, est_u$V)
  record("S1unw", premium(mu_next, kalman_weights(f$nat[1], f$nat[2], f$nat[3], q, mask)$w, e))
  out$S1unw_v <- f$nat[1]; out$S1unw_r1 <- f$nat[2]
  unlist(out)
}

exact_cell <- function(cell, n = 2e6, seed = 12345) {
  # exact population quantities, integrating over the covariate distribution
  set.seed(seed)
  T <- cell$T; p <- cell$p
  tr <- truth(cell)
  d <- simulate_panel(I = n, T = T, beta = cell$beta, phi = cell$phi, p = p,
                      s2w = tr$s2w, rhow = tr$rhow)
  mu <- d$mu; mask <- d$mask
  q <- mu[, 1:T]^(p - 2); qn <- mu[, T + 1]^(p - 2); mn <- mu[, T + 1]
  noise <- mean(mn^2 * tr$a * qn)
  res <- list(
    mse_naive = mean(exact_mse(tr$gam, tr$a, q, qn, mn, matrix(0, n, T), mask)),
    mse_oracle_param = mean(exact_mse(tr$gam, tr$a, q, qn, mn, bl_weights(tr$gam, tr$a, q, mask), mask)),
    mse_oracle_exch = best_exchangeable(tr$gam, tr$a, q, qn, mn, mask)$mse,
    noise = noise, gamma = tr$gam, a = tr$a)
  res
}

run_cells <- function(cells, reps, cores) {
  dir.create(OUT, showWarnings = FALSE)
  for (k in seq_along(cells)) {
    cell <- cells[[k]]
    t0 <- Sys.time()
    seeds <- 100000L * k + seq_len(reps)
    res <- mclapply(seeds, function(s) one_rep(cell, s), mc.cores = cores)
    bad <- vapply(res, function(r) inherits(r, "try-error") || is.null(r), logical(1))
    if (any(bad)) stop("replication failed in ", cell$name, ": ", res[[which(bad)[1]]])
    reps_df <- as.data.frame(do.call(rbind, res))
    saveRDS(list(cell = cell, reps = reps_df, exact = exact_cell(cell)),
            file.path(OUT, paste0(cell$name, ".rds")))
    cat(sprintf("%-16s %4d reps  %.0fs\n", cell$name, reps,
                as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  }
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  reps <- if (length(args) >= 1) as.integer(args[1]) else 500L
  cores <- if (length(args) >= 2) as.integer(args[2]) else 4L
  cells <- all_cells()
  if (length(args) >= 3) cells <- Filter(function(c) c$name %in% strsplit(args[3], ",")[[1]], cells)
  run_cells(cells, reps, cores)
}
