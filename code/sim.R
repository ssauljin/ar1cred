# Simulation study for main.tex: the (v, r(1)) grid (Studies A and B), null
# designs for size, non-AR(1) dependence, sample size / history / power
# parameter sensitivity, unknown p, and operational departures (Study C).
#
# Usage (from the code/ directory):
#   Rscript sim.R [reps] [cores]      # default 500 replications, 4 cores
# Writes one .rds file per design cell into ../results/.

source("tweedie_gmm.R")
library(parallel)

OUT <- file.path("..", "results")
BETA <- c(2.5, 0.5, -0.5)

make_cell <- function(name, v = 0.5, r1 = 0.7, I = 2000, T = 5, phi = 10, p = 1.5,
                      beta = BETA, latent = NULL, entry = FALSE, expo = FALSE, lapse = FALSE,
                      pvar = FALSE, boot = FALSE) {
  # latent = list(s2u, s2w, rhow) overrides the log-normal AR(1) given by (v, r1)
  list(name = name, v = v, r1 = r1, I = I, T = T, phi = phi, p = p, beta = beta,
       latent = latent, entry = entry, expo = expo, lapse = lapse, pvar = pvar, boot = boot)
}

lat <- function(s2u, s2w, rhow) list(s2u = s2u, s2w = s2w, rhow = rhow)

all_cells <- function() {
  cells <- list()
  add <- function(...) cells[[length(cells) + 1]] <<- make_cell(...)
  for (v in c(0.1, 0.25, 0.5, 1, 2)) for (r1 in c(0.3, 0.5, 0.7, 0.9))
    add(sprintf("grid_v%g_r%g", v, r1), v = v, r1 = r1, boot = TRUE)
  # more heterogeneous GLM means (last row of the estimator-variant table)
  add("hetero", beta = c(2.0, 1.5, -0.5))
  # null designs: static (rho_W = 1) and serially independent (rho_W = 0) latent risk
  for (v in c(0.1, 0.5, 2)) add(sprintf("static_v%g", v), v = v, r1 = 1,
                                latent = lat(0, log1p(v), 1))
  for (v in c(0.1, 0.5, 2)) add(sprintf("iid_v%g", v), v = v, r1 = 0,
                                latent = lat(0, log1p(v), 0))
  # dependence outside the AR(1) family (v = 0.5)
  add("pt", v = 0.5, latent = lat(log(1.25), log(1.5 / 1.25), 0))          # permanent + transitory
  add("pa", v = 0.5, latent = lat(log(1.2), log(1.5 / 1.2), 0.5))           # permanent + AR(1)
  # sample size, history length and power parameter (central cell otherwise)
  for (I in c(500, 1000, 5000)) add(sprintf("I%d", I), I = I)
  for (T in c(3, 8)) add(sprintf("T%d", T), T = T)
  for (p in c(1.2, 1.8)) add(sprintf("p%g", p), p = p, pvar = TRUE)
  add("p1.5", pvar = TRUE)
  # operational departures
  add("unbal", entry = TRUE, expo = TRUE)            # late entry and exposure
  add("lapse", lapse = TRUE)                         # claim-dependent lapse (informative)
  for (k in seq_along(cells)) cells[[k]]$id <- k    # fixes the seeds of each cell
  cells
}

truth <- function(cell) {
  L <- if (is.null(cell$latent)) {
    lp <- logar1_params(cell$v, cell$r1); lat(0, lp[["s2w"]], lp[["rhow"]])
  } else cell$latent
  gam <- expm1(L$s2u + L$s2w * L$rhow^(0:cell$T))
  a <- cell$phi * exp((L$s2u + L$s2w) * cell$p * (cell$p - 1) / 2)
  c(L, list(gam = gam, a = a))
}

simulate_cell <- function(cell, I) {
  T <- cell$T
  tr <- truth(cell)
  expo <- if (cell$expo) matrix(runif(I * (T + 1), 0.25, 1), I, T + 1) else NULL
  d <- simulate_panel(I = I, T = T, beta = cell$beta, phi = cell$phi, p = cell$p,
                      s2w = tr$s2w, rhow = tr$rhow, s2u = tr$s2u, expo = expo)
  d$active <- rep(TRUE, I)                       # observed in the hold-out year
  if (cell$entry) {                              # entry year uniform on 1..T
    E <- sample.int(T, I, replace = TRUE)
    d$mask <- outer(E, 1:T, "<=")
  }
  if (cell$lapse) {                              # lapse after year t: 5% + 15% if a claim
    alive <- rep(TRUE, I)
    m <- matrix(FALSE, I, T)
    for (t in 1:T) {
      m[, t] <- alive
      alive <- alive & (runif(I) > 0.05 + 0.15 * (d$Z[, t] > 0))
    }
    d$mask <- m; d$active <- alive
  }
  d$Z[, 1:T][!d$mask] <- 0
  d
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
  d <- simulate_cell(cell, cell$I)
  X <- d$X; Z <- d$Z; mask <- d$mask; expo <- d$expo
  if (!cell$expo) expo <- NULL
  ex <- if (is.null(expo)) matrix(1, cell$I, T + 1) else expo
  out <- list(zero_share = mean(Z[, 1:T][mask] == 0))

  act <- d$active                                # hold-out evaluated for active policies
  mu_true <- d$mu
  target <- (mu_true[, T + 1] * d$theta[, T + 1])[act]
  Znext <- Z[act, T + 1]
  e_true <- ifelse(mask, Z[, 1:T] / mu_true[, 1:T] - 1, 0)
  q_true <- mu_true[, 1:T]^(p - 2) / ex[, 1:T]

  record <- function(tag, P) {
    P <- P[act]
    out[[paste0("pe_", tag)]] <<- mean((P - target)^2)
    out[[paste0("mse_", tag)]] <<- mean((Znext - P)^2)
    out[[paste0("dev_", tag)]] <<- mean(ex[act, T + 1] *
      tweedie_deviance(Znext, pmax(P, 1e-6 * mu_true[act, T + 1]), p))
    out[[paste0("nonpos_", tag)]] <<- sum(P <= 0)
  }

  # oracle predictors (true beta, true moments)
  record("oracle_param", premium(mu_true[, T + 1], bl_weights(tr$gam, tr$a, q_true, mask), e_true))
  be <- best_exchangeable(tr$gam, tr$a, q_true, mu_true[, T + 1]^(p - 2) / ex[, T + 1],
                          mu_true[, T + 1], mask)
  record("oracle_exch", premium(mu_true[, T + 1], exch_weights(be$v, tr$a, q_true, mask), e_true))

  beta <- fit_glm(X, Z, mask, p, expo = expo)
  est <- np_estimate(X, Z, mask, beta, p, expo = expo)
  eta <- est$eta; V <- est$V
  e <- est$e; q <- est$q; mu_next <- est$mu_next
  record("naive", mu_next)

  # nonparametric gamma with the geometric tail for gamma(T), projected onto the
  # positive-semidefinite range (Proposition 3)
  ne <- np_extend(eta)
  record("NP", premium(mu_next, bl_weights(ne$gam, ne$a, q, mask), e))
  out$np_repair <- ne$repaired; out$np_repair_base <- ne$base
  out$np_v <- eta[1]; out$np_a <- eta[2]; out$np_g1 <- eta[3]
  out$np_cov_g1 <- abs(eta[3] - tr$gam[2]) <= 1.96 * sqrt(V[3, 3])
  wt <- wald_tests(eta, V)
  out$p_static <- wt$p_static; out$p_nodep <- wt$p_nodep
  out$p_flat <- if (is.null(wt$p_flat)) NA else wt$p_flat
  # premium bounds from the identified set of gamma(T) (true gamma(0..T-1))
  rng <- tryCatch(gamma_T_range(tr$gam[1:T]), error = function(err) c(NA, NA))
  out$gT_lo <- rng[1]; out$gT_hi <- rng[2]

  st <- static_starts(eta, V)                    # S3 is nested in S1 and S2 at rho = 1
  fits <- list()
  for (S in list(S1, S2, S3)) {
    f <- md_fit(S, eta, V, extra = if (S$name != "S3") list(st[[S$name]]))
    fits[[S$name]] <- f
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

  # policy-level bootstrap percentile intervals (S2, log v and r(1))
  if (cell$boot) {
    trf <- function(n) { vr <- v_and_r1("S2", n); c(log(vr[1]), vr[2]) }
    bd <- boot_md(est, S2, fits$S2, B = 299, transform = trf, extra = list(st$S2))
    ci <- apply(bd, 2, quantile, c(0.025, 0.975), na.rm = TRUE)
    out$S2_bcov_v <- ci[1, 1] <= log(tr$gam[1]) && log(tr$gam[1]) <= ci[2, 1]
    out$S2_bcov_r1 <- ci[1, 2] <= r10 && r10 <= ci[2, 2]
  }

  # lag-only variant: (v, rho) from the lag moments alone, a from the NP diagonal block
  f <- md_fit(S1_lagonly(eta[2]), eta, V, idx = 3:length(eta), extra = list(st$S1lag))
  record("S1lag", premium(mu_next, kalman_weights(f$nat[1], f$nat[2], f$nat[3], q, mask)$w, e))
  out$S1lag_v <- f$nat[1]; out$S1lag_r1 <- f$nat[2]
  # equal-weight (unweighted) moments
  est_u <- np_estimate(X, Z, mask, beta, p, weighted = FALSE, expo = expo)
  f <- md_fit(S1, est_u$eta, est_u$V, extra = list(static_starts(est_u$eta, est_u$V)$S1))
  record("S1unw", premium(mu_next, kalman_weights(f$nat[1], f$nat[2], f$nat[3], q, mask)$w, e))
  out$S1unw_v <- f$nat[1]; out$S1unw_r1 <- f$nat[2]

  # unknown p: misspecified working values, profile-likelihood and moment estimates
  if (cell$pvar) {
    s1_at <- function(pw, tag) {
      b <- fit_glm(X, Z, mask, pw, expo = expo)
      es <- np_estimate(X, Z, mask, b, pw, expo = expo)
      f <- md_fit(S1, es$eta, es$V, extra = list(static_starts(es$eta, es$V)$S1))
      record(tag, premium(es$mu_next, kalman_weights(f$nat[1], f$nat[2], f$nat[3], es$q, mask)$w, es$e))
      out[[paste0(tag, "_v")]] <<- f$nat[1]; out[[paste0(tag, "_r1")]] <<- f$nat[2]
    }
    s1_at(p - 0.2, "S1pm"); s1_at(min(p + 0.2, 1.95), "S1pp")   # p = 2 is outside the model
    pp <- profile_p(X, Z, mask, expo)$p
    out$p_prof <- pp
    s1_at(pp, "S1pprof")
    out$p_mom <- estimate_p(X, Z, mask, expo)$p
  }
  unlist(out)
}

exact_cell <- function(cell, n = 2e6, seed = 12345) {
  # exact population quantities, integrating over the covariate distribution
  # (not defined under informative lapse)
  if (cell$lapse) return(NULL)
  set.seed(seed)
  T <- cell$T; p <- cell$p
  tr <- truth(cell)
  d <- simulate_cell(cell, n)
  ex <- if (cell$expo) d$expo else matrix(1, n, T + 1)
  mu <- d$mu; mask <- d$mask
  q <- mu[, 1:T]^(p - 2) / ex[, 1:T]; qn <- mu[, T + 1]^(p - 2) / ex[, T + 1]; mn <- mu[, T + 1]
  noise <- mean(mn^2 * tr$a * qn)
  list(
    mse_naive = mean(exact_mse(tr$gam, tr$a, q, qn, mn, matrix(0, n, T), mask)),
    mse_oracle_param = mean(exact_mse(tr$gam, tr$a, q, qn, mn, bl_weights(tr$gam, tr$a, q, mask), mask)),
    mse_oracle_exch = best_exchangeable(tr$gam, tr$a, q, qn, mn, mask)$mse,
    noise = noise, gamma = tr$gam, a = tr$a)
}

run_cells <- function(cells, reps, cores) {
  dir.create(OUT, showWarnings = FALSE)
  for (k in seq_along(cells)) {
    cell <- cells[[k]]
    t0 <- Sys.time()
    seeds <- 100000L * cell$id + seq_len(reps)
    res <- mclapply(seeds, function(s) one_rep(cell, s), mc.cores = cores)
    bad <- vapply(res, function(r) inherits(r, "try-error") || is.null(r), logical(1))
    if (any(bad)) stop("replication failed in ", cell$name, ": ", res[[which(bad)[1]]])
    reps_df <- as.data.frame(do.call(rbind, res))
    saveRDS(list(cell = cell, reps = reps_df, exact = exact_cell(cell, n = if (cell$T > 5) 1e6 else 2e6)),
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
