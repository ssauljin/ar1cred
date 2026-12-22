# Empirical illustration: Wisconsin Local Government Property Insurance Fund
# (building and contents claims, 2006-2010). Training years 2006-2009 (T = 4),
# validation year 2010.
#
# Data: PropertyFundInsample.csv from the open textbook "Loss Data Analytics"
# (https://github.com/OpenActTexts/Loss-Data-Analytics, Data/), stored in ../data.
#
# Usage (from the code/ directory):  Rscript lgpif.R [B]   (B bootstrap draws, default 200)
# Writes ../results/lgpif.rds (tables are produced by make_tables.R).

source("tweedie_gmm.R")
args <- commandArgs(trailingOnly = TRUE)
B <- if (length(args) >= 1) as.integer(args[1]) else 200L
set.seed(2026)

raw <- read.csv(file.path("..", "data", "PropertyFundInsample.csv"))
years <- 2006:2010; T <- 4
covs <- c("LnCoverage", "lnDeduct", "TypeCity", "TypeCounty", "TypeMisc", "TypeSchool",
          "TypeTown", "AC05", "AC10", "AC15", "Fire5")
# NoClaimCredit is excluded: it is set from past claims, so it would violate E[theta | x] = 1.

build <- function(raw) {
  ids <- sort(unique(raw$PolicyNum))
  ids <- ids[ids %in% raw$PolicyNum[raw$Year < 2010]]           # at least one training year
  I <- length(ids)
  X <- array(0, c(I, T + 1, length(covs) + 1)); X[, , 1] <- 1
  Z <- matrix(0, I, T + 1); obs <- matrix(FALSE, I, T + 1)
  r <- match(raw$PolicyNum, ids); k <- match(raw$Year, years)
  ok <- !is.na(r)
  obs[cbind(r[ok], k[ok])] <- TRUE
  Z[cbind(r[ok], k[ok])] <- raw$y[ok] / 1000                    # claims in thousands of dollars
  for (j in seq_along(covs)) X[, , j + 1][cbind(r[ok], k[ok])] <- raw[[covs[j]]][ok]
  list(ids = ids, X = X, Z = Z, mask = obs[, 1:T], hold = obs[, T + 1])
}
D <- build(raw)
cat("policies:", length(D$ids), " observed policy-years:", sum(D$mask),
    " validation policies:", sum(D$hold), " zero share:", mean(D$Z[, 1:T][D$mask] == 0), "\n")

# --- full fit at a given p ---------------------------------------------------------
fit_all <- function(D, p, se = TRUE) {
  beta <- fit_glm(D$X, D$Z, D$mask, p)
  est <- np_estimate(D$X, D$Z, D$mask, beta, p, stage1 = se)
  st <- static_starts(est$eta, est$V)      # S3 is nested in S1 and S2 at rho = 1
  fits <- lapply(list(S1 = S1, S2 = S2, S3 = S3), function(S)
    md_fit(S, est$eta, est$V, extra = if (S$name != "S3") list(st[[S$name]])))
  fits$S1lag <- md_fit(S1_lagonly(est$eta[2]), est$eta, est$V, idx = 3:length(est$eta),
                       extra = list(st$S1lag))
  ne <- np_extend(est$eta)
  q <- est$q; e <- est$e; m <- D$mask
  w <- list(
    naive = matrix(0, nrow(q), ncol(q)),
    static = exch_weights(fits$S3$nat[1], fits$S3$nat[2], q, m),
    S1 = kalman_weights(fits$S1$nat[1], fits$S1$nat[2], fits$S1$nat[3], q, m)$w,
    S2 = bl_weights(S2$gam(0:T, fits$S2$nat), fits$S2$nat[3], q, m),
    S1lag = kalman_weights(fits$S1lag$nat[1], fits$S1lag$nat[2], fits$S1lag$nat[3], q, m)$w,
    NP = bl_weights(ne$gam, ne$a, q, m))
  prem <- sapply(w, function(wt) premium(est$mu_next, wt, e))
  list(beta = beta, est = est, fits = fits, ne = ne, prem = prem, w = w,
       tests = wald_tests(est$eta, est$V))
}

gini <- function(y, prem, base) {
  # Gini index of the ordered Lorenz curve (Frees, Meyers and Cummings, 2011):
  # policies sorted by the relativity prem / base
  o <- order(prem / base)
  Fb <- c(0, cumsum(base[o]) / sum(base)); Fy <- c(0, cumsum(y[o]) / sum(y))
  1 - 2 * sum(diff(Fb) * (head(Fy, -1) + tail(Fy, -1)) / 2)
}

evaluate <- function(F, D, p) {
  h <- D$hold; y <- D$Z[h, T + 1]
  P <- F$prem[h, , drop = FALSE]
  t(apply(P, 2, function(pm) c(
    mse = mean((y - pm)^2),
    dev = mean(tweedie_deviance(y, pmax(pm, 1e-8), p)),
    gini = gini(y, pm, P[, "naive"]),
    ratio = sum(pm) / sum(y),
    nonpos = sum(pm <= 0))))
}

analyze <- function(D, B, label) {
  pr <- profile_p(D$X, D$Z, D$mask, grid = seq(1.1, 1.9, by = 0.05))
  p_hat <- pr$p
  F <- fit_all(D, p_hat)
  ev <- evaluate(F, D, p_hat)
  cat("\n==", label, "== profile p:", p_hat, "\n")
  print(round(F$est$eta, 4)); print(round(sqrt(diag(F$est$V)), 4))
  print(unlist(F$tests)); print(lapply(F$fits, function(f) c(f$nat, J = f$J, pJ = f$pJ)))
  print(ev)
  # sensitivity of the validation results to the working p
  sens <- lapply(c(1.3, 1.5, 1.7), function(p) {
    Fp <- fit_all(D, p)
    list(p = p, S1 = Fp$fits$S1$nat, S3 = Fp$fits$S3$nat, eval = evaluate(Fp, D, p_hat))
  })
  # policy-level bootstrap of the whole pipeline (p re-estimated in every draw)
  boot <- t(replicate(B, {
    id <- sample.int(length(D$ids), replace = TRUE)
    Db <- list(ids = D$ids[id], X = D$X[id, , , drop = FALSE], Z = D$Z[id, ],
               mask = D$mask[id, ], hold = D$hold[id])
    pb <- profile_p(Db$X, Db$Z, Db$mask, grid = seq(1.1, 1.9, by = 0.1))$p
    Fb <- fit_all(Db, pb, se = FALSE)
    c(p = pb, v_S1 = Fb$fits$S1$nat[1], rho_S1 = Fb$fits$S1$nat[2], a_S1 = Fb$fits$S1$nat[3],
      v_S3 = Fb$fits$S3$nat[1], v_lag = Fb$fits$S1lag$nat[1], rho_lag = Fb$fits$S1lag$nat[2], a_S3 = Fb$fits$S3$nat[2], g0 = Fb$est$eta[1], g1 = Fb$est$eta[3])
  }))
  cat("bootstrap quantiles:\n"); print(apply(boot, 2, quantile, c(0.025, 0.5, 0.975)))
  list(label = label, p_hat = p_hat, profile = pr, beta = F$beta, eta = F$est$eta, V = F$est$V,
       fits = lapply(F$fits, function(f) f[c("nat", "Vnat", "J", "df", "pJ")]),
       tests = F$tests, np_repair = F$ne$repaired, eval = ev, sens = sens,
       weights_S1 = colMeans(F$w$S1[rowSums(D$mask) == T, ]),
       weights_S3 = colMeans(F$w$static[rowSums(D$mask) == T, ]),
       boot = boot)
}

res <- list()
for (L in c(Inf, 250)) {
  DL <- D; DL$Z <- pmin(D$Z, L)
  res[[if (is.finite(L)) paste0("cap", L) else "uncapped"]] <-
    analyze(DL, B, if (is.finite(L)) sprintf("capped at %g thousand", L) else "uncapped")
}
dir.create(file.path("..", "results"), showWarnings = FALSE)
saveRDS(c(list(n = c(policies = length(D$ids), obs = sum(D$mask), hold = sum(D$hold),
                     zero = mean(D$Z[, 1:T][D$mask] == 0),
                     full_history = sum(rowSums(D$mask) == T))), res),
        file.path("..", "results", "lgpif.rds"))
