# Simulation code for `main_ver3.tex`

R (version 4.3 or later), base packages only (`stats`, `graphics`, `parallel`).

| File | Purpose |
|---|---|
| `tweedie_gmm.R` | Data-generating process; Tweedie quasi-likelihood GLM (stage 1); weighted moments and the nonparametric estimator with stage-1-corrected covariance; minimum-distance/GMM fits of S1 (θ-AR(1)), S2 (log-AR(1)) and S3 (exchangeable); Wald tests; Theorem 1 and Proposition 1 premiums; exact MSE |
| `test_core.R` | Unit tests: Kalman recursion = Theorem 1, weight bounds, recency counterexample, simulated vs exact MSE |
| `sim.R` | Studies A and B: the 20-cell grid plus the heterogeneous-mean design (`hetero`), 500 replications each, and exact population MSEs |
| `make_tables.R` | Builds `../results/tables/*.tex`, `../figures/*.pdf` and `../results/summary.rds`, and inlines the tables into `../main_ver3.tex` |

Reproduce (about 30 minutes on 4 cores). Run from this folder:

```
Rscript test_core.R
Rscript sim.R 500 4        # replications, cores -> ../results/*.rds
Rscript make_tables.R
cd .. && latexmk -pdf main_ver3.tex
```

`sim.R` uses `parallel::mclapply`, which runs in parallel on Linux and macOS. On Windows, call it with 1 core (`Rscript sim.R 500 1`). Each replication sets its own seed, so the results do not depend on the number of cores.
