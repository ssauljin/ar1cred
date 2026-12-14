# Code for `main.tex`

R (version 4.3 or later), base packages only (`stats`, `graphics`, `parallel`).

| File | Purpose |
|---|---|
| `tweedie_gmm.R` | Data-generating process; Tweedie quasi-likelihood GLM (stage 1, with exposure); weighted moments and the nonparametric estimator with stage-1-corrected covariance; minimum-distance/GMM fits of S1 (θ-AR(1)), S2 (log-AR(1)), S3 (exchangeable) and the lag-only S1; Wald tests (flat, static, no serial covariance); identified set of γ(T) and the PSD-repaired nonparametric extension; Tweedie density and profile likelihood for p; moment estimator of p and the stacked sandwich with estimated p; policyholder-level bootstrap; Theorem 1 and Proposition 1 premiums; exact MSE |
| `test_core.R` | Unit tests: Kalman recursion = Theorem 1, weight bounds, recency counterexample, simulated vs exact MSE |
| `sim.R` | Simulation study: the 20-cell grid with bootstrap intervals and the heterogeneous-mean design (Studies A and B), and Study C (static and independent null designs, non-AR(1) dependence, sample size, history length, power parameter, unknown p, late entry with exposure, claim-dependent lapse); 500 replications per design, and exact population MSEs |
| `lgpif.R` | Empirical illustration with the Wisconsin Local Government Property Insurance Fund (`../data/PropertyFundInsample.csv`), including a bootstrap of the whole procedure with p re-estimated |
| `make_tables.R` | Builds `../results/tables/*.tex`, `../figures/*.pdf` and `../results/summary.rds`, and inlines the tables into `../main.tex` |

Reproduce (about 2–3 hours on 4 cores). Run from this folder:

```
Rscript test_core.R
Rscript sim.R 500 4        # replications, cores -> ../results/*.rds
Rscript lgpif.R 200        # bootstrap draws     -> ../results/lgpif.rds
Rscript make_tables.R
cd .. && latexmk -pdf main.tex
```

`sim.R` uses `parallel::mclapply`, which runs in parallel on Linux and macOS. On Windows, call it with 1 core (`Rscript sim.R 500 1`). Each design cell has fixed seeds, so the results do not depend on the number of cores or on which cells are run.

The data file `PropertyFundInsample.csv` is from the open textbook *Loss Data Analytics* (https://github.com/OpenActTexts/Loss-Data-Analytics, folder `Data`).
