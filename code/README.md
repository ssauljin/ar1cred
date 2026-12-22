# Code for `main.tex`

R (version 4.3 or later), base packages only (`stats`, `graphics`, `parallel`).

| File | Purpose |
|---|---|
| `tweedie_gmm.R` | Data-generating process; Tweedie quasi-likelihood GLM (stage 1, with exposure); weighted moments and the nonparametric estimator with stage-1-corrected covariance; minimum-distance/GMM fits of S1 (θ-AR(1)), S2 (log-AR(1)), S3 (exchangeable) and the lag-only S1; Wald tests (flat, static, no serial covariance); identified set of γ(T) and the PSD-repaired nonparametric extension; Tweedie density and profile likelihood for p; moment estimator of p and the stacked sandwich with estimated p; policyholder-level bootstrap; Theorem 1 and Proposition 1 premiums; exact MSE |
| `test_core.R` | Unit tests: Kalman recursion = Theorem 1, weight bounds, recency counterexample, simulated vs exact MSE |
| `sim.R` | Simulation study: the 20-cell grid with bootstrap intervals and the heterogeneous-mean design (Studies A and B), and Study C (static and independent null designs, non-AR(1) dependence, sample size, history length, power parameter, unknown p, late entry with exposure, claim-dependent lapse); 500 replications per design, and exact population MSEs |
| `lgpif.R` | Empirical illustration with the Wisconsin Local Government Property Insurance Fund (`../data/PropertyFundInsample.csv`), including a bootstrap of the whole procedure with p re-estimated |
| `make_tables.R` | Builds `../results/tables/*.tex`, `../figures/*.pdf` and `../results/summary.rds`, and inlines the tables into `../main.tex` |

Reproduce (about 5 hours on 4 cores). Run from this folder:

```
Rscript test_core.R
Rscript sim.R 500 4        # replications, cores -> ../results/*.rds
Rscript lgpif.R 200        # bootstrap draws     -> ../results/lgpif.rds
Rscript make_tables.R
cd .. && latexmk -pdf main.tex
```

`sim.R` uses `parallel::mclapply`, which runs in parallel on Linux and macOS. On Windows, call it with 1 core (`Rscript sim.R 500 1`). Each design cell has fixed seeds, so the results do not depend on the number of cores or on which cells are run.

## Software

R 4.3 or later with the base packages `stats`, `graphics` and `parallel` only; no packages need to be installed. The manuscript is compiled with `latexmk -pdf` and the MDPI class in `../Definitions/`.

## Starting values

S3 is the limit of S1 and S2 as rho -> 1, so the minimized criterion of S1 and S2 cannot exceed that of S3. With a weak latent signal the criterion can have a second, local minimum near v = 0. All S1, S2 and lag-only fits, including the bootstrap refits, are therefore also started from the static fit (`static_starts()` in `tweedie_gmm.R`), and the best solution is kept.

## Simulation settings

Each replication simulates I policyholders over T training years and one hold-out year, with covariates x1_it = b_i + u_it, b_i ~ N(0, 0.6^2), u_it ~ N(0, 0.8^2), x2_i ~ Bernoulli(0.5), GLM mean exp(2.5 + 0.5 x1 - 0.5 x2) (the `hetero` design uses (2, 1.5, -0.5)), Tweedie claims with phi = 10, and a log-normal AR(1) latent factor (or the override given in `sim.R`). Every design uses 500 replications; bootstrap intervals use 299 draws.

## Random seeds

* Replication r (r = 1, ..., 500) of design k uses `set.seed(100000 * k + r)`, where k is the design id below (the position in `all_cells()` in `sim.R`). Seeds therefore do not depend on the number of cores or on which designs are run.
* Exact population MSEs (`exact_cell`) use `set.seed(12345)` with 2,000,000 simulated policies (1,000,000 when T = 8).
* The empirical illustration (`lgpif.R`) uses `set.seed(2026)` for its bootstrap.
* The unit tests (`test_core.R`) set their own seeds.

| id | design | v | r(1) | I | T | p | features |
|---|---|---|---|---|---|---|---|
| 1 | `grid_v0.1_r0.3` | 0.1 | 0.3 | 2000 | 5 | 1.5 | bootstrap |
| 2 | `grid_v0.1_r0.5` | 0.1 | 0.5 | 2000 | 5 | 1.5 | bootstrap |
| 3 | `grid_v0.1_r0.7` | 0.1 | 0.7 | 2000 | 5 | 1.5 | bootstrap |
| 4 | `grid_v0.1_r0.9` | 0.1 | 0.9 | 2000 | 5 | 1.5 | bootstrap |
| 5 | `grid_v0.25_r0.3` | 0.25 | 0.3 | 2000 | 5 | 1.5 | bootstrap |
| 6 | `grid_v0.25_r0.5` | 0.25 | 0.5 | 2000 | 5 | 1.5 | bootstrap |
| 7 | `grid_v0.25_r0.7` | 0.25 | 0.7 | 2000 | 5 | 1.5 | bootstrap |
| 8 | `grid_v0.25_r0.9` | 0.25 | 0.9 | 2000 | 5 | 1.5 | bootstrap |
| 9 | `grid_v0.5_r0.3` | 0.5 | 0.3 | 2000 | 5 | 1.5 | bootstrap |
| 10 | `grid_v0.5_r0.5` | 0.5 | 0.5 | 2000 | 5 | 1.5 | bootstrap |
| 11 | `grid_v0.5_r0.7` | 0.5 | 0.7 | 2000 | 5 | 1.5 | bootstrap |
| 12 | `grid_v0.5_r0.9` | 0.5 | 0.9 | 2000 | 5 | 1.5 | bootstrap |
| 13 | `grid_v1_r0.3` | 1 | 0.3 | 2000 | 5 | 1.5 | bootstrap |
| 14 | `grid_v1_r0.5` | 1 | 0.5 | 2000 | 5 | 1.5 | bootstrap |
| 15 | `grid_v1_r0.7` | 1 | 0.7 | 2000 | 5 | 1.5 | bootstrap |
| 16 | `grid_v1_r0.9` | 1 | 0.9 | 2000 | 5 | 1.5 | bootstrap |
| 17 | `grid_v2_r0.3` | 2 | 0.3 | 2000 | 5 | 1.5 | bootstrap |
| 18 | `grid_v2_r0.5` | 2 | 0.5 | 2000 | 5 | 1.5 | bootstrap |
| 19 | `grid_v2_r0.7` | 2 | 0.7 | 2000 | 5 | 1.5 | bootstrap |
| 20 | `grid_v2_r0.9` | 2 | 0.9 | 2000 | 5 | 1.5 | bootstrap |
| 21 | `hetero` | 0.5 | 0.7 | 2000 | 5 | 1.5 |  |
| 22 | `static_v0.1` | 0.1 | 1 | 2000 | 5 | 1.5 | latent override |
| 23 | `static_v0.5` | 0.5 | 1 | 2000 | 5 | 1.5 | latent override |
| 24 | `static_v2` | 2 | 1 | 2000 | 5 | 1.5 | latent override |
| 25 | `iid_v0.1` | 0.1 | 0 | 2000 | 5 | 1.5 | latent override |
| 26 | `iid_v0.5` | 0.5 | 0 | 2000 | 5 | 1.5 | latent override |
| 27 | `iid_v2` | 2 | 0 | 2000 | 5 | 1.5 | latent override |
| 28 | `pt` | 0.5 | 0.7 | 2000 | 5 | 1.5 | latent override |
| 29 | `pa` | 0.5 | 0.7 | 2000 | 5 | 1.5 | latent override |
| 30 | `I500` | 0.5 | 0.7 | 500 | 5 | 1.5 |  |
| 31 | `I1000` | 0.5 | 0.7 | 1000 | 5 | 1.5 |  |
| 32 | `I5000` | 0.5 | 0.7 | 5000 | 5 | 1.5 |  |
| 33 | `T3` | 0.5 | 0.7 | 2000 | 3 | 1.5 |  |
| 34 | `T8` | 0.5 | 0.7 | 2000 | 8 | 1.5 |  |
| 35 | `p1.2` | 0.5 | 0.7 | 2000 | 5 | 1.2 | p variants |
| 36 | `p1.8` | 0.5 | 0.7 | 2000 | 5 | 1.8 | p variants |
| 37 | `p1.5` | 0.5 | 0.7 | 2000 | 5 | 1.5 | p variants |
| 38 | `unbal` | 0.5 | 0.7 | 2000 | 5 | 1.5 | entry, exposure |
| 39 | `lapse` | 0.5 | 0.7 | 2000 | 5 | 1.5 | lapse |

Static and independent designs set r(1) = 1 and 0. `pt` and `pa` are the permanent + transitory and permanent + AR(1) designs with v = 0.5; their latent parameters are set in `all_cells()`, and the r(1) column does not apply to them.

## Running time

On 4 cores: the 20 grid designs with bootstrap take about 8-10 minutes each, the p designs about 12-25 minutes each (profile likelihood in every replication), the other designs about 1-2 minutes each, and `lgpif.R 200` about 30 minutes.

The data file `PropertyFundInsample.csv` is from the open textbook *Loss Data Analytics* (https://github.com/OpenActTexts/Loss-Data-Analytics, folder `Data`).
