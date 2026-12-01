# Summarize ../results/*.rds into LaTeX tables (../results/tables), figures
# (../figures) and ../results/summary.rds, and inline the tables into
# ../main_ver3.tex between %BEGIN/%END markers.
#
# Usage (from the code/ directory):  Rscript make_tables.R

RES <- file.path("..", "results")
TAB <- file.path(RES, "tables")
FIG <- file.path("..", "figures")
TEX <- file.path("..", "main_ver3.tex")
dir.create(TAB, showWarnings = FALSE, recursive = TRUE)
dir.create(FIG, showWarnings = FALSE)

V_GRID <- c(0.1, 0.25, 0.5, 1, 2)
R_GRID <- c(0.3, 0.5, 0.7, 0.9)
gname <- function(v, r) sprintf("grid_v%g_r%g", v, r)
load_cell <- function(name) readRDS(file.path(RES, paste0(name, ".rds")))

# --- formatting helpers -------------------------------------------------------
f <- function(x, d = 2) {
  s <- formatC(x, format = "f", digits = d)
  ifelse(substr(s, 1, 1) == "-", paste0("$-$", substring(s, 2)), s)
}
fs <- function(x) if (x < -100) "$<-100$" else f(x, 0)      # share of oracle gain (%)
pm <- function(m, s, d = 2) sprintf("%s (%s)", f(m, d), f(s, d))
rej <- function(p) f(100 * mean(p < 0.05, na.rm = TRUE), 1)
med_iqr <- function(x, d = 2) {
  q <- quantile(x, c(0.25, 0.5, 0.75), na.rm = TRUE, names = FALSE)
  sprintf("%s [%s, %s]", f(q[2], d), f(q[1], d), f(q[3], d))
}
row <- function(...) paste0(paste(..., sep = " & "), " \\\\")
write_tab <- function(name, rows) writeLines(rows, file.path(TAB, paste0(name, ".tex")))

# per-replication relative reduction (%) of `key` versus naive: mean and MC SE
rel_red <- function(r, m, key = "mse") {
  x <- 100 * (r[[paste0(key, "_naive")]] - r[[paste0(key, "_", m)]]) / r[[paste0(key, "_naive")]]
  c(mean(x), sd(x) / sqrt(length(x)))
}
# share of the oracle-parameter gain on the premium-error scale (ratio of means)
share <- function(r, m) {
  a <- mean(r$pe_naive); b <- mean(r[[paste0("pe_", m)]]); c <- mean(r$pe_oracle_param)
  100 * (a - b) / (a - c)
}

summary_list <- list()

# --- Table: exact population MSE (unit test) and oracle gains ----------------
rows <- character()
for (v in V_GRID) for (r1 in R_GRID) {
  x <- load_cell(gname(v, r1)); r <- x$reps; ex <- x$exact
  sim <- r$mse_oracle_param
  se <- sd(sim) / sqrt(length(sim))
  rows <- c(rows, row(v, r1, f(100 * mean(r$zero_share), 0), f(ex$mse_naive, 1),
                      f(100 * (ex$mse_naive - ex$mse_oracle_param) / ex$mse_naive),
                      f(100 * (ex$mse_naive - ex$mse_oracle_exch) / ex$mse_naive),
                      f(ex$mse_oracle_param, 1), pm(mean(sim), se, 1)))
  summary_list[[gname(v, r1)]] <- list(
    z_unit = (mean(sim) - ex$mse_oracle_param) / se,
    exact_gain_op = 100 * (ex$mse_naive - ex$mse_oracle_param) / ex$mse_naive,
    exact_gain_be = 100 * (ex$mse_naive - ex$mse_oracle_exch) / ex$mse_naive,
    zero = mean(r$zero_share))
}
write_tab("tab_exact", rows)

# --- Table: Study A point estimation (S1, S2) ---------------------------------
rows <- character()
for (v in V_GRID) for (r1 in R_GRID) {
  r <- load_cell(gname(v, r1))$reps
  rows <- c(rows, row(v, r1, med_iqr(r$S1_v), med_iqr(r$S1_r1), med_iqr(r$S2_v), med_iqr(r$S2_r1)))
}
write_tab("tab_estA", rows)

# --- Table: Study A inference -------------------------------------------------
rows <- character()
for (v in V_GRID) for (r1 in R_GRID) {
  r <- load_cell(gname(v, r1))$reps
  rows <- c(rows, row(v, r1, f(100 * mean(r$S2_cov_v), 1), f(100 * mean(r$S2_cov_r1), 1),
                      f(100 * mean(r$np_cov_g1), 1), rej(r$p_static), rej(r$p_nodep),
                      f(100 * mean(r$S1_boundary), 1)))
  s <- summary_list[[gname(v, r1)]]
  s[c("cov_v", "cov_r", "cov_g1", "static", "nodep", "boundary")] <- list(
    mean(r$S2_cov_v), mean(r$S2_cov_r1), mean(r$np_cov_g1), mean(r$p_static < .05),
    mean(r$p_nodep < .05), mean(r$S1_boundary))
  s$med <- sapply(r[c("S1_v", "S1_r1", "S2_v", "S2_r1")], median)
  summary_list[[gname(v, r1)]] <- s
}
write_tab("tab_infA", rows)

# --- Table: Study B prediction ------------------------------------------------
METHODS <- c("static", "S1", "S2", "NP", "S1lag", "S1unw", "oracle_param", "oracle_exch")
rows <- character()
for (v in V_GRID) for (r1 in R_GRID) {
  r <- load_cell(gname(v, r1))$reps
  red <- lapply(c("static", "S1", "S2", "oracle_param"), function(m) rel_red(r, m))
  beat <- 100 * mean(r$pe_S1 < r$pe_naive)
  rows <- c(rows, row(v, r1, paste(sapply(red, function(z) pm(z[1], z[2])), collapse = " & "),
                      fs(share(r, "static")), fs(share(r, "S1")), fs(share(r, "S2")), f(beat, 0)))
  s <- summary_list[[gname(v, r1)]]
  s$red <- sapply(METHODS, function(m) rel_red(r, m)[1])
  s$red_pe <- sapply(METHODS, function(m) rel_red(r, m, "pe")[1])
  s$share <- sapply(METHODS[METHODS != "oracle_param"], function(m) share(r, m))
  s$beat <- beat
  s$beat_static <- 100 * mean(r$pe_static < r$pe_naive)
  s$S1_vs_static <- 100 * mean(r$pe_S1 < r$pe_static)
  s$nonpos <- sapply(c("S1", "S2", "NP", "static"), function(m) sum(r[[paste0("nonpos_", m)]]))
  s$dev <- sapply(c("naive", "static", "S1", "S2", "NP"), function(m) mean(r[[paste0("dev_", m)]]))
  summary_list[[gname(v, r1)]] <- s
}
write_tab("tab_predB", rows)

# --- Table: estimator variants --------------------------------------------------
rows <- character()
labs <- c(sprintf("%g & 0.7", V_GRID), sprintf("%g & 0.9", V_GRID), "\\multicolumn{2}{c}{hetero.}")
names_v <- c(gname(V_GRID, 0.7), gname(V_GRID, 0.9), "hetero")
for (k in seq_along(names_v)) {
  r <- load_cell(names_v[k])$reps
  sh <- sapply(c("static", "S1", "S1lag", "S1unw", "S2", "NP"), function(m) fs(share(r, m)))
  dv <- sapply(c("static", "S1", "NP"), function(m)
    f(100 * (mean(r$dev_naive) - mean(r[[paste0("dev_", m)]])) / mean(r$dev_naive)))
  rows <- c(rows, paste0(labs[k], " & ", paste(c(sh, dv), collapse = " & "), " \\\\"))
  if (names_v[k] == "hetero")
    summary_list$hetero <- list(share = sapply(c("static", "S1", "S1lag", "S1unw", "S2", "NP"),
                                               function(m) share(r, m)))
}
write_tab("tab_variants", rows)
saveRDS(summary_list, file.path(RES, "summary.rds"))

# --- Figures (static, print) ----------------------------------------------------
INK <- "#0b0b0b"; INK2 <- "#52514e"; GRID <- "#e4e3df"
SERIES <- c("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
SEQ <- c("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
         "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
par_base <- function() par(family = "serif", col.axis = INK2, col.lab = INK, fg = INK2,
                           las = 1, cex.axis = 0.85, cex.lab = 0.95, tcl = -0.3, mgp = c(2.2, 0.6, 0))

# Figure 1: heatmap of the share of oracle gain captured by S1
M <- sapply(R_GRID, function(r1) sapply(V_GRID, function(v) summary_list[[gname(v, r1)]]$share[["S1"]]))
pal <- colorRampPalette(SEQ)(100)
pdf(file.path(FIG, "fig_share_heatmap.pdf"), width = 4.6, height = 3.4)
par_base(); layout(matrix(1:2, 1), widths = c(5, 1)); par(mar = c(3.4, 3.6, 0.6, 0.4))
image(seq_along(R_GRID), seq_along(V_GRID), t(pmax(pmin(M, 100), 0)), col = pal, zlim = c(0, 100),
      axes = FALSE, xlab = "lag-1 latent correlation r(1)", ylab = "")
mtext(expression("latent variance " * v == Var(theta)), side = 2, line = 2.4, las = 0, cex = 0.95)
axis(1, seq_along(R_GRID), R_GRID, lwd = 0); axis(2, seq_along(V_GRID), V_GRID, lwd = 0)
for (i in seq_along(V_GRID)) for (j in seq_along(R_GRID))
  text(j, i, sprintf("%.0f%%", M[i, j]), col = if (M[i, j] > 62) "white" else INK, cex = 0.8)
par(mar = c(3.4, 0.4, 0.6, 3.2))
image(1, seq(0, 100, length.out = 100), t(matrix(seq(0, 100, length.out = 100))), col = pal,
      axes = FALSE, xlab = "", ylab = "")
axis(4, lwd = 0); mtext("share of oracle gain captured (%)", side = 4, line = 2, las = 0, cex = 0.75)
dev.off()

# Figure 2: relative premium-error reduction versus r(1)
pdf(file.path(FIG, "fig_gain_vs_r1.pdf"), width = 5.2, height = 3.4)
par_base(); par(mar = c(3.4, 3.6, 0.6, 3.2))
Y1 <- sapply(R_GRID, function(r1) sapply(V_GRID, function(v) summary_list[[gname(v, r1)]]$red_pe[["S1"]]))
Y0 <- sapply(R_GRID, function(r1) sapply(V_GRID, function(v) summary_list[[gname(v, r1)]]$red_pe[["oracle_param"]]))
plot(NA, xlim = c(0.28, 0.9), ylim = range(0, Y0, Y1), xlab = "lag-1 latent correlation r(1)",
     ylab = "reduction in premium error vs naive (%)", axes = FALSE)
abline(h = pretty(range(0, Y0, Y1)), col = GRID, lwd = 0.6)
axis(1, R_GRID, R_GRID, lwd = 0); axis(2, lwd = 0)
for (k in seq_along(V_GRID)) {
  lines(R_GRID, Y0[k, ], col = SERIES[k], lwd = 1.2, lty = 2)
  lines(R_GRID, Y1[k, ], col = SERIES[k], lwd = 2, type = "o", pch = 19, cex = 0.6)
  mtext(sprintf("v=%g", V_GRID[k]), side = 4, at = Y1[k, 4], las = 1, line = 0.3, cex = 0.7, col = INK2)
}
legend("topleft", bty = "n", cex = 0.7, ncol = 2,
       legend = c(sprintf("v = %g", V_GRID), "S1 (estimated)", "oracle parameters"),
       col = c(SERIES, INK2, INK2), lwd = c(rep(2, 5), 2, 1.2), lty = c(rep(1, 6), 2),
       pch = c(rep(19, 6), NA), pt.cex = 0.6)
dev.off()

# Figure 3: sampling distributions of v-hat/v and r1-hat (r(1) = 0.7 column)
qbox <- function(x) quantile(x, c(0.05, 0.25, 0.5, 0.75, 0.95), na.rm = TRUE, names = FALSE)
pdf(file.path(FIG, "fig_estimates_box.pdf"), width = 6.6, height = 3.0)
par_base(); par(mfrow = c(1, 2), mar = c(3.4, 3.6, 0.6, 0.4))
for (key in c("v", "r1")) {
  st <- list(); cols <- character(); at <- numeric()
  for (k in seq_along(V_GRID)) for (s in 1:2) {
    r <- load_cell(gname(V_GRID[k], 0.7))$reps
    x <- r[[paste0(c("S1", "S2")[s], "_", key)]]
    if (key == "v") x <- x / V_GRID[k]
    st[[length(st) + 1]] <- qbox(x)
    cols <- c(cols, SERIES[s]); at <- c(at, k + (s - 1.5) * 0.32)
  }
  stats <- do.call(cbind, st)
  bxp(list(stats = stats, n = rep(1, ncol(stats))), at = at, boxwex = 0.26, axes = FALSE,
      boxfill = cols, border = cols, medcol = INK, whisklty = 1, staplelty = 1,
      xlim = c(0.5, length(V_GRID) + 0.5), ylim = range(stats))
  abline(h = if (key == "v") 1 else 0.7, col = INK2, lty = 3)
  axis(1, seq_along(V_GRID), V_GRID, lwd = 0); axis(2, lwd = 0)
  title(xlab = "latent variance v", ylab = if (key == "v") expression(hat(v) / v) else expression(hat(r)(1)))
  if (key == "v") legend("topright", bty = "n", cex = 0.7, fill = SERIES[1:2], border = SERIES[1:2],
                         legend = c(expression(S1 ~ (theta * "-AR(1)")), "S2 (log-AR(1))"))
}
dev.off()

# --- Inline tables into the manuscript ------------------------------------------
src <- readLines(TEX)
for (fn in list.files(TAB, pattern = "\\.tex$")) {
  nm <- sub("\\.tex$", "", fn)
  b <- grep(paste0("^%BEGIN ", nm, "$"), src); e <- grep(paste0("^%END ", nm, "$"), src)
  if (length(b) == 1 && length(e) == 1)
    src <- c(src[1:b], readLines(file.path(TAB, fn)), src[e:length(src)])
}
writeLines(src, TEX)
cat("tables and figures written\n")
