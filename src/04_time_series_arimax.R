#!/usr/bin/env Rscript
# =============================================================================
# Step 4: Time Series Analysis & Dynamic Linear Regression (ARIMAX) in R
# MGSC 661 Group 12 — DockPulse (Lectures 8–11 & Assignment 3 Workflow)
# Uses ONLY course-standard R packages: forecast + ggplot2
# =============================================================================

suppressPackageStartupMessages({
  library(forecast)
  library(ggplot2)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- sub("^--file=", "", args[grep("^--file=", args)])
root_dir <- if (length(script_path) > 0) dirname(dirname(normalizePath(script_path))) else getwd()

proc_dir <- file.path(root_dir, "data", "processed")
fig_dir  <- file.path(root_dir, "outputs", "figures")
tab_dir  <- file.path(root_dir, "outputs", "tables")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(tab_dir, showWarnings = FALSE, recursive = TRUE)

cat("Loading continuous October 2026 hourly time series...\n")
oct <- read.csv(file.path(proc_dir, "oct2026_hourly_ts.csv"), stringsAsFactors = FALSE)
n_tot <- nrow(oct)
cat(sprintf("Loaded %d continuous hourly observations (freq = 24).\n", n_tot))

# Helper for SMA forecast (from Assignment 3 — built purely from window + meanf)
sma_fc <- function(y, k = 24, h = 168) {
  yk <- window(y, start = time(y)[length(y) - k + 1])
  out <- meanf(yk, h = h)
  out$method <- paste0("SMA(", k, ")")
  out
}

# Helper to extract Ljung-Box test + out-of-sample accuracy
eval_ts_model <- function(name, spec, resids, fc_vec, test_ts, train_ts, snaive_mae) {
  res_clean <- as.numeric(na.omit(resids))
  lb <- Box.test(res_clean, lag = 24, type = "Ljung-Box")
  acc <- accuracy(as.numeric(fc_vec), as.numeric(test_ts))
  # Scale-free MASE using in-sample seasonal naive (lag 24) denominator
  in_scale <- mean(abs(diff(as.numeric(train_ts), lag = 24)), na.rm = TRUE)
  mae_v <- as.numeric(acc[1, "MAE"])
  rmse_v <- as.numeric(acc[1, "RMSE"])
  mape_v <- as.numeric(acc[1, "MAPE"])
  mase_v <- mae_v / in_scale
  fva_pct <- (snaive_mae - mae_v) / snaive_mae * 100
  data.frame(
    model = name,
    spec = spec,
    ljung_box_Q = round(as.numeric(lb$statistic), 2),
    ljung_box_p = signif(as.numeric(lb$p.value), 3),
    white_noise = ifelse(as.numeric(lb$p.value) > 0.05, "Yes", "No"),
    test_RMSE = round(rmse_v, 3),
    test_MAE = round(mae_v, 3),
    test_MAPE = ifelse(is.finite(mape_v), round(mape_v, 2), NA),
    test_MASE = round(mase_v, 4),
    FVA_vs_sNaive_pct = round(fva_pct, 2),
    stringsAsFactors = FALSE
  )
}

# Build ts objects (frequency = 24 hours/day)
# Train: Days 1–24 (576 hours) | Test: Days 25–31 (168 hours = 1 full week)
ts_sys <- ts(oct$sys_departures, start = c(1, 1), frequency = 24)
ts_res <- ts(oct$res_net_loss,   start = c(1, 1), frequency = 24)

train_end <- c(24, 24)
test_start <- c(25, 1)

sys_tr <- window(ts_sys, end = train_end)
sys_te <- window(ts_sys, start = test_start)
res_tr <- window(ts_res, end = train_end)
res_te <- window(ts_res, start = test_start)

h_test <- length(sys_te)
cat(sprintf("Train hours: %d | Test hours: %d\n", length(sys_tr), h_test))

# External regressors for Dynamic Linear Regression (ARIMAX) & Standard lm()
# Strictly apples-to-apples: BOTH models receive the exact same Weather + Workday + Hour-of-Day matrix!
# (is_day is omitted because within October it is collinear with hour_of_day dummies)
hod_mm <- model.matrix(~ factor(hour_of_day), data = oct)[, -1, drop = FALSE]
xreg_all <- cbind(
  temp_c     = oct$temp_c,
  temp_c_sq  = oct$temp_c^2,
  is_raining = oct$is_raining,
  workday    = oct$workday,
  hod_mm
)
xreg_tr <- xreg_all[1:length(sys_tr), , drop = FALSE]
xreg_te <- xreg_all[(length(sys_tr) + 1):n_tot, , drop = FALSE]
key_xreg_names <- c("temp_c", "temp_c_sq", "is_raining", "workday")

# =============================================================================
# TRACK A: System-Wide Hourly Departures (Shift-Level Crew Sizing)
# =============================================================================
cat("\n--- Fitting Track A: System-Wide Hourly Departures ---\n")
f_naive  <- naive(sys_tr, h = h_test)
f_snaive <- snaive(sys_tr, h = h_test)
f_avg    <- meanf(sys_tr, h = h_test)
f_drift  <- rwf(sys_tr, drift = TRUE, h = h_test)
f_sma    <- sma_fc(sys_tr, k = 24, h = h_test)
f_ses    <- ses(sys_tr, h = h_test)

fit_ets  <- ets(sys_tr)
f_ets    <- forecast(fit_ets, h = h_test)

fit_arma   <- auto.arima(sys_tr, d = 0, seasonal = FALSE)
f_arma     <- forecast(fit_arma, h = h_test)

fit_arima  <- auto.arima(sys_tr, seasonal = FALSE)
f_arima    <- forecast(fit_arima, h = h_test)

fit_sarima <- auto.arima(sys_tr, stepwise = TRUE, approximation = FALSE)
f_sarima   <- forecast(fit_sarima, h = h_test)

# Standard Linear Regression lm() (with hour-of-day dummies + weather + workday)
lm_tr_df <- data.frame(
  y = as.numeric(sys_tr),
  temp_c = oct$temp_c[1:length(sys_tr)],
  temp_c_sq = oct$temp_c[1:length(sys_tr)]^2,
  is_raining = oct$is_raining[1:length(sys_tr)],
  is_day = oct$is_day[1:length(sys_tr)],
  workday = oct$workday[1:length(sys_tr)],
  hod = factor(oct$hour_of_day[1:length(sys_tr)])
)
lm_te_df <- data.frame(
  temp_c = oct$temp_c[(length(sys_tr) + 1):n_tot],
  temp_c_sq = oct$temp_c[(length(sys_tr) + 1):n_tot]^2,
  is_raining = oct$is_raining[(length(sys_tr) + 1):n_tot],
  is_day = oct$is_day[(length(sys_tr) + 1):n_tot],
  workday = oct$workday[(length(sys_tr) + 1):n_tot],
  hod = factor(oct$hour_of_day[(length(sys_tr) + 1):n_tot])
)
fit_lm <- lm(y ~ temp_c + temp_c_sq + is_raining + workday + hod, data = lm_tr_df)
f_lm   <- predict(fit_lm, newdata = lm_te_df)

# Dynamic Linear Regression (Regression with ARIMA errors / ARIMAX — diurnal seasonality in xreg, ARMA errors)
fit_dlr <- auto.arima(sys_tr, xreg = xreg_tr, seasonal = FALSE, stepwise = TRUE)
f_dlr   <- forecast(fit_dlr, xreg = xreg_te, h = h_test)

snaive_mae_sys <- as.numeric(accuracy(f_snaive$mean, sys_te)[1, "MAE"])

sys_table <- rbind(
  eval_ts_model("Naive", "Y_{t-1}", f_naive$residuals, f_naive$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("Seasonal Naive (24h)", "Y_{t-24}", f_snaive$residuals, f_snaive$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("Average", "Mean(train)", f_avg$residuals, f_avg$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("Drift", "Linear drift", f_drift$residuals, f_drift$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("SMA(24)", "Last 24h mean", f_sma$residuals, f_sma$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("SES", sprintf("alpha=%.3f", f_ses$model$par["alpha"]), f_ses$residuals, f_ses$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("ETS", fit_ets$method, residuals(fit_ets), f_ets$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("ARMA", f_arma$method, residuals(fit_arma), f_arma$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("ARIMA (non-seasonal)", f_arima$method, residuals(fit_arima), f_arima$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("SARIMA", f_sarima$method, residuals(fit_sarima), f_sarima$mean, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("Standard Linear Reg (lm)", "Weather+Workday+HoD", residuals(fit_lm), f_lm, sys_te, sys_tr, snaive_mae_sys),
  eval_ts_model("Dynamic Linear Reg (ARIMAX)", f_dlr$method, residuals(fit_dlr), f_dlr$mean, sys_te, sys_tr, snaive_mae_sys)
)
write.csv(sys_table, file.path(tab_dir, "04_ts_system_accuracy.csv"), row.names = FALSE)
print(sys_table)

# Export ARIMAX vs lm() external regressor coefficients
dlr_coefs <- coef(fit_dlr)
dlr_se    <- sqrt(diag(fit_dlr$var.coef))
xreg_names <- key_xreg_names
lm_sum <- summary(fit_lm)$coefficients
coef_comp <- data.frame(
  term = xreg_names,
  lm_est = round(lm_sum[xreg_names, "Estimate"], 3),
  lm_se = round(lm_sum[xreg_names, "Std. Error"], 3),
  lm_p = signif(lm_sum[xreg_names, "Pr(>|t|)"], 3),
  arimax_est = round(dlr_coefs[xreg_names], 3),
  arimax_se = round(dlr_se[xreg_names], 3),
  arimax_z = round(dlr_coefs[xreg_names] / dlr_se[xreg_names], 2),
  stringsAsFactors = FALSE
)
write.csv(coef_comp, file.path(tab_dir, "04_arimax_vs_lm_coefs.csv"), row.names = FALSE)
cat("\n=== ARIMAX vs Standard lm() External Regressors ===\n")
print(coef_comp)

# =============================================================================
# TRACK B: Flagship Residential Station Net Loss (11th & Kenyon St NW)
#          Demonstrates MAPE breakdown near zero & MASE superiority!
# =============================================================================
cat("\n--- Fitting Track B: Flagship Residential Station Net Loss ---\n")
r_naive  <- naive(res_tr, h = h_test)
r_snaive <- snaive(res_tr, h = h_test)
r_avg    <- meanf(res_tr, h = h_test)
r_ets    <- forecast(ets(res_tr), h = h_test)
r_sarima_fit <- auto.arima(res_tr, stepwise = TRUE, approximation = TRUE)
r_sarima <- forecast(r_sarima_fit, h = h_test)
r_dlr_fit <- auto.arima(res_tr, xreg = xreg_tr, seasonal = FALSE, stepwise = TRUE)
r_dlr    <- forecast(r_dlr_fit, xreg = xreg_te, h = h_test)

lm_res_tr <- lm_tr_df; lm_res_tr$y <- as.numeric(res_tr)
r_lm_fit <- lm(y ~ temp_c + temp_c_sq + is_raining + workday + hod, data = lm_res_tr)
r_lm     <- predict(r_lm_fit, newdata = lm_te_df)

snaive_mae_res <- as.numeric(accuracy(r_snaive$mean, res_te)[1, "MAE"])

res_table <- rbind(
  eval_ts_model("Naive", "Y_{t-1}", r_naive$residuals, r_naive$mean, res_te, res_tr, snaive_mae_res),
  eval_ts_model("Seasonal Naive (24h)", "Y_{t-24}", r_snaive$residuals, r_snaive$mean, res_te, res_tr, snaive_mae_res),
  eval_ts_model("Average", "Mean(train)", r_avg$residuals, r_avg$mean, res_te, res_tr, snaive_mae_res),
  eval_ts_model("ETS", r_ets$method, residuals(r_ets), r_ets$mean, res_te, res_tr, snaive_mae_res),
  eval_ts_model("SARIMA", r_sarima$method, residuals(r_sarima_fit), r_sarima$mean, res_te, res_tr, snaive_mae_res),
  eval_ts_model("Standard Linear Reg (lm)", "Weather+Workday+HoD", residuals(r_lm_fit), r_lm, res_te, res_tr, snaive_mae_res),
  eval_ts_model("Dynamic Linear Reg (ARIMAX)", r_dlr$method, residuals(r_dlr_fit), r_dlr$mean, res_te, res_tr, snaive_mae_res)
)
write.csv(res_table, file.path(tab_dir, "04_ts_residential_accuracy.csv"), row.names = FALSE)
print(res_table)

# Export Test-week forecasts (including 80% and 95% PIs) for Dispatch Dashboard
fc_export <- data.frame(
  hour = oct$hour[(length(sys_tr) + 1):n_tot],
  sys_actual = as.numeric(sys_te),
  sys_snaive = round(as.numeric(f_snaive$mean), 2),
  sys_sarima = round(as.numeric(f_sarima$mean), 2),
  sys_arimax = round(as.numeric(f_dlr$mean), 2),
  sys_lo80   = round(as.numeric(f_dlr$lower[, 1]), 2),
  sys_hi80   = round(as.numeric(f_dlr$upper[, 1]), 2),
  sys_lo95   = round(as.numeric(f_dlr$lower[, 2]), 2),
  sys_hi95   = round(as.numeric(f_dlr$upper[, 2]), 2),
  res_actual = as.numeric(res_te),
  res_arimax = round(as.numeric(r_dlr$mean), 2),
  res_lo80   = round(as.numeric(r_dlr$lower[, 1]), 2),
  res_hi80   = round(as.numeric(r_dlr$upper[, 1]), 2),
  res_lo95   = round(as.numeric(r_dlr$lower[, 2]), 2),
  res_hi95   = round(as.numeric(r_dlr$upper[, 2]), 2),
  stringsAsFactors = FALSE
)
write.csv(fc_export, file.path(tab_dir, "04_oct_test_forecasts.csv"), row.names = FALSE)

# =============================================================================
# Publication-Ready Figures (Base R + ggplot2)
# =============================================================================
# Fig 7a: Classical Additive Decomposition of System Departures
png(file.path(fig_dir, "fig07a_ts_decomposition.png"), width = 1800, height = 1100, res = 220)
dec_sys <- decompose(sys_tr, type = "additive")
print(autoplot(dec_sys) + ggtitle("Classical Additive Decomposition: Oct 2026 Hourly System Departures (freq = 24)") + theme_minimal(base_size = 11))
dev.off()

# Fig 7b: 2x2 ACF & PACF Panel (Track A: System Departures + Track B: Residential Net Loss)
a_sys <- acf(as.numeric(sys_tr), lag.max = 168, plot = FALSE)$acf
p_sys <- pacf(as.numeric(sys_tr), lag.max = 72, plot = FALSE)$acf
a_res <- acf(as.numeric(res_tr), lag.max = 168, plot = FALSE)$acf
p_res <- pacf(as.numeric(res_tr), lag.max = 72, plot = FALSE)$acf

acf_pacf_tbl <- data.frame(
  series = c("System Departures (Track A)", "11th & Kenyon Net Loss (Track B)"),
  ACF_lag1 = round(c(a_sys[2], a_res[2]), 3),
  ACF_lag12 = round(c(a_sys[13], a_res[13]), 3),
  ACF_lag24 = round(c(a_sys[25], a_res[25]), 3),
  ACF_lag48 = round(c(a_sys[49], a_res[49]), 3),
  ACF_lag168 = round(c(a_sys[169], a_res[169]), 3),
  PACF_lag1 = round(c(p_sys[1], p_res[1]), 3),
  PACF_lag2 = round(c(p_sys[2], p_res[2]), 3),
  PACF_lag3 = round(c(p_sys[3], p_res[3]), 3),
  PACF_lag24 = round(c(p_sys[24], p_res[24]), 3),
  stringsAsFactors = FALSE
)
write.csv(acf_pacf_tbl, file.path(tab_dir, "04_acf_pacf_summary.csv"), row.names = FALSE)

png(file.path(fig_dir, "fig07b_ts_acf_pacf.png"), width = 2000, height = 1350, res = 220)
par(mfrow = c(2, 2), mar = c(4.0, 4.2, 2.8, 1.2))
acf(as.numeric(sys_tr), lag.max = 168, main = "(a) Track A ACF: System Departures (24h & 168h Peaks)", xlab = "Lag (Hours)")
pacf(as.numeric(sys_tr), lag.max = 72, main = "(b) Track A PACF: Cuts Off After Lag 2 (AR(2))", xlab = "Lag (Hours)")
acf(as.numeric(res_tr), lag.max = 168, main = "(c) Track B ACF: 11th & Kenyon Net Loss (12h Reversal, 24h Peak)", xlab = "Lag (Hours)")
pacf(as.numeric(res_tr), lag.max = 72, main = "(d) Track B PACF: Lag-1 & Lag-24 Spikes", xlab = "Lag (Hours)")
dev.off()

# Fig 8: Zoomed Test-Week Forecasts (ARIMAX vs SARIMA vs sNaive vs Actuals)
png(file.path(fig_dir, "fig08_ts_test_forecasts.png"), width = 2000, height = 950, res = 220)
p_fc <- autoplot(window(ts_sys, start = c(23, 1))) +
  autolayer(f_snaive$mean, series = "Seasonal Naive (24h)", alpha = 0.75) +
  autolayer(f_ets$mean,    series = "ETS", alpha = 0.75) +
  autolayer(f_sarima$mean, series = "SARIMA", alpha = 0.85) +
  autolayer(f_dlr$mean,    series = "Dynamic Reg (ARIMAX)", size = 0.9) +
  ggtitle("Oct 25–31 Test Week: System-Wide Hourly Departures Forecast Comparison") +
  xlab("Day of October 2026") + ylab("Top-100 Station Departures / Hour") +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")
print(p_fc)
dev.off()

# Compact 1x2 ACF/PACF for Final Report Section 5
png(file.path(fig_dir, "fig07b_ts_acf_pacf_compact.png"), width = 2000, height = 680, res = 220)
par(mfrow = c(1, 2), mar = c(3.8, 4.0, 2.5, 1.0), cex.main = 0.95)
acf(as.numeric(sys_tr), lag.max = 168, main = "(a) System Departures ACF (24h & 168h Peaks)", xlab = "Lag (Hours)")
pacf(as.numeric(sys_tr), lag.max = 72, main = "(b) System Departures PACF (AR(2) Cutoff)", xlab = "Lag (Hours)")
dev.off()

# Fig 9: ARIMAX Residual Diagnostics (Track A + Track B White-Noise Check)
png(file.path(fig_dir, "fig09_arimax_residuals.png"), width = 1900, height = 1000, res = 220)
checkresiduals(fit_dlr)
dev.off()

png(file.path(fig_dir, "fig12_trackb_arimax_residuals.png"), width = 1900, height = 920, res = 220)
checkresiduals(r_dlr_fit)
dev.off()

cat("\nStep 4 (R Time Series & ARIMAX) completed successfully!\n")
