#!/usr/bin/env Rscript
# Demand-only, hour-specific semi-parametric additive forecasting benchmark
# Inspired by Fan & Hyndman (2012); NOT their exact published specification.
# Forecast origin and data transformation match the supplied R reference script.
# 24 models (one per clock hour), using lagged hourly demand at 24, 48, 168.
# First 24 horizons: direct forecasts, with observed lagged demand only.
# Horizons 25:168: recursive forecasts (lagged simulated values when necessary).
# Probabilistic forecasts via Gaussian residual simulation on the log scale.
# Approximates parameter uncertainty as fixed after GAM estimation.

suppressPackageStartupMessages({
  library(mgcv)
  library(ggplot2)
})

# ============================================================
# 1. SETTINGS — same as supplied reference experiment
# ============================================================
data_file <- "C:/Users/Anna Fagerberg/Desktop/PROJECTS IN JULIA/DATA/AustralianElecPriceDemand202512_hourly.csv"
output_dir <- "results_fan_hyndman_demand_only_7days"
N_DRAWS <- 2000L
SEED <- 20261123L
series_name <- "demand_VIC"
TRAIN_START <- "2015-03-15 08:00:00"
FIRST_ORIGIN <- "2020-02-17 08:00:00"
train_length <- 43200L
H <- 168L
log_transform <- TRUE
scale_factor <- 1.0
center_window <- 30L

# Specify predictors in ORIGINAL hourly lag units.
lag_hours <- c(24L, 48L, 168L)
k_spline <- 8L

stopifnot(file.exists(data_file), H >= 1, H <= 168,
          train_length > max(lag_hours),
          scale_factor > 0, log_transform)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# ============================================================
# 2. LOAD / VALIDATE DATA
# ============================================================
df <- read.csv(data_file, stringsAsFactors = FALSE)
date_candidates <- c("timestamp", "datetime", "date_time", "DateTime",
                     "Timestamp", "date", "Date")
date_col <- intersect(date_candidates, names(df))
if (!length(date_col)) stop("Timestamp column not identified: ",
                            paste(names(df), collapse = ", "))
stopifnot(series_name %in% names(df))
dates <- as.POSIXct(df[[date_col[1L]]], tz = "UTC",
                    tryFormats = c("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                                   "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%OS"))
y <- as.numeric(df[[series_name]])
ord <- order(dates)
dates <- dates[ord]
y <- y[ord]
stopifnot(!anyNA(dates), all(is.finite(y)), all(y > 0),
          !anyDuplicated(dates))
origin_idx <- match(as.POSIXct(FIRST_ORIGIN, tz = "UTC"), dates)
stopifnot(!is.na(origin_idx))
train_idx <- seq.int(origin_idx - train_length, origin_idx - 1L)
test_idx <- seq.int(origin_idx, origin_idx + H - 1L)
stopifnot(min(train_idx) >= 1L, max(test_idx) <= length(y),
          identical(dates[train_idx[1]], as.POSIXct(TRAIN_START, tz = "UTC")),
          all(diff(as.numeric(dates[train_idx])) == 3600),
          all(diff(as.numeric(dates[test_idx])) == 3600),
          all(diff(as.numeric(dates[c(tail(train_idx, 1), test_idx[1])])) == 3600))

# ============================================================
# 3. SAME LOG / SCALE / CENTERING AS JULIA REFERENCE
# ============================================================
y_train_raw <- y[train_idx]
y_test_raw <- y[test_idx]
train_scaled <- log(y_train_raw) / scale_factor
center_value <- median(train_scaled[seq_len(center_window)])
train_nst <- train_scaled - center_value
backtransform <- function(z) exp((z + center_value) * scale_factor)
stopifnot(isTRUE(all.equal(backtransform(train_nst), y_train_raw)))

cat("Training:", format(dates[train_idx[1]], tz = "UTC"), "to",
    format(dates[tail(train_idx, 1)], tz = "UTC"), "\n")
cat("Forecast starts:", format(dates[test_idx[1]], tz = "UTC"), "\n")
cat("Centre:", center_value, "; scale:", scale_factor, "\n")

# ============================================================
# 4. FIT 24 SEPARATE ADDITIVE MODELS (NO EXTERNAL COVARIATES)
# ============================================================
# Regress each clock hour on the SAME hour yesterday, 2 days ago,
# and a week ago. Using only these lags guarantees all predictors for
# the next 24 hours are observed at the forecast origin.
idx <- seq.int(max(lag_hours) + 1L, train_length)
train_data <- data.frame(
  target = train_nst[idx],
  lag24 = train_nst[idx - 24L],
  lag48 = train_nst[idx - 48L],
  lag168 = train_nst[idx - 168L],
  clock_hour = as.integer(format(dates[train_idx[idx]], "%H", tz = "UTC"))
)

models <- vector("list", 24L)
n_train_by_hour <- integer(24L)
fit_time <- system.time({
  for (hr in 0:23) {
    sub <- train_data[train_data$clock_hour == hr, , drop = FALSE]
    n_train_by_hour[hr + 1L] <- nrow(sub)
    if (nrow(sub) < 5L * k_spline) stop("Too little training data for hour ", hr)
    models[[hr + 1L]] <- mgcv::gam(
      target ~ s(lag24, k = k_spline, bs = "cr") +
               s(lag48, k = k_spline, bs = "cr") +
               s(lag168, k = k_spline, bs = "cr"),
      data = sub,
      family = gaussian(),
      method = "REML"
    )
    cat(sprintf("Fitted hour %02d: n=%d, residual SD=%.4f\n",
                hr, nrow(sub), sqrt(models[[hr + 1L]]$scale)))
  }
})

# ============================================================
# 5. SIMULATE ALL 168 FORECAST HOURS (INCLUDING RECURSIVE UNCERTAINTY)
# ============================================================
# Each row is a simulated future path. Use only the last 168 observed
# training observations as initial conditions. Do NOT use actual test y.
# Model parameters are held fixed; residual shocks are sampled separately
# for each simulated path and forecast hour.
set.seed(SEED)
last_lag <- max(lag_hours)
work <- matrix(NA_real_, nrow = N_DRAWS, ncol = last_lag + H)
work[, seq_len(last_lag)] <- matrix(
  rep(tail(train_nst, last_lag), each = N_DRAWS),
  nrow = N_DRAWS
)
forecast_path <- matrix(NA_real_, nrow = N_DRAWS, ncol = H)

forecast_time <- system.time({
  for (h in seq_len(H)) {
    pos <- last_lag + h
    hr <- as.integer(format(dates[test_idx[h]], "%H", tz = "UTC"))
    newdata <- data.frame(
      lag24 = work[, pos - 24L],
      lag48 = work[, pos - 48L],
      lag168 = work[, pos - 168L]
    )
    conditional_mu <- as.numeric(predict(models[[hr + 1L]], newdata = newdata))
    sigma <- sqrt(models[[hr + 1L]]$scale)
    work[, pos] <- conditional_mu + rnorm(N_DRAWS, sd = sigma)
    forecast_path[, h] <- work[, pos]
    if (!all(is.finite(work[, pos]))) {
      stop("Nonfinite simulated log forecast at horizon ", h,
           ". Inspect recursive GAM extrapolation.")
    }
  }
})

# Transform each trajectory to the original electricity-demand scale (MW).
y_pred <- exp((forecast_path + center_value) * scale_factor)
if (!all(is.finite(y_pred))) {
  stop("Nonfinite simulated MW forecasts: GAM extrapolation is unstable.")
}

# These are Monte Carlo approximations to predictive mean, median and quantiles.
fc_mean <- colMeans(y_pred)
fc_median <- apply(y_pred, 2, median)
get_q <- function(p) as.numeric(apply(y_pred, 2, quantile, probs = p,
                                       names = FALSE, type = 7))
lower80 <- get_q(.10); upper80 <- get_q(.90)
lower90 <- get_q(.05); upper90 <- get_q(.95)
lower95 <- get_q(.025); upper95 <- get_q(.975)

# ============================================================
# 6. FORECAST TABLE — MATCH MSTL REFERENCE OUTPUT COLUMNS
# ============================================================
results <- data.frame(
  timestamp = format(dates[test_idx], "%Y-%m-%d %H:%M:%S", tz = "UTC"),
  origin_id = 1L,
  horizon = seq_len(H),
  actual = y_test_raw,
  mean = fc_mean,
  median = fc_median,
  lower95 = lower95,
  upper95 = upper95,
  lower90 = lower90,
  upper90 = upper90,
  lower80 = lower80,
  upper80 = upper80,
  forecast_log = colMeans(forecast_path),
  sigma_log = apply(forecast_path, 2, sd)
)

# ============================================================
# 7. EVALUATE — IDENTICAL MAE/RMSE/COVERAGE/WIDTH FORMULAS
# ============================================================
metric_for <- function(ii, label) {
  actual <- results$actual[ii]
  pm <- results$mean[ii]
  pmed <- results$median[ii]
  data.frame(
    period = label,
    N = length(ii),
    MAE_mean = mean(abs(actual - pm)),
    RMSE_mean = sqrt(mean((actual - pm)^2)),
    MAE_median = mean(abs(actual - pmed)),
    RMSE_median = sqrt(mean((actual - pmed)^2)),
    coverage95 = mean(actual >= results$lower95[ii] & actual <= results$upper95[ii]),
    coverage90 = mean(actual >= results$lower90[ii] & actual <= results$upper90[ii]),
    coverage80 = mean(actual >= results$lower80[ii] & actual <= results$upper80[ii]),
    width95 = mean(results$upper95[ii] - results$lower95[ii]),
    width90 = mean(results$upper90[ii] - results$lower90[ii]),
    width80 = mean(results$upper80[ii] - results$lower80[ii])
  )
}
metrics <- metric_for(seq_len(H), "h=1:168")
metrics_by_day <- do.call(rbind, lapply(1:7, function(day) {
  ii <- ((day - 1L) * 24L + 1L):(day * 24L)
  metric_for(ii, paste0("day_", day))
}))
metrics_horizon <- do.call(rbind, lapply(seq_len(H), function(h) {
  metric_for(h, paste0("h=", h))
}))
cat("\n================ 7-DAY METRICS (MW) ================\n")
print(metrics, row.names = FALSE)
cat("\n================ METRICS BY DAY ================\n")
print(metrics_by_day, row.names = FALSE)
cat("\nFit time (s):", fit_time["elapsed"],
    "Forecast simulation time (s):", forecast_time["elapsed"], "\n")

# ============================================================
# 8. SAVE CSV AND FITTED OBJECTS
# ============================================================
write.csv(results, file.path(output_dir, "origin_0001.csv"), row.names = FALSE)
write.csv(metrics, file.path(output_dir, "metrics_origin_0001.csv"), row.names = FALSE)
write.csv(metrics_by_day, file.path(output_dir, "metrics_by_day_origin_0001.csv"), row.names = FALSE)
write.csv(metrics_horizon, file.path(output_dir, "metrics_by_horizon_origin_0001.csv"), row.names = FALSE)
saveRDS(list(
  model = models, timing_fit = fit_time, timing_forecast = forecast_time,
  train_start = min(dates[train_idx]), train_end = max(dates[train_idx]),
  test_start = min(dates[test_idx]), test_end = max(dates[test_idx]),
  center_value = center_value, scale_factor = scale_factor,
  N_DRAWS = N_DRAWS, lag_hours = lag_hours,
  results = results, metrics = metrics, metrics_by_day = metrics_by_day
), file.path(output_dir, "additive_origin_0001.rds"))

# ============================================================
# 9. PLOT ALL SEVEN DAYS — SAME CONTENT AS MSTL REFERENCE
# ============================================================
plot_dates <- dates[test_idx]
plot_ylim <- range(c(y_test_raw, fc_median, lower95, upper95), finite = TRUE)
pdf(file.path(output_dir, "forecast_7days_origin_0001.pdf"), width = 12, height = 5.5)
plot(plot_dates, y_test_raw, type = "n", ylim = plot_ylim,
     xlab = "Time (UTC-labelled input clock)", ylab = "Electricity demand (MW)",
     main = "Demand-only additive model - first origin, 7-day forecast")
polygon(c(plot_dates, rev(plot_dates)),
        c(lower95, rev(upper95)),
        col = adjustcolor("lightblue", alpha.f = 0.4), border = NA)
lines(plot_dates, lower95, col = "blue", lty = 3)
lines(plot_dates, upper95, col = "blue", lty = 3)
lines(plot_dates, y_test_raw, col = "red", lwd = 2)
lines(plot_dates, fc_mean, col = "blue", lwd = 2)
lines(plot_dates, fc_median, col = "darkgreen", lwd = 2, lty = 2)
legend("topright", legend = c("Actual", "Predictive mean", "Predictive median", "95% prediction interval"),
       col = c("red", "blue", "darkgreen", "blue"), lty = c(1,1,2,3),
       lwd = c(2,2,2,1), bty = "n")
dev.off()

# Separate first-day plot (helpful for assessing direct day-ahead forecasts).
pdf(file.path(output_dir, "forecast_first24_origin_0001.pdf"), width = 11, height = 5)
ii <- 1:24
plot(plot_dates[ii], y_test_raw[ii], type = "n",
     ylim = range(c(y_test_raw[ii], lower95[ii], upper95[ii])),
     xlab = "Time", ylab = "Electricity demand (MW)",
     main = "Demand-only additive model - first 24 hours")
polygon(c(plot_dates[ii], rev(plot_dates[ii])), c(lower95[ii], rev(upper95[ii])),
        col = adjustcolor("lightblue", alpha.f = 0.4), border = NA)
lines(plot_dates[ii], y_test_raw[ii], col = "red", lwd = 2)
lines(plot_dates[ii], fc_mean[ii], col = "blue", lwd = 2)
lines(plot_dates[ii], fc_median[ii], col = "darkgreen", lwd = 2, lty = 2)
legend("topright", legend = c("Actual", "Predictive mean", "Predictive median", "95% interval"),
       col = c("red", "blue", "darkgreen", "blue"), lty = c(1,1,2,3), bty = "n")
dev.off()

cat("\nSaved all files to: ", normalizePath(output_dir), "\n", sep = "")
cat("Note: all 168 intervals use recursive residual simulation; GAM parameter uncertainty is not included.\n")






