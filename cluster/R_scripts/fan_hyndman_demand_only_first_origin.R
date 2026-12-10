#!/usr/bin/env Rscript
# Demand-only, hour-specific semi-parametric additive forecasting benchmark
# Inspired by Fan & Hyndman (2012); NOT their exact published specification.
# Forecast origin and data transformation match the supplied R reference script.
# 24 models (one per clock hour), using lagged hourly demand at 24, 48, 168.
# First 24 horizons: direct forecasts, with observed lagged demand only.
# Horizons 25:168: recursive point forecasts (lagged forecasts when necessary).
# Prediction intervals are provided ONLY for horizons 1:24, based on an
# approximate Gaussian residual model on the transformed scale.

suppressPackageStartupMessages({
  library(mgcv)
  library(ggplot2)
})

# ============================================================
# 1. SETTINGS — same as supplied reference experiment
# ============================================================
data_file <- "C:/Users/Anna Fagerberg/Desktop/PROJECTS IN JULIA/DATA/AustralianElecPriceDemand202512_hourly.csv"
output_dir <- "results_fan_hyndman_demand_only"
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
# 5. FORECAST AT THIS ORIGIN
# ============================================================
# Important: work contains observed data only until the forecast
# origin; never replace future values with their actual observed y.
work <- c(train_nst, rep(NA_real_, H))
forecast_nst <- numeric(H)
sigma_conditional <- numeric(H)
first_direct <- logical(H)

for (h in seq_len(H)) {
  pos <- train_length + h
  hour <- as.integer(format(dates[test_idx[h]], "%H", tz = "UTC"))
  lag_positions <- pos - lag_hours
  stopifnot(all(lag_positions >= 1L))
  newdata <- data.frame(
    lag24 = work[pos - 24L],
    lag48 = work[pos - 48L],
    lag168 = work[pos - 168L]
  )
  if (anyNA(newdata)) stop("Missing required predictor at h=", h)
  # This is an in-sample feature-range check: extreme extrapolation
  # can still occur for recursively generated predictors.
  forecast_nst[h] <- as.numeric(predict(models[[hour + 1L]], newdata))
  sigma_conditional[h] <- sqrt(models[[hour + 1L]]$scale)
  work[pos] <- forecast_nst[h]
  first_direct[h] <- all(lag_positions <= train_length)
}
stopifnot(all(first_direct[1:24]), all(is.finite(forecast_nst)))

fc_median <- backtransform(forecast_nst)
# Approximate lognormal mean using per-hour conditional residual SD.
# For h>24, ignores recursively propagated uncertainty.
fc_mean <- exp((forecast_nst + center_value) * scale_factor +
               0.5 * (scale_factor * sigma_conditional)^2)

# First-day approximate 80%, 90%, 95% intervals (not bootstrap PIs).
# For later horizons, NA is intentional: a recursive predictive
# simulation is needed to obtain valid multi-step intervals.
interval <- function(level) {
  z <- qnorm((1 + level) / 2)
  lo <- hi <- rep(NA_real_, H)
  h1 <- seq_len(min(H, 24L))
  lo[h1] <- backtransform(forecast_nst[h1] - z * sigma_conditional[h1])
  hi[h1] <- backtransform(forecast_nst[h1] + z * sigma_conditional[h1])
  list(lower = lo, upper = hi)
}
pi80 <- interval(0.80)
pi90 <- interval(0.90)
pi95 <- interval(0.95)

# ============================================================
# 6. EVALUATE ON ORIGINAL MW SCALE
# ============================================================
results <- data.frame(
  timestamp = format(dates[test_idx], "%Y-%m-%d %H:%M:%S", tz = "UTC"),
  origin_id = 1L,
  horizon = seq_len(H),
  clock_hour = as.integer(format(dates[test_idx], "%H", tz = "UTC")),
  is_direct = first_direct,
  actual = y_test_raw,
  mean = fc_mean,
  median = fc_median,
  lower80 = pi80$lower, upper80 = pi80$upper,
  lower90 = pi90$lower, upper90 = pi90$upper,
  lower95 = pi95$lower, upper95 = pi95$upper,
  forecast_log = forecast_nst,
  sigma_log = sigma_conditional,
  abs_error_median = abs(y_test_raw - fc_median),
  sq_error_median = (y_test_raw - fc_median)^2
)

score <- function(rows, label) {
  actual <- results$actual[rows]
  mean_pred <- results$mean[rows]
  median_pred <- results$median[rows]
  data.frame(
    period = label,
    N = length(rows),
    MAE_median = mean(abs(actual - median_pred)),
    RMSE_median = sqrt(mean((actual - median_pred)^2)),
    MAE_mean = mean(abs(actual - mean_pred)),
    RMSE_mean = sqrt(mean((actual - mean_pred)^2))
  )
}
metrics <- rbind(
  score(1L, "h=1"),
  score(seq_len(min(H, 24L)), "h=1:24"),
  score(seq_len(H), paste0("h=1:", H))
)
print(metrics, row.names = FALSE)

# Confidence interval diagnostics only for h=1:24
h1 <- seq_len(min(H, 24L))
coverage <- data.frame(
  period = "h=1:24 conditional intervals",
  coverage80 = mean(y_test_raw[h1] >= pi80$lower[h1] & y_test_raw[h1] <= pi80$upper[h1]),
  coverage90 = mean(y_test_raw[h1] >= pi90$lower[h1] & y_test_raw[h1] <= pi90$upper[h1]),
  coverage95 = mean(y_test_raw[h1] >= pi95$lower[h1] & y_test_raw[h1] <= pi95$upper[h1]),
  width80 = mean(pi80$upper[h1] - pi80$lower[h1]),
  width90 = mean(pi90$upper[h1] - pi90$lower[h1]),
  width95 = mean(pi95$upper[h1] - pi95$lower[h1])
)
print(coverage, row.names = FALSE)

# ============================================================
# 7. SAVE RESULTS / FITTED MODELS
# ============================================================
write.csv(results, file.path(output_dir, "origin_0001.csv"), row.names = FALSE)
write.csv(metrics, file.path(output_dir, "metrics_origin_0001.csv"), row.names = FALSE)
write.csv(coverage, file.path(output_dir, "coverage_origin_0001.csv"), row.names = FALSE)
saveRDS(list(models = models, center_value = center_value,
             scale_factor = scale_factor, lag_hours = lag_hours,
             n_train_by_hour = n_train_by_hour, fit_time = fit_time,
             first_origin = FIRST_ORIGIN, results = results, metrics = metrics),
        file.path(output_dir, "fit_origin_0001.rds"))

plot_first_day <- ggplot(results[seq_len(min(24L, H)), ],
                         aes(x = as.POSIXct(timestamp, tz = "UTC"))) +
  geom_ribbon(aes(ymin = lower95, ymax = upper95),
              fill = "steelblue", alpha = 0.20) +
  geom_line(aes(y = actual, colour = "Actual"), linewidth = 0.8) +
  geom_line(aes(y = median, colour = "Median forecast"), linewidth = 0.8) +
  labs(title = "Demand-only additive models: first 24 hours",
       x = "Time (UTC-labelled input clock)", y = "Demand (MW)", colour = NULL) +
  theme_minimal()
ggsave(file.path(output_dir, "first_day_forecast.pdf"),
       plot_first_day, width = 10, height = 5)
cat("\nSaved files to:", normalizePath(output_dir), "\n")
cat("24-hour forecasts are direct; horizons 25+ use recursive input forecasts.\n")
