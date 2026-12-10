
# ============================================================
# MSTL-NAIVE (DAILY AND WEEKLY, s = 24, 168) - AUSTRALIAN ELECTRICITY DEMAND
# Rolling evaluation: original origins 21–52
# ============================================================
library(forecast)

# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------

data_file <- "C:/Users/Anna Fagerberg/Desktop/PROJECTS IN JULIA/DATA/AustralianElecPriceDemand202512_hourly.csv"

seasonal_periods <- c(24L, 168L)
origins <- 21:52
origin_spacing <- 168L
model_name <- "mstl_naive"
output_dir <- paste0("results_", model_name, "_21_52")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

series_name <- "demand_VIC"

TRAIN_START  <- "2015-03-15 08:00:00"
FIRST_ORIGIN <- "2020-02-17 08:00:00"

train_length <- 43200
H <- 168

log_transform <- TRUE  # Required for the lognormal back-transformation below
scale_factor  <- 1.0

center_mode   <- "first30median"
center_window <- 30

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

stopifnot(file.exists(data_file))

df <- read.csv(data_file, stringsAsFactors = FALSE)

print(names(df))
print(head(df))

stopifnot(series_name %in% names(df))

# Detect timestamp column
date_candidates <- c(
  "timestamp", "datetime", "date_time",
  "DateTime", "Timestamp", "date", "Date"
)

date_col <- intersect(date_candidates, names(df))

if (length(date_col) == 0) {
  stop("Timestamp column not identified; inspect names(df).")
}

date_col <- date_col[1]

# UTC avoids daylight-saving adjustments to the hourly grid
dates <- as.POSIXct(
  df[[date_col]],
  tz = "UTC",
  tryFormats = c(
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%OS"
  )
)

stopifnot(!anyNA(dates))

y <- as.numeric(df[[series_name]])

# Sort chronologically
ord <- order(dates)
dates <- dates[ord]
y <- y[ord]

stopifnot(all(is.finite(y)), all(y > 0))
stopifnot(!anyDuplicated(dates))

# ------------------------------------------------------------
# 3. EXACT ROLLING DESIGN AND EVALUATION FUNCTION
# ------------------------------------------------------------
first_origin <- as.POSIXct(FIRST_ORIGIN, tz = "UTC")
train_start <- as.POSIXct(TRAIN_START, tz = "UTC")
first_origin_idx <- match(first_origin, dates)
stopifnot(!is.na(first_origin_idx), first_origin_idx > train_length,
          dates[first_origin_idx - train_length] == train_start)

# Identical function for per-origin, pooled and per-horizon metrics.
evaluate <- function(d) {
  stopifnot(nrow(d) > 0L)
  out <- data.frame(
    MAE_mean = mean(abs(d$actual - d$mean)),
    RMSE_mean = sqrt(mean((d$actual - d$mean)^2)),
    MAE_median = mean(abs(d$actual - d$median)),
    RMSE_median = sqrt(mean((d$actual - d$median)^2))
  )
  for (lev in c(95, 90, 80)) {
    lo <- d[[paste0("lower", lev)]]
    hi <- d[[paste0("upper", lev)]]
    out[[paste0("coverage", lev)]] <- mean(d$actual >= lo & d$actual <= hi)
    out[[paste0("width", lev)]] <- mean(hi - lo)
  }
  out[, c("MAE_mean", "RMSE_mean", "MAE_median", "RMSE_median",
          "coverage95", "coverage90", "coverage80", "width95", "width90", "width80")]
}

all_results <- vector("list", length(origins))
all_metrics <- vector("list", length(origins))
for (i in seq_along(origins)) {
  o <- origins[i]
  expected_origin <- first_origin + (o - 1L) * origin_spacing * 3600
  origin_idx <- first_origin_idx + (o - 1L) * origin_spacing
  stopifnot(origin_idx > train_length, origin_idx + H - 1L <= length(y),
            dates[origin_idx] == expected_origin)
  train_idx <- (origin_idx - train_length):(origin_idx - 1L)
  test_idx <- origin_idx:(origin_idx + H - 1L)
  stopifnot(length(train_idx) == train_length, length(test_idx) == H,
            all(diff(as.numeric(dates[c(train_idx, test_idx)])) == 3600))
  y_train_raw <- y[train_idx]
  y_test_raw <- y[test_idx]
  dates_train <- dates[train_idx]
  dates_test <- dates[test_idx]
  cat(sprintf("\nOrigin %04d: %s | training: %s to %s\n", o,
              format(min(dates_test)), format(min(dates_train)), format(max(dates_train))))
  # ------------------------------------------------------------
  # 4. SAME TRANSFORMATION AS JULIA
  # ------------------------------------------------------------
  
  if (log_transform) {
    y_train_log <- log(y_train_raw)
    y_test_log  <- log(y_test_raw)
  } else {
    y_train_log <- y_train_raw
    y_test_log  <- y_test_raw
  }
  
  # Scale first
  y_train_scaled <- y_train_log / scale_factor
  y_test_scaled  <- y_test_log / scale_factor
  
  # Median of FIRST 30 training observations
  center_value <- median(
    y_train_scaled[1:center_window]
  )
  
  # Center both training and test using the SAME median
  train_nst <- y_train_scaled - center_value
  test_nst  <- y_test_scaled - center_value
  
  cat("Center value =", center_value, "\n")
  cat("Scale factor =", scale_factor, "\n")
  
  # Verify transformation
  stopifnot(
    isTRUE(all.equal(
      if (log_transform) exp((train_nst + center_value) * scale_factor) else (train_nst + center_value) * scale_factor,
      y_train_raw
    ))
  )
  
  # ------------------------------------------------------------
  # 5. MSTL DECOMPOSITION AND NAIVE FORECAST
  # ------------------------------------------------------------
  
  y_msts <- forecast::msts(train_nst, seasonal.periods = seasonal_periods)
  
  timing_mstl <- system.time({
    fit_MSTL <- forecast::mstl(y_msts)
  })
  
  timing_forecast <- system.time({
    fc_mstl_naive <- forecast::forecast(
      fit_MSTL, method = "naive", h = H,
      level = c(80, 90, 95), bootstrap = FALSE
    )
  })
  
  timing_total <- timing_mstl["elapsed"] + timing_forecast["elapsed"]
  cat("Forecast method:", fc_mstl_naive$method, "\n")
  cat("MSTL decomposition time:", timing_mstl["elapsed"], "seconds\n")
  cat("NAIVE forecasting time:", timing_forecast["elapsed"], "seconds\n")
  cat("Total MSTL-NAIVE time:", timing_total, "seconds\n")
  
  # ------------------------------------------------------------
  # 6. EXTRACT MSTL-NAIVE FORECASTS
  # ------------------------------------------------------------
  
  mu <- as.numeric(fc_mstl_naive$mean)
  
  lower95 <- as.numeric(fc_mstl_naive$lower[, "95%"])
  upper95 <- as.numeric(fc_mstl_naive$upper[, "95%"])
  
  lower90 <- as.numeric(fc_mstl_naive$lower[, "90%"])
  upper90 <- as.numeric(fc_mstl_naive$upper[, "90%"])
  
  lower80 <- as.numeric(fc_mstl_naive$lower[, "80%"])
  upper80 <- as.numeric(fc_mstl_naive$upper[, "80%"])
  
  stopifnot(
    length(mu) == H,
    length(lower95) == H,
    length(upper95) == H,
    length(lower90) == H,
    length(upper90) == H,
    length(lower80) == H,
    length(upper80) == H
  )
  # ------------------------------------------------------------
  # 7. TRANSFORM BACK TO ORIGINAL SCALE
  # ------------------------------------------------------------
  
  stopifnot(log_transform, scale_factor > 0)
  
  # Assuming Gaussian predictive distribution on log scale
  # Estimate forecast standard deviation from 95% PI
  
  sigma_h <- (upper95 - lower95) /
    (2 * qnorm(0.975))
  
  # Original-scale predictive median
  fc_median_original <- exp(
    (mu + center_value) * scale_factor
  )
  
  # Original-scale predictive mean (lognormal correction)
  fc_mean_original <- exp(
    (mu + center_value) * scale_factor +
      0.5 * (scale_factor * sigma_h)^2
  )
  
  # 95% prediction interval
  lower95_original <- exp(
    (lower95 + center_value) * scale_factor
  )
  upper95_original <- exp(
    (upper95 + center_value) * scale_factor
  )
  
  # 90% prediction interval
  lower90_original <- exp(
    (lower90 + center_value) * scale_factor
  )
  upper90_original <- exp(
    (upper90 + center_value) * scale_factor
  )
  
  # 80% prediction interval
  lower80_original <- exp(
    (lower80 + center_value) * scale_factor
  )
  upper80_original <- exp(
    (upper80 + center_value) * scale_factor
  )
  
  
  # ------------------------------------------------------------
  # 8. EVALUATE
  # ------------------------------------------------------------
  
  # ------------------------------------------------------------
  # 9. SAVE RESULTS
  # ------------------------------------------------------------
  
  dir.create(
    output_dir,
    recursive = TRUE,
    showWarnings = FALSE
  )
  
  results <- data.frame(
    timestamp = dates_test,
    horizon = seq_len(H),
    actual = y_test_raw,
    
    mean = fc_mean_original,
    median = fc_median_original,
    
    lower95 = lower95_original,
    upper95 = upper95_original,
    
    lower90 = lower90_original,
    upper90 = upper90_original,
    
    lower80 = lower80_original,
    upper80 = upper80_original,
    
    forecast_log = mu,
    sigma_log = sigma_h,
    origin = o,
    center_value = center_value,
    scale_factor = scale_factor,
    mu_log_raw = (mu + center_value) * scale_factor,
    sigma_log_raw = sigma_h * scale_factor
  )
  
  # Verify the decomposition-based point forecast and symmetric intervals.
  adjusted <- as.numeric(forecast::seasadj(fit_MSTL))
  mu_check <- tail(adjusted, 1L) +
    rep(tail(fit_MSTL[, "Seasonal24"], 24L), length.out = H) +
    rep(tail(fit_MSTL[, "Seasonal168"], 168L), length.out = H)
  stopifnot(isTRUE(all.equal(mu, as.numeric(mu_check), tolerance = 1e-8)),
            isTRUE(all.equal(mu - lower95, upper95 - mu, tolerance = 1e-8)))
  stopifnot(all(is.finite(as.matrix(results[, setdiff(names(results), "timestamp")]))),
            all(sigma_h > 0))
  
  # Save forecast table
  write.csv(
    results,
    file.path(output_dir, paste0(model_name, sprintf("_origin_%04d.csv", o))),
    row.names = FALSE
  )
  
  metrics <- cbind(origin = o, evaluate(results),
                   decomposition_seconds = unname(timing_mstl["elapsed"]),
                   forecast_seconds = unname(timing_forecast["elapsed"]),
                   total_seconds = unname(timing_total))
  # Save evaluation metrics
  write.csv(
    metrics,
    file.path(output_dir, paste0(model_name, sprintf("_metrics_%04d.csv", o))),
    row.names = FALSE
  )
  
  # Save full fitted model and results
  saveRDS(
    list(
      model = fc_mstl_naive$model,
      forecast = fc_mstl_naive,
      origin = o,
      seasonal_periods = seasonal_periods,
      decomposition = fit_MSTL,
      timing_mstl = timing_mstl,
      timing_total = timing_total,
      timing = timing_forecast,
      
      train_start = min(dates_train),
      train_end = max(dates_train),
      test_start = min(dates_test),
      test_end = max(dates_test),
      
      center_value = center_value,
      scale_factor = scale_factor,
      
      results = results,
      metrics = metrics,
      
      forecast_log = mu,
      sigma_log = sigma_h
    ),
    file.path(output_dir, paste0(model_name, sprintf("_origin_%04d.rds", o)))
  )
  
  
  
  all_results[[i]] <- results
  all_metrics[[i]] <- metrics
}

# ------------------------------------------------------------
# 10. POOLED AND HORIZON-SPECIFIC EVALUATION
# ------------------------------------------------------------
pooled <- do.call(rbind, all_results)
origin_metrics <- do.call(rbind, all_metrics)
stopifnot(nrow(pooled) == length(origins) * H,
          !anyDuplicated(pooled[, c("origin", "horizon")]),
          all(table(pooled$horizon) == length(origins)))
global_metrics <- cbind(n_origins = length(origins), n_forecasts = nrow(pooled),
                        evaluate(pooled))
horizon_metrics <- do.call(rbind, lapply(seq_len(H), function(h) {
  d <- pooled[pooled$horizon == h, ]
  cbind(horizon = h, n_origins = nrow(d), evaluate(d))
}))
write.csv(pooled, file.path(output_dir, "mstl_naive_forecasts_21_52.csv"), row.names = FALSE)
write.csv(origin_metrics, file.path(output_dir, "mstl_naive_origin_metrics_21_52.csv"), row.names = FALSE)
write.csv(global_metrics, file.path(output_dir, "mstl_naive_global_metrics_21_52.csv"), row.names = FALSE)
write.csv(horizon_metrics, file.path(output_dir, "mstl_naive_horizon_metrics_21_52.csv"), row.names = FALSE)
cat("\nGLOBAL METRICS — ORIGINS 21–52\n")
print(global_metrics, row.names = FALSE)

# ------------------------------------------------------------
# 11. HORIZON-SPECIFIC PLOTS (PNG AND RSTUDIO)
# ------------------------------------------------------------
plot_metrics <- function() {
  old <- par(mfrow = c(2, 2), mar = c(4, 4.5, 3, 1))
  on.exit(par(old))
  d <- horizon_metrics
  h <- d$horizon
  cols <- c("#2166AC", "#B2182B", "#238443")
  point_plot <- function(metric) {
    vals <- as.matrix(d[, paste0(metric, c("_median", "_mean"))])
    matplot(h, vals, type = "l", lty = c(1, 2), lwd = 1.5,
            col = cols[1:2], xlab = "Forecast horizon (hours)",
            ylab = paste0(metric, " (MW)"), main = metric)
    legend("topleft", c("Median", "Mean"), col = cols[1:2],
           lty = c(1, 2), bty = "n", cex = 0.8)
  }
  point_plot("MAE")
  point_plot("RMSE")
  matplot(h, as.matrix(d[, paste0("coverage", c(95, 90, 80))]),
          type = "l", lty = 1, col = cols, ylim = c(0, 1),
          xlab = "Forecast horizon (hours)", ylab = "Coverage", main = "Empirical coverage")
  abline(h = c(.95, .90, .80), col = cols, lty = 3)
  legend("bottomleft", c("95%", "90%", "80%"), col = cols, lty = 1, bty = "n")
  matplot(h, as.matrix(d[, paste0("width", c(95, 90, 80))]),
          type = "l", lty = 1, col = cols,
          xlab = "Forecast horizon (hours)", ylab = "Width (MW)", main = "Mean interval width")
  legend("topleft", c("95%", "90%", "80%"), col = cols, lty = 1, bty = "n")
}
png(file.path(output_dir, "mstl_naive_horizon_metrics_21_52.png"),
    width = 1800, height = 1300, res = 160)
plot_metrics()
dev.off()
if (interactive()) plot_metrics()
writeLines(capture.output(sessionInfo()), file.path(output_dir, "session_info.txt"))
cat("\nResults saved to:", normalizePath(output_dir), "\n")
####################3
##########################3

# install.packages("scoringRules")
library(scoringRules)

# ============================================================
# CRPS AND 95% INTERVAL SCORE
# ============================================================

# CRPS for lognormal predictive distribution
pooled$CRPS <- scoringRules::crps_lnorm(
  y = pooled$actual,
  meanlog = pooled$mu_log_raw,
  sdlog = pooled$sigma_log_raw
)

# 95% interval score (Winkler score)
alpha <- 0.05

pooled$IS95 <-
  (pooled$upper95 - pooled$lower95) +
  (2 / alpha) * pmax(pooled$lower95 - pooled$actual, 0) +
  (2 / alpha) * pmax(pooled$actual - pooled$upper95, 0)

summary_global <- data.frame(
  Model = "MSTL-NAIVE",
  MAE_MW = mean(abs(pooled$actual - pooled$median)),
  RMSE_MW = sqrt(mean((pooled$actual - pooled$median)^2)),
  Coverage95 = mean(
    pooled$actual >= pooled$lower95 &
      pooled$actual <= pooled$upper95
  ),
  Width95 = mean(pooled$upper95 - pooled$lower95),
  IS95 = mean(pooled$IS95),
  CRPS_MW = mean(pooled$CRPS)
)

print(summary_global, row.names = FALSE, digits = 6)

summary_horizon <- aggregate(
  cbind(CRPS, IS95) ~ horizon,
  data = pooled,
  FUN = mean
)

head(summary_horizon)



summary_horizon <- aggregate(
  cbind(CRPS, IS95) ~ horizon,
  data = pooled,
  FUN = mean
)

head(summary_horizon)

# CRPS
plot(
  summary_horizon$horizon,
  summary_horizon$CRPS,
  type = "l",
  lwd = 2,
  col = "blue",
  xlab = "Forecast horizon (hours)",
  ylab = "CRPS (MW)",
  main = "MSTL-NAIVE: CRPS"
)

# 95% interval score
plot(
  summary_horizon$horizon,
  summary_horizon$IS95,
  type = "l",
  lwd = 2,
  col = "blue",
  xlab = "Forecast horizon (hours)",
  ylab = "Interval score (MW)",
  main = "MSTL-NAIVE: 95% interval score"
)

write.csv(
  summary_global,
  file.path(output_dir, "mstl_naive_probabilistic_global_21_52.csv"),
  row.names = FALSE
)

write.csv(
  summary_horizon,
  file.path(output_dir, "mstl_naive_probabilistic_horizon_21_52.csv"),
  row.names = FALSE
)

write.csv(
  pooled,
  file.path(output_dir, "mstl_naive_forecasts_with_scores_21_52.csv"),
  row.names = FALSE
)


