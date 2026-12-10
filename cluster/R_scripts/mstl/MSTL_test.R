
# ============================================================
# MSARIMA - AUSTRALIAN ELECTRICITY DEMAND
# First forecast origin - no rolling origins yet
# ============================================================
library(smooth)
library(forecast)
library(ggplot2)

getwd()
# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------

data_file <- "C:/Users/Anna Fagerberg/Desktop/PROJECTS IN JULIA/DATA/AustralianElecPriceDemand202512_hourly.csv"

stopifnot(file.exists(data_file))

df <- read.csv(data_file, stringsAsFactors = FALSE)

names(df)
head(df)

output_dir <- "results_msarima"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

series_name <- "demand_VIC"

TRAIN_START  <- "2015-03-15 08:00:00"
FIRST_ORIGIN <- "2020-02-17 08:00:00"

train_length <- 43200
H <- 168

log_transform <- TRUE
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

stopifnot(!anyNA(y), all(y > 0))
stopifnot(!anyDuplicated(dates))

# ------------------------------------------------------------
# 3. EXACT JULIA TRAIN / TEST SPLIT
# ------------------------------------------------------------

train_start <- as.POSIXct(TRAIN_START, tz = "UTC")
first_origin <- as.POSIXct(FIRST_ORIGIN, tz = "UTC")

origin_idx <- match(first_origin, dates)

stopifnot(!is.na(origin_idx))

train_idx <- (origin_idx - train_length):(origin_idx - 1L)
test_idx  <- origin_idx:(origin_idx + H - 1L)

stopifnot(
  min(train_idx) >= 1L,
  max(test_idx) <= length(y),
  dates[train_idx[1]] == train_start,
  length(train_idx) == train_length,
  length(test_idx) == H
)

# Check hourly observations
stopifnot(all(diff(as.numeric(dates[train_idx])) == 3600))
stopifnot(all(diff(as.numeric(dates[test_idx])) == 3600))

y_train_raw <- y[train_idx]
y_test_raw  <- y[test_idx]

dates_train <- dates[train_idx]
dates_test  <- dates[test_idx]

cat("Training:", format(min(dates_train)),
    "to", format(max(dates_train)), "\n")

cat("Test:", format(min(dates_test)),
    "to", format(max(dates_test)), "\n")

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
    exp((train_nst + center_value) * scale_factor),
    y_train_raw
  ))
)

# ------------------------------------------------------------
# 5. FIT MSTL
# ------------------------------------------------------------

y_msts <- msts(
  train_nst,
  seasonal.periods = c(24, 168)
)

timing_mstl <- system.time({
  
  fit_MSTL <- mstl(y_msts)
  
})

cat("MSTL fitting time:",
    timing_mstl["elapsed"], "seconds\n")

# Plot decomposition
autoplot(fit_MSTL) +
  ggtitle("MSTL Decomposition")


# ------------------------------------------------------------
# 5B. FORECAST MSTL
# ------------------------------------------------------------

timing_forecast <- system.time({
  
  fc_mstl <- forecast(
    fit_MSTL,
    h = H,
    level = c(80, 90, 95)
  )
  
})

cat("MSTL forecasting time:",
    timing_forecast["elapsed"], "seconds\n")

# Total time
timing_total <- timing_mstl["elapsed"] +
  timing_forecast["elapsed"]

cat("Total MSTL time:",
    timing_total, "seconds\n")


# ------------------------------------------------------------
# 6. EXTRACT MSTL FORECASTS
# ------------------------------------------------------------

mu <- as.numeric(fc_mstl$mean)

lower95 <- as.numeric(fc_mstl$lower[, "95%"])
upper95 <- as.numeric(fc_mstl$upper[, "95%"])

lower90 <- as.numeric(fc_mstl$lower[, "90%"])
upper90 <- as.numeric(fc_mstl$upper[, "90%"])

lower80 <- as.numeric(fc_mstl$lower[, "80%"])
upper80 <- as.numeric(fc_mstl$upper[, "80%"])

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

mae_mean <- mean(
  abs(y_test_raw - fc_mean_original)
)

rmse_mean <- sqrt(mean(
  (y_test_raw - fc_mean_original)^2
))

mae_median <- mean(
  abs(y_test_raw - fc_median_original)
)

rmse_median <- sqrt(mean(
  (y_test_raw - fc_median_original)^2
))

# Empirical coverage
coverage95 <- mean(
  y_test_raw >= lower95_original &
    y_test_raw <= upper95_original
)

coverage90 <- mean(
  y_test_raw >= lower90_original &
    y_test_raw <= upper90_original
)

coverage80 <- mean(
  y_test_raw >= lower80_original &
    y_test_raw <= upper80_original
)

# Average prediction interval width
width95 <- mean(upper95_original - lower95_original)
width90 <- mean(upper90_original - lower90_original)
width80 <- mean(upper80_original - lower80_original)

metrics <- data.frame(
  MAE_mean = mae_mean,
  RMSE_mean = rmse_mean,
  MAE_median = mae_median,
  RMSE_median = rmse_median,
  coverage95 = coverage95,
  coverage90 = coverage90,
  coverage80 = coverage80,
  width95 = width95,
  width90 = width90,
  width80 = width80
)

print(metrics)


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
  sigma_log = sigma_h
)

# Save forecast table
write.csv(
  results,
  file.path(output_dir, "msarima_origin_0001.csv"),
  row.names = FALSE
)

# Save evaluation metrics
write.csv(
  metrics,
  file.path(output_dir, "msarima_metrics_0001.csv"),
  row.names = FALSE
)

# Save full fitted model and results
saveRDS(
  list(
    model = ourModel,
    timing = timing_auto,
    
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
  file.path(output_dir, "msarima_origin_0001.rds")
)


# ------------------------------------------------------------
# 10. PLOT: ACTUAL, MEAN, MEDIAN, 95% PI
# ------------------------------------------------------------

ylim_all <- range(
  c(
    y_test_raw,
    #fc_mean_original,
    fc_median_original,
    lower95_original,
    upper95_original
  ),
  finite = TRUE
)

plot(
  dates_test, y_test_raw,
  type = "n",
  ylim = ylim_all,
  xlab = "Time",
  ylab = "Electricity demand",
  main = "MSARIMA - First forecast origin",
  #xlim=c(0,24)
)

# Shaded 95% prediction interval
polygon(
  x = c(dates_test, rev(dates_test)),
  y = c(lower95_original, rev(upper95_original)),
  col = adjustcolor("lightblue", alpha.f = 0.4),
  border = NA
)

# Lower / upper interval boundaries
lines(
  dates_test, lower95_original,
  col = "blue", lty = 3, lwd = 1
)

lines(
  dates_test, upper95_original,
  col = "blue", lty = 3, lwd = 1
)

# Actual demand
lines(
  dates_test, y_test_raw,
  col = "red", lwd = 2
)

# Predictive mean
lines(
  dates_test, fc_mean_original,
  col = "blue", lwd = 2
)

# Predictive median
lines(
  dates_test, fc_median_original,
  col = "darkgreen",
  lwd = 2,
  lty = 2
)

legend(
  "topright",
  legend = c(
    "Actual",
    "Predictive mean",
    "Predictive median",
    "95% prediction interval"
  ),
  col = c("red", "blue", "darkgreen", "blue"),
  lty = c(1, 1, 2, 3),
  lwd = c(2, 2, 2, 1),
  bty = "n"
)
