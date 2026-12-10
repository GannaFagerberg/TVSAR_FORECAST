
# ============================================================
# MSARIMA - AUSTRALIAN ELECTRICITY DEMAND
# First forecast origin - no rolling origins yet
# ============================================================
library(smooth)
library(forecast)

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

train_length   <- 43200L
H              <- 168L
origin_spacing <- 168L
n_selection    <- 20L
n_origins      <- 52L

# Data transformation
log_transform <- TRUE
scale_factor  <- 1.0

center_mode   <- "first30median"
center_window <- 30L

# Fixed Fourier orders
K24  <- 10L
K168 <- 5L

# ARIMA candidate orders
p_grid <- 0:4
d_grid <- 0:1
q_grid <- 0:4

# Model selection settings
selection_ic      <- "aicc"
use_stepwise      <- TRUE
use_approximation <- TRUE

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

stopifnot(file.exists(data_file))

df <- read.csv(
  data_file,
  stringsAsFactors = FALSE
)

stopifnot(series_name %in% names(df))

date_candidates <- c(
  "timestamp", "datetime", "date_time",
  "DateTime", "Timestamp", "date", "Date"
)

date_col <- intersect(date_candidates, names(df))

if (length(date_col) == 0L) {
  stop("Timestamp column not identified.")
}

date_col <- date_col[1L]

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
y     <- y[ord]

stopifnot(
  !anyNA(y),
  all(is.finite(y)),
  all(y > 0),
  !anyDuplicated(dates)
)

# ------------------------------------------------------------
# 3. DEFINE MODEL SELECTION SAMPLE
# ------------------------------------------------------------

train_start <- as.POSIXct(
  TRAIN_START,
  tz = "UTC"
)

first_origin <- as.POSIXct(
  FIRST_ORIGIN,
  tz = "UTC"
)

# Explicitly compute all 52 forecast origins
origin_times <- first_origin +
  (0:(n_origins - 1L)) * origin_spacing * 3600

# Last selection origin and first evaluation origin
origin20 <- origin_times[n_selection]
origin21 <- origin_times[n_selection + 1L]

# Last observation covered by the selection period
selection_end <- origin20 + (H - 1L) * 3600

# Initial training sample start
first_origin_idx <- match(first_origin, dates)

stopifnot(!is.na(first_origin_idx))

train_start_idx <- first_origin_idx - train_length

# End of enlarged training sample
selection_end_idx <- match(selection_end, dates)

stopifnot(
  !is.na(selection_end_idx),
  train_start_idx >= 1L,
  selection_end_idx <= length(y)
)

# Enlarged training sample
train_idx <- seq.int(
  train_start_idx,
  selection_end_idx
)

expected_length <- train_length +
  (n_selection - 1L) * origin_spacing + H

stopifnot(
  min(train_idx) >= 1L,
  max(train_idx) <= length(y),
  dates[train_idx[1L]] == train_start,
  length(train_idx) == expected_length,
  max(dates[train_idx]) == origin21 - 3600
)

# Verify regular hourly grid
stopifnot(
  all(diff(as.numeric(dates[train_idx])) == 3600)
)

y_train_raw <- y[train_idx]
dates_train <- dates[train_idx]

# ------------------------------------------------------------
# 3B. PRINT EXACT MODEL SELECTION DESIGN
# ------------------------------------------------------------

cat("\n============================================\n")
cat("DHR MODEL SELECTION SAMPLE\n")
cat("============================================\n")

cat("Training start:       ",
    format(min(dates_train)), "\n")

cat("Initial origin:       ",
    format(first_origin), "\n")

cat("Origin 20 start:      ",
    format(origin20), "\n")

cat("Origin 20 end:        ",
    format(selection_end), "\n")

cat("Origin 21 start:      ",
    format(origin21), "\n")

cat("Training end:         ",
    format(max(dates_train)), "\n")

cat("Initial sample size:  ",
    train_length, "\n")

cat("Additional obs.:      ",
    length(train_idx) - train_length, "\n")

cat("Total sample size:    ",
    length(y_train_raw), "\n")

cat("Daily Fourier order:  ",
    K24, "\n")

cat("Weekly Fourier order: ",
    K168, "\n")

cat("============================================\n")

# ------------------------------------------------------------
# 4. SAME TRANSFORMATION AS JULIA
# ------------------------------------------------------------

if (log_transform) {
  y_train_log <- log(y_train_raw)
} else {
  y_train_log <- y_train_raw
}

# Scale
y_train_scaled <- y_train_log / scale_factor

# Median of the first 30 training observations
stopifnot(
  center_mode == "first30median",
  length(y_train_scaled) >= center_window
)

center_value <- median(
  y_train_scaled[seq_len(center_window)]
)

# Center
train_nst <- y_train_scaled - center_value

cat("\n============================================\n")
cat("DATA TRANSFORMATION\n")
cat("============================================\n")

cat("Log transformation:", log_transform, "\n")
cat("Center mode:       ", center_mode, "\n")
cat("Center value:      ", center_value, "\n")
cat("Scale factor:      ", scale_factor, "\n")
cat("Training length:   ", length(train_nst), "\n")

# Verify transformation
reconstructed <- (train_nst + center_value) * scale_factor

if (log_transform) {
  reconstructed <- exp(reconstructed)
}

stopifnot(
  isTRUE(all.equal(reconstructed, y_train_raw))
)

length(train_nst)
# ------------------------------------------------------------
# 5. FIT MSARIMA
# ------------------------------------------------------------

selected_orders_454 <- list(
  ar = c(1, 1, 1),
  i  = c(1, 0, 1),
  #ma = c(4, 5, 4)
)

timing_auto <- system.time({
  model_auto <- auto.msarima(
    train_nst,
    orders = list(
      ar = c(3, 3, 3),
      i  = c(1, 1, 1),
      ma = c(3, 3, 3)
    ),
    initial = "backcasting",
    bounds = "admissible",
    loss = "likelihood",
    ic = "BIC",
    lags = c(1, 24, 168),
    combine = TRUE,
    holdout = FALSE
  )
})


print(model_auto)
print(timing_auto)# 367.08 

cat("Automatic model selection time (mins):",
    timing_auto["elapsed"]/60, "\n")




# ------------------------------------------------------------
# 6. FORECAST: 95%, 90%, 80% PREDICTION INTERVALS
# ------------------------------------------------------------

fc95 <- forecast(
  ourModel,
  h = H,
  interval = "prediction",
  level = 0.95
)


fc90 <- forecast(
  ourModel,
  h = H,
  interval = "prediction",
  level = 0.90
)

fc80 <- forecast(
  ourModel,
  h = H,
  interval = "prediction",
  level = 0.80
)

# Forecast on centered, scaled log scale
mu <- as.numeric(fc95$mean)

# Prediction interval bounds on transformed scale
lower95 <- as.numeric(fc95$lower)
upper95 <- as.numeric(fc95$upper)

lower90 <- as.numeric(fc90$lower)
upper90 <- as.numeric(fc90$upper)

lower80 <- as.numeric(fc80$lower)
upper80 <- as.numeric(fc80$upper)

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
  main = "MSARIMA - First forecast origin"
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
