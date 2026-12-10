# ============================================================
# DHR - AUSTRALIAN ELECTRICITY DEMAND
#
# Model selection on the enlarged training sample:
#   Initial training sample: 43,200 observations
#   Additional selection observations: 20 x 168
#   Total selection sample: 46,560 observations
#
# Fixed Fourier orders:
#   Daily:  K24  = 3
#   Weekly: K168 = 5
#
# Automatic ARIMA error specification selection by AICc
# Test forecast at origin 21, H = 168 hours
# ============================================================

library(fable)
library(fabletools)
library(tsibble)
library(dplyr)
library(distributional)
library(ggplot2)

# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------

data_file <- "C:/Users/Anna Fagerberg/Desktop/PROJECTS IN JULIA/DATA/AustralianElecPriceDemand202512_hourly.csv"

output_dir <- "results_dhr_model_selection"

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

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

c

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

# ------------------------------------------------------------
# 5. CONSTRUCT TRAINING TSIBBLE
# ------------------------------------------------------------

train_tsibble <- tsibble(
  timestamp = dates_train,
  value = train_nst,
  index = timestamp
)

stopifnot(
  nrow(train_tsibble) == expected_length,
  max(train_tsibble$timestamp) == origin21 - 3600
)

print(train_tsibble)

# ------------------------------------------------------------
# 6. FIT DHR AND SELECT ARIMA(p,d,q) ERRORS BY AICc
# ------------------------------------------------------------

cat("\n============================================\n")
cat("DHR MODEL SELECTION\n")
cat("============================================\n")

fit_start <- proc.time()["elapsed"]

K24   <- 10
K168  <- 5
K8736 <- 3

fit_DHR <- train_tsibble %>%
  model(
    DHR = ARIMA(
      value ~ 1 +
        fourier(period = 24, K = K24) +
        fourier(period = 168, K = K168) +
        fourier(period = 8736, K = K8736)
        pdq(
          p = p_grid,
          d = d_grid,
          q = q_grid
        ) +
        PDQ(0, 0, 0),
      ic = selection_ic,
      stepwise = use_stepwise,
      approximation = use_approximation
    )
  )

fit_seconds <- as.numeric(
  proc.time()["elapsed"] - fit_start
)

# ------------------------------------------------------------
# 6B. REPORT SELECTED MODEL
# ------------------------------------------------------------

cat("\nFitted DHR with fixed Fourier orders:",
    K24, K168, "\n")

print(fit_DHR)

# Full model report
report(fit_DHR)

# Model fit statistics
model_info <- glance(fit_DHR)

print(model_info)

# Estimated coefficients
model_coefficients <- tidy(fit_DHR)

print(model_coefficients)

# Timing
cat("\nModel selection and estimation time:\n")

cat("Seconds:", fit_seconds, "\n")
cat("Minutes:", fit_seconds / 60, "\n")

# ------------------------------------------------------------
# 6C. SAVE SELECTED MODEL AND MODEL INFORMATION
# ------------------------------------------------------------

# Remove list columns containing AR and MA roots
model_info_csv <- model_info %>%
  select(-any_of(c("ar_roots", "ma_roots")))

write.csv(
  as.data.frame(model_info_csv),
  file.path(
    output_dir,
    "dhr_model_selection_extended.csv"
  ),
  row.names = FALSE
)

# Save estimated coefficients and standard errors
write.csv(
  as.data.frame(model_coefficients),
  file.path(
    output_dir,
    "dhr_selected_coefficients.csv"
  ),
  row.names = FALSE
)

# Save complete fitted model
saveRDS(
  fit_DHR,
  file.path(
    output_dir,
    "dhr_selected_model.rds"
  )
)

# Save model report
capture.output(
  report(fit_DHR),
  file = file.path(
    output_dir,
    "dhr_selected_model_report.txt"
  )
)

# ------------------------------------------------------------
# 7. DEFINE TEST SAMPLE AT ORIGIN 21
# ------------------------------------------------------------

origin_id <- n_selection + 1L

test_start <- origin_times[origin_id]

test_start_idx <- match(test_start, dates)

stopifnot(!is.na(test_start_idx))

test_idx <- test_start_idx + (0:(H - 1L))

stopifnot(
  min(test_idx) >= 1L,
  max(test_idx) <= length(y)
)

dates_test <- dates[test_idx]
y_test_raw <- y[test_idx]

# Verify test sample
stopifnot(
  length(dates_test) == H,
  length(y_test_raw) == H,
  all(diff(as.numeric(dates_test)) == 3600),
  min(dates_test) == max(dates_train) + 3600
)

# Transform test observations using training transformation
if (log_transform) {
  y_test_log <- log(y_test_raw)
} else {
  y_test_log <- y_test_raw
}

test_nst <- y_test_log / scale_factor - center_value

cat("\n============================================\n")
cat("TEST FORECAST SAMPLE\n")
cat("============================================\n")

cat("Forecast origin:", origin_id, "\n")

cat("Training end:   ",
    format(max(dates_train)), "\n")

cat("Forecast start: ",
    format(min(dates_test)), "\n")

cat("Forecast end:   ",
    format(max(dates_test)), "\n")

cat("Forecast horizon:", H, "\n")

cat("Gap in hours:   ",
    as.numeric(
      difftime(
        min(dates_test),
        max(dates_train),
        units = "hours"
      )
    ),
    "\n"
)

# ------------------------------------------------------------
# 8. CONSTRUCT FUTURE TSIBBLE
# ------------------------------------------------------------

# Generate the next H hourly timestamps automatically
future_tsibble <- tsibble::new_data(
  train_tsibble,
  n = H
)

# Verify exact alignment with actual test timestamps
stopifnot(
  nrow(future_tsibble) == H,
  min(future_tsibble$timestamp) ==
    max(train_tsibble$timestamp) + 3600,
  all(future_tsibble$timestamp == dates_test)
)

print(future_tsibble)

# ------------------------------------------------------------
# 9. FORECAST 168 HOURS USING FABLE
# ------------------------------------------------------------

forecast_start <- proc.time()["elapsed"]

fc_dhr <- fabletools::forecast(
  fit_DHR,
  new_data = future_tsibble
)

forecast_seconds <- as.numeric(
  proc.time()["elapsed"] - forecast_start
)

print(fc_dhr)

cat("\nForecasting time:\n")

cat("Seconds:", forecast_seconds, "\n")
cat("Minutes:", forecast_seconds / 60, "\n")

# Verify forecast timestamps
stopifnot(
  nrow(fc_dhr) == H,
  all(fc_dhr$timestamp == dates_test)
)

# ------------------------------------------------------------
# 10. EXTRACT PREDICTIVE DISTRIBUTIONS
# ------------------------------------------------------------

# DHR with Gaussian ARIMA errors produces Gaussian
# predictive distributions on the transformed scale,
# conditional on the fitted parameters.

# Predictive means
mu <- as.numeric(fc_dhr$.mean)

# Horizon-specific predictive variances
var_h <- as.numeric(
  distributional::variance(fc_dhr$value)
)

# Horizon-specific predictive standard deviations
sigma_h <- sqrt(var_h)

stopifnot(
  length(mu) == H,
  length(sigma_h) == H,
  all(is.finite(mu)),
  all(is.finite(sigma_h)),
  all(sigma_h >= 0)
)

# ------------------------------------------------------------
# 11. PREDICTIVE INTERVALS ON THE TRANSFORMED SCALE
# ------------------------------------------------------------

# 95% predictive intervals
lower95 <- mu + qnorm(0.025) * sigma_h
upper95 <- mu + qnorm(0.975) * sigma_h

# 90% predictive intervals
lower90 <- mu + qnorm(0.05) * sigma_h
upper90 <- mu + qnorm(0.95) * sigma_h

# 80% predictive intervals
lower80 <- mu + qnorm(0.10) * sigma_h
upper80 <- mu + qnorm(0.90) * sigma_h

# ------------------------------------------------------------
# 12. SAVE COMPUTATIONAL TIMES
# ------------------------------------------------------------

timing_summary <- data.frame(
  model = "DHR",
  K24 = K24,
  K168 = K168,
  n_training = length(train_nst),
  origin_id = origin_id,
  H = H,
  selection_fit_seconds = fit_seconds,
  selection_fit_minutes = fit_seconds / 60,
  forecast_seconds = forecast_seconds,
  forecast_minutes = forecast_seconds / 60
)

print(timing_summary)

write.csv(
  timing_summary,
  file.path(
    output_dir,
    "dhr_model_selection_timing.csv"
  ),
  row.names = FALSE
)

cat("\n============================================\n")
cat("DHR MODEL SELECTION AND TEST FORECAST COMPLETE\n")
cat("============================================\n")


# ------------------------------------------------------------
# 6. ORIGINAL-SCALE FORECASTS (MATCH MSTL TEST ASSUMPTION)
# ------------------------------------------------------------
# Approximate conditional Gaussian prediction on transformed scale.

if (log_transform) {
  fc_median_original <- exp((mu + center_value) * scale_factor)
  fc_mean_original <- exp((mu + center_value) * scale_factor +
                            0.5 * (scale_factor * sigma_h)^2)
  inv <- function(x) exp((x + center_value) * scale_factor)
} else {
  fc_median_original <- (mu + center_value) * scale_factor
  fc_mean_original <- fc_median_original
  inv <- function(x) (x + center_value) * scale_factor
}
lower95_original <- inv(lower95)
upper95_original <- inv(upper95)
lower90_original <- inv(lower90)
upper90_original <- inv(upper90)
lower80_original <- inv(lower80)
upper80_original <- inv(upper80)

# ------------------------------------------------------------
# 7. METRICS (SAME DEFINITIONS AS MSTL)
# ------------------------------------------------------------
metrics <- data.frame(
  MAE_mean = mean(abs(y_test_raw - fc_mean_original)),
  RMSE_mean = sqrt(mean((y_test_raw - fc_mean_original)^2)),
  MAE_median = mean(abs(y_test_raw - fc_median_original)),
  RMSE_median = sqrt(mean((y_test_raw - fc_median_original)^2)),
  coverage95 = mean(y_test_raw >= lower95_original & y_test_raw <= upper95_original),
  coverage90 = mean(y_test_raw >= lower90_original & y_test_raw <= upper90_original),
  coverage80 = mean(y_test_raw >= lower80_original & y_test_raw <= upper80_original),
  width95 = mean(upper95_original - lower95_original),
  width90 = mean(upper90_original - lower90_original),
  width80 = mean(upper80_original - lower80_original)
)
print(metrics)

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

write.csv(results, file.path(output_dir, "dhr_origin_0001.csv"), row.names = FALSE)
write.csv(metrics, file.path(output_dir, "dhr_metrics_0001.csv"), row.names = FALSE)
saveRDS(list(model = fit_DHR,
             selected_K = c(K24 = K24, K168 = K168),
             arima_info = model_info,
             timing = list(fit_seconds = fit_seconds,
                           forecast_seconds = forecast_seconds),
             train_start = min(dates_train), train_end = max(dates_train),
             test_start = min(dates_test), test_end = max(dates_test),
             center_value = center_value, scale_factor = scale_factor,
             results = results, metrics = metrics,
             forecast_log = mu, sigma_log = sigma_h),
        file.path(output_dir, "dhr_origin_0001.rds"))

# ------------------------------------------------------------
# 8. SAME ORIGINAL-SCALE FORECAST PLOT
# ------------------------------------------------------------
#pdf(file.path(output_dir, "dhr_origin_0001.pdf"), width = 11, height = 6)
ylim_all <- range(c(y_test_raw, fc_median_original,
                    lower95_original, upper95_original), finite = TRUE)
# ------------------------------------------------------------
# 8. PLOT DHR FORECAST
# ------------------------------------------------------------

ylim_all <- range(
  c(y_test_raw, fc_mean_original, fc_median_original,
    lower95_original, upper95_original),
  finite = TRUE
)

plot(
  dates_test, y_test_raw,
  type = "n",
  ylim = ylim_all,
  xlab = "Time",
  ylab = "Electricity demand",
  main = sprintf(
    "DHR (K24=%d, K168=%d) - First forecast origin",
    K24, K168
  )
)

# Shaded 95% prediction interval
polygon(
  x = c(dates_test, rev(dates_test)),
  y = c(lower95_original, rev(upper95_original)),
  col = adjustcolor("lightblue", alpha.f = 0.4),
  border = NA
)

lines(dates_test, lower95_original,
      col = "blue", lty = 3, lwd = 1)

lines(dates_test, upper95_original,
      col = "blue", lty = 3, lwd = 1)

lines(dates_test, y_test_raw,
      col = "red", lwd = 2)

lines(dates_test, fc_mean_original,
      col = "blue", lwd = 2)

lines(dates_test, fc_median_original,
      col = "darkgreen", lwd = 2, lty = 2)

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
cat("\nSaved outputs to:", normalizePath(output_dir), "\n")


