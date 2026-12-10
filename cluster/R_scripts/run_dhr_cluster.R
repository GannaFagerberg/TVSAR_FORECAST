#!/usr/bin/env Rscript
# DHR Australian electricity rolling-origin forecasting pipeline.
# Each invocation estimates and forecasts ONE origin for ONE model.
# Usage: Rscript run_dhr_cluster.R [origin_id] [model_name]
# Environment: DATA_FILE, OUTPUT_ROOT, ORIGIN_ID, MODEL_NAME

suppressPackageStartupMessages({
  library(fable)
  library(fabletools)
  library(tsibble)
  library(dplyr)
  library(distributional)
})

# ---------------- Shared experiment design ----------------
settings <- list(
  data_file = Sys.getenv('DATA_FILE', 'AustralianElecPriceDemand202512_hourly.csv'),
  output_root = Sys.getenv('OUTPUT_ROOT', 'results_R_forecasts'),
  series = 'demand_VIC',
  train_start = '2015-03-15 08:00:00',
  first_origin = '2020-02-17 08:00:00',
  train_length = 43200L,
  origin_spacing = 168L,
  n_origins = 52L,
  horizon = 168L,
  scale_factor = 1.0,
  center_window = 30L,
  levels = c(0.80, 0.90, 0.95),
  timezone = 'UTC',
  K24 = 3L, K168 = 5L,
  ar_order = 3L, ma_order = 1L
)

args <- commandArgs(trailingOnly = TRUE)
origin_id <- as.integer(if (length(args) >= 1L) args[1] else Sys.getenv('ORIGIN_ID', '1'))
model_name <- if (length(args) >= 2L) args[2] else Sys.getenv('MODEL_NAME', 'dhr_fixed')
if (is.na(origin_id) || origin_id < 1L || origin_id > settings$n_origins) stop('Invalid origin_id')
if (!grepl('^[a-zA-Z0-9_-]+$', model_name)) stop('Invalid model_name')

output_dir <- file.path(settings$output_root, model_name)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
prefix <- sprintf('origin_%04d', origin_id)

# ---------------- Load and validate data ----------------
if (!file.exists(settings$data_file)) stop('Data file not found: ', settings$data_file)
df <- read.csv(settings$data_file, stringsAsFactors = FALSE)
if (!all(c('datetime', settings$series) %in% names(df))) stop('Expected columns datetime and ', settings$series)
# Input timestamps have format 2001-01-01T01:00:00.0; use UTC as a label-preserving clock.
dates <- as.POSIXct(df$datetime, format = '%Y-%m-%dT%H:%M:%OS', tz = settings$timezone)
y <- as.numeric(df[[settings$series]])
if (anyNA(dates) || anyNA(y) || any(!is.finite(y)) || any(y <= 0)) stop('Bad timestamps, demand values, or nonpositive demand')
ord <- order(dates)
dates <- dates[ord]
y <- y[ord]
if (anyDuplicated(dates)) stop('Duplicate timestamps')
#if (any(diff(as.numeric(dates)) != 3600)) stop('Full data series not hourly; inspect dataset')

first_origin_time <- as.POSIXct(settings$first_origin, tz = settings$timezone)
origin_time <- first_origin_time + (origin_id - 1L) * settings$origin_spacing * 3600
origin_index <- match(origin_time, dates)
if (is.na(origin_index)) stop('Forecast origin not found in dataset: ', origin_time)
train_idx <- seq.int(origin_index - settings$train_length, origin_index - 1L)
test_idx <- seq.int(origin_index, origin_index + settings$horizon - 1L)
if (min(train_idx) < 1L || max(test_idx) > length(y)) stop('Origin outside available data')
if (origin_id == 1L && dates[train_idx[1L]] != as.POSIXct(settings$train_start, tz=settings$timezone)) stop('First train start mismatch')
stopifnot(length(train_idx) == settings$train_length, length(test_idx) == settings$horizon)

y_train <- y[train_idx]
y_test <- y[test_idx]
dates_train <- dates[train_idx]
dates_test <- dates[test_idx]

# ------------------------------------------------------------
# Verify hourly grid within the selected forecast window
# ------------------------------------------------------------

dates_window <- c(dates_train, dates_test)

time_diffs <- diff(as.numeric(dates_window))

if (any(time_diffs != 3600)) {

  bad <- which(time_diffs != 3600)

  cat("Non-hourly gaps detected:\n")

  print(data.frame(
    before = dates_window[bad],
    after = dates_window[bad + 1L],
    difference_hours = time_diffs[bad] / 3600
  ))

  stop("Selected training/test window is not hourly")
}

cat("Hourly grid verified for origin", origin_id, "\n")


# ---------------- Julia-matching preprocessing ----------------
# First log, divide by scale factor, then center using the median of
# the FIRST 30 observations of EACH new rolling training window.
log_train_scaled <- log(y_train) / settings$scale_factor
center_value <- median(log_train_scaled[seq_len(settings$center_window)])
train_nst <- log_train_scaled - center_value
# The forecast test observations are never used to fit or center.
test_nst <- log(y_test) / settings$scale_factor - center_value
stopifnot(isTRUE(all.equal(exp((train_nst+center_value)*settings$scale_factor), y_train)))

# ---------------- Fixed DHR(3,5) + ARMA(3,1) adapter ----------------
# Fit a fresh model for each rolling training window. No order search.
# Return forecast Gaussian mean, SD and intervals on centered log scale.
fit_and_forecast <- function(model_name, train_nst, H, levels, dates_train, dates_test) {
  if (model_name != 'dhr_fixed') stop('Expected model_name=dhr_fixed')
  K24 <- settings$K24
  K168 <- settings$K168
  p <- settings$ar_order
  q <- settings$ma_order

  train_tsibble <- tsibble::tsibble(timestamp = dates_train,
                                    value = train_nst, index = timestamp)
  future_tsibble <- tsibble::tsibble(timestamp = dates_test, index = timestamp)

  t_fit <- system.time({
    fit <- train_tsibble |>
      fabletools::model(DHR = fable::ARIMA(
        value ~ 1 +
          fourier(period = 24, K = K24) +
          fourier(period = 168, K = K168) +
          pdq(3, 0, 1) + PDQ(0, 0, 0)
      ))
  })
  cat(sprintf('Origin %d: fixed DHR(K24=%d,K168=%d) + ARMA(%d,%d)\n',
              origin_id, K24, K168, p, q))
  print(fit)

  t_fc <- system.time({
    fc <- fabletools::forecast(fit, new_data = future_tsibble)
  })
  mu <- as.numeric(fc$.mean)
  sigma_z <- sqrt(as.numeric(distributional::variance(fc$value)))
  if (length(mu) != H || length(sigma_z) != H ||
      any(!is.finite(mu)) || any(!is.finite(sigma_z)) || any(sigma_z <= 0)) {
    stop('Invalid Gaussian forecast moments')
  }
  out_bounds <- list()
  for (lv in levels) {
    nm <- as.character(as.integer(round(lv * 100)))
    alpha <- 1 - lv
    out_bounds[[paste0('lower', nm)]] <- mu + qnorm(alpha / 2) * sigma_z
    out_bounds[[paste0('upper', nm)]] <- mu + qnorm(1 - alpha / 2) * sigma_z
  }
  list(model = fit, mu = mu, bounds = out_bounds,
       time_fit_sec = unname(t_fit['elapsed']),
       time_forecast_sec = unname(t_fc['elapsed']))
}

run <- function() {
  t0 <- proc.time()[['elapsed']]
  result <- fit_and_forecast(model_name, train_nst, settings$horizon, settings$levels, dates_train, dates_test)
  H <- settings$horizon
  mu <- result$mu
  if (length(mu) != H || any(!is.finite(mu))) stop('Invalid forecast mean')
  required <- c('lower80','upper80','lower90','upper90','lower95','upper95')
  if (!all(required %in% names(result$bounds))) stop('Missing prediction interval fields')
  for (nm in required) {
    if (length(result$bounds[[nm]]) != H || any(!is.finite(result$bounds[[nm]]))) stop('Invalid interval: ', nm)
  }
  if (any(result$bounds$lower95 > result$bounds$upper95)) stop('Invalid 95% interval order')

  # Original-scale median under normal log-scale forecast model.
  median_original <- exp((mu + center_value) * settings$scale_factor)
  # Lognormal mean approximation from symmetric 95% normal interval.
  sigma_z <- (result$bounds$upper95 - result$bounds$lower95)/(2*qnorm(.975))

  # ------------------------------------------------------------
  # LOG PREDICTIVE SCORE - CENTERED LOG SCALE
  # ------------------------------------------------------------

  if (any(!is.finite(sigma_z)) || any(sigma_z <= 0)) {
    stop("Invalid forecast standard deviations for LPS")
  }

  LPS <- dnorm(
    test_nst,
    mean = mu,
    sd = sigma_z,
    log = TRUE
  )

  mean_LPS <- mean(LPS)


  mean_original <- exp((mu + center_value)*settings$scale_factor +
                         0.5 * (settings$scale_factor*sigma_z)^2)
  inverse <- function(z) exp((z + center_value) * settings$scale_factor)
  bounds_original <- lapply(result$bounds, inverse)
  if (any(!is.finite(mean_original)) || any(!is.finite(median_original))) stop('Non-finite back-transform')

  results <- data.frame(
    model = model_name, origin_id = origin_id,
    origin_time = format(origin_time, '%Y-%m-%d %H:%M:%S', tz = 'UTC'),
    timestamp = format(dates_test, '%Y-%m-%d %H:%M:%S', tz = 'UTC'),
    horizon = seq_len(H), actual = y_test,
    mean = mean_original, median = median_original,
    lower80 = bounds_original$lower80, upper80 = bounds_original$upper80,
    lower90 = bounds_original$lower90, upper90 = bounds_original$upper90,
    lower95 = bounds_original$lower95, upper95 = bounds_original$upper95,
    forecast_log_centered = mu,
    sigma_log_centered = sigma_z,
    LPS = LPS
  )
  metrics <- data.frame(
    model = model_name, origin_id = origin_id,
    origin_time = format(origin_time, '%Y-%m-%d %H:%M:%S', tz='UTC'),
    train_start = format(min(dates_train), '%Y-%m-%d %H:%M:%S', tz='UTC'),
    train_end = format(max(dates_train), '%Y-%m-%d %H:%M:%S', tz='UTC'),
    center_value = center_value, train_n = length(train_nst), horizon = H,
    K24 = settings$K24, K168 = settings$K168,
    ar_order = settings$ar_order, ma_order = settings$ma_order,
    fit_seconds = result$time_fit_sec,
    forecast_seconds = result$time_forecast_sec,
    MAE_median = mean(abs(y_test - median_original)),
    RMSE_median = sqrt(mean((y_test - median_original)^2)),
    MAE_mean = mean(abs(y_test - mean_original)),
    RMSE_mean = sqrt(mean((y_test - mean_original)^2)),
    coverage80 = mean(y_test >= results$lower80 & y_test <= results$upper80),
    coverage90 = mean(y_test >= results$lower90 & y_test <= results$upper90),
    coverage95 = mean(y_test >= results$lower95 & y_test <= results$upper95),
    width80 = mean(results$upper80 - results$lower80),
    width90 = mean(results$upper90 - results$lower90),
    width95 = mean(results$upper95 - results$lower95),
    mean_LPS = mean_LPS,
    total_seconds = proc.time()[['elapsed']] - t0
  )
  # Write each origin to a distinct path; safe for parallel SLURM array jobs.
  write.csv(results, file.path(output_dir, paste0(prefix, '.csv')), row.names = FALSE)
  write.csv(metrics, file.path(output_dir, paste0(prefix, '_metrics.csv')), row.names = FALSE)
  saveRDS(list(settings=settings, model_name=model_name, origin_id=origin_id,
               model=result$model, results=results, metrics=metrics),
          file.path(output_dir, paste0(prefix, '.rds')), compress=TRUE)
  error_path <- file.path(output_dir, paste0(prefix, '_ERROR.txt'))
  if (file.exists(error_path)) file.remove(error_path)
  print(metrics)
  cat('Saved ', file.path(output_dir, paste0(prefix, '.rds')), '\n', sep='')
}

# Keep a single error marker for failed tasks and exit nonzero for SLURM.
tryCatch(run(), error = function(e) {
  writeLines(conditionMessage(e), file.path(output_dir, paste0(prefix, '_ERROR.txt')))
  stop(e)
})
