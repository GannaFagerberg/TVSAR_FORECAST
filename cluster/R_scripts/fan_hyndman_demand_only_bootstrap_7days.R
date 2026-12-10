#!/usr/bin/env Rscript
# Demand-only, hour-specific GAM benchmark adapted from Fan & Hyndman (2012).
# NOT a replication of their full model (temperature/calendar/selection omitted).
# Forecasting: 24 hour-specific GAMs; direct for h=1:24 and recursive for h=25:168.
# Uncertainty: resample whole historical *out-of-sample 168-hour forecast-error paths*
# on the original MW scale, following the modified forecast-error bootstrap principle.
# Produces global day-1 (h=1:24) and week-1 (h=1:168) MAE/RMSE and coverage/width.
# Test data are never used for fitting, model selection, or interval calibration.

suppressPackageStartupMessages(library(mgcv))

# ------------------------------- SETTINGS ----------------------------------
data_file <- "C:/Users/Anna Fagerberg/Desktop/PROJECTS IN JULIA/DATA/AustralianElecPriceDemand202512_hourly.csv"
output_dir <- "results_fan_hyndman_demand_only_bootstrap_7days"
series_name <- "demand_VIC"
TRAIN_START <- "2015-03-15 08:00:00"
FIRST_ORIGIN <- "2020-02-17 08:00:00"
train_length <- 43200L
H <- 168L
log_transform <- TRUE
scale_factor <- 1.0
center_window <- 30L
lag_hours <- c(24L, 48L, 168L) # yesterday, two days ago, last week
k_spline <- 8L
CALIBRATION_DAYS <- 56L       # calibration begins this many days + H before end of training
N_BOOT <- 4000L
SEED <- 20261123L

stopifnot(log_transform, H == 168L, scale_factor > 0,
          all(lag_hours > 0), train_length > max(lag_hours) + 24L * (CALIBRATION_DAYS + 7L),
          N_BOOT >= 100L)
if (!file.exists(data_file)) stop("Data file not found: ", data_file)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# ----------------------------- READ DATA -----------------------------------
df <- read.csv(data_file, stringsAsFactors = FALSE)
date_col <- intersect(c("timestamp", "datetime", "date_time", "DateTime",
                        "Timestamp", "date", "Date"), names(df))
if (!length(date_col)) stop("Timestamp column not found; columns: ", paste(names(df), collapse=", "))
if (!(series_name %in% names(df))) stop("Demand column not found: ", series_name)
dates <- as.POSIXct(df[[date_col[1]]], tz = "UTC",
                    tryFormats = c("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                                   "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%OS"))
y <- as.numeric(df[[series_name]])
ord <- order(dates)
dates <- dates[ord]; y <- y[ord]
stopifnot(!anyNA(dates), all(is.finite(y)), all(y > 0), !anyDuplicated(dates))
origin_idx <- match(as.POSIXct(FIRST_ORIGIN, tz = "UTC"), dates)
if (is.na(origin_idx)) stop("First origin not found in dataset")
train_idx <- seq.int(origin_idx - train_length, origin_idx - 1L)
test_idx  <- seq.int(origin_idx, origin_idx + H - 1L)
stopifnot(min(train_idx) >= 1L, max(test_idx) <= length(y),
          as.numeric(dates[train_idx[1]]) == as.numeric(as.POSIXct(TRAIN_START, tz="UTC")),
          all(diff(as.numeric(dates[c(train_idx, test_idx)])) == 3600))

y_train_raw <- y[train_idx]
y_test_raw <- y[test_idx]
train_scaled <- log(y_train_raw) / scale_factor
center_value <- median(train_scaled[seq_len(center_window)])
train_nst <- train_scaled - center_value
backtransform <- function(z) exp((z + center_value) * scale_factor)
stopifnot(isTRUE(all.equal(backtransform(train_nst), y_train_raw)))
clock_hours <- as.integer(format(dates[train_idx], "%H", tz = "UTC"))
test_hours <- as.integer(format(dates[test_idx], "%H", tz = "UTC"))
cat("Training:", format(dates[train_idx[1]], tz="UTC"), "to",
    format(dates[tail(train_idx, 1)], tz="UTC"), "\n")
cat("Test begins:", format(dates[test_idx[1]], tz="UTC"), "\n")
cat("Center:", center_value, " scale:", scale_factor, "\n")

# ------------------------ FIT 24 HOUR-SPECIFIC GAMS ------------------------
fit_hourly_gams <- function(z, hours, train_end) {
  idx <- seq.int(max(lag_hours) + 1L, train_end)
  dat <- data.frame(
    target = z[idx],
    lag24 = z[idx - 24L],
    lag48 = z[idx - 48L],
    lag168 = z[idx - 168L],
    hour = hours[idx]
  )
  fits <- vector("list", 24L)
  for (hr in 0:23) {
    dd <- dat[dat$hour == hr, , drop=FALSE]
    if (nrow(dd) < 40L) stop("Too few observations at hour ", hr)
    fits[[hr + 1L]] <- mgcv::gam(
      target ~ s(lag24, bs="cr", k=k_spline) +
               s(lag48, bs="cr", k=k_spline) +
               s(lag168, bs="cr", k=k_spline),
      data = dd, method = "REML", family = gaussian()
    )
  }
  fits
}

# Point forecasting at any origin. start is the first FUTURE position
# in the historical training-series indexing.  Past demand only is used.
recursive_point_forecast <- function(fits, historical_z, future_hours, H) {
  last_lag <- max(lag_hours)
  if (length(historical_z) < last_lag) stop("Insufficient past demand")
  work <- c(tail(historical_z, last_lag), rep(NA_real_, H))
  predictions <- numeric(H)
  for (h in seq_len(H)) {
    pos <- last_lag + h
    dd <- data.frame(lag24 = work[pos-24L],
                     lag48 = work[pos-48L],
                     lag168 = work[pos-168L])
    pred <- as.numeric(predict(fits[[future_hours[h] + 1L]], newdata=dd))[1]
    if (!is.finite(pred)) stop("Nonfinite forecast at horizon ", h)
    work[pos] <- pred
    predictions[h] <- pred
  }
  predictions
}

# ------------------ TRAINING-ONLY FORECAST ERROR CALIBRATION ---------------
# Historical pseudo-origins are all inside the original training window.
# Fit the preliminary models on observations strictly *before* calibration.
# Calculate complete seven-day error paths from daily calibration origins.
# Overlapping historical error paths are retained as 168-hour blocks.
# This preserves cross-horizon dependence, but gives approximate intervals:
# an exact replication of Fan--Hyndman's operational forecast archive is
# unavailable, and a single fixed preliminary fit is used for calibration.
calib_first <- train_length - 24L * (CALIBRATION_DAYS + 7L) + 1L
calib_last  <- train_length - H + 1L
calib_origins <- seq.int(calib_first, calib_last, by = 24L)
stopifnot(length(calib_origins) >= 20L, all(calib_origins > max(lag_hours)))
cat("\nFitting preliminary models and collecting", length(calib_origins),
    "historical forecast-error trajectories...\n")
preliminary_time <- system.time({
  preliminary <- fit_hourly_gams(train_nst, clock_hours, calib_first - 1L)
})
error_paths <- matrix(NA_real_, nrow = length(calib_origins), ncol = H)
calibration_time <- system.time({
  for (j in seq_along(calib_origins)) {
    o <- calib_origins[j]
    ii <- seq.int(o, o + H - 1L)
    pred_log <- recursive_point_forecast(preliminary, train_nst[seq_len(o-1L)],
                                          clock_hours[ii], H)
    predicted_mw <- backtransform(pred_log)
    if (!all(is.finite(predicted_mw))) stop("Nonfinite calibration point forecasts")
    error_paths[j, ] <- y_train_raw[ii] - predicted_mw
    if (j %% 10L == 0L) cat("  calibrated", j, "/", length(calib_origins), "origins\n")
  }
})
stopifnot(all(is.finite(error_paths)))

# --------------------------- FIT FINAL MODELS -------------------------------
cat("\nRefitting 24 GAMs on the entire 43200-hour training window...\n")
fit_time <- system.time({
  models <- fit_hourly_gams(train_nst, clock_hours, train_length)
})
forecast_time <- system.time({
  point_log <- recursive_point_forecast(models, train_nst, test_hours, H)
})
point_mw <- backtransform(point_log)
stopifnot(all(is.finite(point_mw)))

# ------------------- MODIFIED FORECAST-ERROR BOOTSTRAP ----------------------
# Sample complete 168-hour historical out-of-sample error curves.
# This gives a valid cross-horizon dependence structure for the calibrated
# paths, rather than drawing independent Gaussian shocks at every hour.
# Positive MW demand is enforced on bootstrapped values.
set.seed(SEED)
boot_ids <- sample.int(nrow(error_paths), size=N_BOOT, replace=TRUE)
boot_mw <- sweep(error_paths[boot_ids, , drop=FALSE], 2L, point_mw, `+`)
boot_mw <- pmax(boot_mw, .Machine$double.eps)
quantile_by_h <- function(p) as.numeric(apply(boot_mw, 2L, quantile,
                                probs=p, names=FALSE, type=7L))
fc_mean <- colMeans(boot_mw)
fc_median <- quantile_by_h(.5)
lower80 <- quantile_by_h(.10); upper80 <- quantile_by_h(.90)
lower90 <- quantile_by_h(.05); upper90 <- quantile_by_h(.95)
lower95 <- quantile_by_h(.025); upper95 <- quantile_by_h(.975)

# -------------------------- FORECASTS + METRICS -----------------------------
results <- data.frame(
  timestamp = format(dates[test_idx], "%Y-%m-%d %H:%M:%S", tz="UTC"),
  origin_id = 1L,
  horizon = seq_len(H),
  forecast_day = (seq_len(H)-1L) %/% 24L + 1L,
  actual = y_test_raw,
  mean = fc_mean,
  median = fc_median,
  point = point_mw,
  lower95 = lower95, upper95 = upper95,
  lower90 = lower90, upper90 = upper90,
  lower80 = lower80, upper80 = upper80,
  forecast_log = point_log,
  sigma_log = NA_real_
)

measure <- function(ii, label) {
  act <- results$actual[ii]
  mn <- results$mean[ii]
  med <- results$median[ii]
  data.frame(period=label, n=length(ii),
    MAE_mean=mean(abs(act-mn)), RMSE_mean=sqrt(mean((act-mn)^2)),
    MAE_median=mean(abs(act-med)), RMSE_median=sqrt(mean((act-med)^2)),
    MAE_point=mean(abs(act-results$point[ii])),
    RMSE_point=sqrt(mean((act-results$point[ii])^2)),
    coverage80=mean(act>=results$lower80[ii] & act<=results$upper80[ii]),
    coverage90=mean(act>=results$lower90[ii] & act<=results$upper90[ii]),
    coverage95=mean(act>=results$lower95[ii] & act<=results$upper95[ii]),
    width80=mean(results$upper80[ii]-results$lower80[ii]),
    width90=mean(results$upper90[ii]-results$lower90[ii]),
    width95=mean(results$upper95[ii]-results$lower95[ii])
  )
}
global_metrics <- rbind(
  measure(1:24, "first_day_h1_24"),
  measure(1:168, "full_week_h1_168")
)
by_day <- do.call(rbind, lapply(1:7, function(day)
  measure(((day-1L)*24L+1L):(day*24L), paste0("day_", day))))
by_horizon <- do.call(rbind, lapply(1:H, function(h) measure(h, paste0("h_", h))))

cat("\n================ GLOBAL FORECAST ACCURACY (MW) ================\n")
print(global_metrics, row.names=FALSE, digits=5)
cat("\n================ ACCURACY BY FORECAST DAY (MW) ================\n")
print(by_day[, c("period","MAE_median","RMSE_median","coverage95","width95")],
      row.names=FALSE, digits=5)
cat("\nFitting preliminary (sec):", preliminary_time["elapsed"],
    "\nCalibrating error paths (sec):", calibration_time["elapsed"],
    "\nFinal GAM fit (sec):", fit_time["elapsed"],
    "\nFinal point forecast (sec):", forecast_time["elapsed"], "\n")

write.csv(results, file.path(output_dir,"origin_0001.csv"), row.names=FALSE)
write.csv(global_metrics, file.path(output_dir,"global_metrics_origin_0001.csv"), row.names=FALSE)
write.csv(by_day, file.path(output_dir,"metrics_by_day_origin_0001.csv"), row.names=FALSE)
write.csv(by_horizon, file.path(output_dir,"metrics_by_horizon_origin_0001.csv"), row.names=FALSE)
write.csv(error_paths, file.path(output_dir,"calibration_errors_168h.csv"), row.names=FALSE)
saveRDS(list(models=models, center_value=center_value, scale_factor=scale_factor,
    calibration_origins=calib_origins, calibration_errors=error_paths,
    forecast=results, global_metrics=global_metrics, metrics_by_day=by_day,
    model_description="24 demand-only hourly GAMs with lags 24, 48, 168; modified bootstrap of historical 168-hour forecast errors"),
    file.path(output_dir,"model_and_results_origin_0001.rds"))

# ------------------------------ FORECAST PLOTS ------------------------------
make_plot <- function(ii, filename, title_text) {
  ts <- dates[test_idx[ii]]
  aa <- results$actual[ii]
  lo <- results$lower95[ii]; up <- results$upper95[ii]
  ylim <- range(c(aa, fc_mean[ii], fc_median[ii], lo, up), finite=TRUE)
  pdf(file.path(output_dir, filename), width=12, height=5.5)
  plot(ts, aa, type="n", ylim=ylim, xlab="Time (input clock)",
       ylab="Electricity demand (MW)", main=title_text)
  polygon(c(ts,rev(ts)),c(lo,rev(up)),col=adjustcolor("lightblue",alpha.f=.4),border=NA)
  lines(ts,lo,col="blue",lty=3)
  lines(ts,up,col="blue",lty=3)
  lines(ts,aa,col="red",lwd=2)
  lines(ts,fc_mean[ii],col="blue",lwd=2)
  lines(ts,fc_median[ii],col="darkgreen",lwd=2,lty=2)
  legend("topright",legend=c("Actual","Predictive mean","Predictive median","95% interval"),
         col=c("red","blue","darkgreen","blue"),lty=c(1,1,2,3),
         lwd=c(2,2,2,1),bty="n")
  dev.off()
}


make_plot(
  1:24,
  "forecast_first24_origin_0001.pdf",
  "Demand-only additive GAM: first 24 hours"
)

make_plot(
  1:168,
  "forecast_7days_origin_0001.pdf",
  "Demand-only additive GAM: 7-day forecast"
)


graphics.off()

ii <- 1:168

ts <- dates[test_idx[ii]]
aa <- results$actual[ii]
lo <- results$lower95[ii]
up <- results$upper95[ii]

plot(
  ts, aa,
  type = "n",
  ylim = range(c(aa, fc_mean[ii], fc_median[ii], lo, up),
               finite = TRUE),
  xlab = "Time",
  ylab = "Electricity demand (MW)",
  main = "Fan-Hyndman: 7-day forecast"
)

polygon(
  c(ts, rev(ts)),
  c(lo, rev(up)),
  col = adjustcolor("lightblue", alpha.f = 0.4),
  border = NA
)

lines(ts, aa, col = "red", lwd = 2)
lines(ts, fc_mean[ii], col = "blue", lwd = 2)
lines(ts, fc_median[ii], col = "darkgreen", lwd = 2, lty = 2)

legend(
  "topright",
  legend = c("Actual", "Mean", "Median", "95% interval"),
  col = c("red", "blue", "darkgreen", "lightblue"),
  lty = c(1, 1, 2, NA),
  lwd = c(2, 2, 2, NA),
  pch = c(NA, NA, NA, 15),
  bty = "n"
)

# Horizon-specific MAE / RMSE plots match the basic evaluation setup.
pdf(file.path(output_dir,"MAE_RMSE_by_horizon.pdf"),width=11,height=5)
plot(seq_len(H), by_horizon$MAE_median, type="l", lwd=2,
     xlab="Forecast horizon (hours)",ylab="Error (MW)",
     main="MAE and RMSE by horizon", ylim=range(c(by_horizon$MAE_median,by_horizon$RMSE_median)))
lines(seq_len(H), by_horizon$RMSE_median,lwd=2,lty=2)
legend("topleft",legend=c("MAE","RMSE"),lty=c(1,2),lwd=2,bty="n")
dev.off()

cat("\nSaved outputs in: ", normalizePath(output_dir), "\n", sep="")
cat("NOTE: These are estimates for origin 0001 only; not the 32-origin holdout experiment.\n")
cat("NOTE: Bootstrap intervals are approximate, calibrated from historical forecasts; not the exact 2012 method.\n")


# First day: horizons 1–24
# Full week: horizons 1–168

accuracy <- function(ii, prediction) {
  errors <- results$actual[ii] - prediction[ii]
  c(
    MAE = mean(abs(errors)),
    RMSE = sqrt(mean(errors^2))
  )
}

accuracy_results <- data.frame(
  Period = c("First day", "Full week"),
  MAE_mean = c(
    accuracy(1:24, fc_mean)["MAE"],
    accuracy(1:168, fc_mean)["MAE"]
  ),
  RMSE_mean = c(
    accuracy(1:24, fc_mean)["RMSE"],
    accuracy(1:168, fc_mean)["RMSE"]
  ),
  MAE_median = c(
    accuracy(1:24, fc_median)["MAE"],
    accuracy(1:168, fc_median)["MAE"]
  ),
  RMSE_median = c(
    accuracy(1:24, fc_median)["RMSE"],
    accuracy(1:168, fc_median)["RMSE"]
  )
)

print(accuracy_results, row.names = FALSE)





