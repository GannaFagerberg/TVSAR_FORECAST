output_dir <- "results_prophet_CP720_default_prior"

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# Same temporal resolution as TV-SAR
nPerGroup <- 720L

cp_dates <- dates_train[
  seq(1L + nPerGroup, length(dates_train), by = nPerGroup)
]

stopifnot(
  all(df_prophet$ds == dates_train),
  
  isTRUE(all.equal(
    df_prophet$y,
    as.numeric(train_nst)
  )),
  
  all(
    as.numeric(diff(cp_dates), units = "hours") ==
      nPerGroup
  )
)

cat("Number of potential changepoints:",
    length(cp_dates), "\n")

set.seed(1234)

fit_start <- proc.time()["elapsed"]

fit_prophet <- prophet::prophet(
  df_prophet,
  
  daily.seasonality       = TRUE,
  weekly.seasonality      = TRUE,
  yearly.seasonality      = FALSE,
  
  changepoints            = cp_dates,
  changepoint.prior.scale = 0.05,
  
  mcmc.samples            = 0L
)

fit_seconds <- as.numeric(
  proc.time()["elapsed"] - fit_start
)

# Extract parameters from the CURRENT fitted model
pars <- fit_prophet$params

# Actual Fourier orders used
K24  <- fit_prophet$seasonalities$daily$fourier.order
K168 <- fit_prophet$seasonalities$weekly$fourier.order

# Ensure MAP estimation
stopifnot(
  fit_prophet$mcmc.samples == 0L,
  length(pars$sigma_obs) == 1L,
  fit_prophet$seasonality.mode == "additive"
)

# Number of predictive simulations
fit_prophet$uncertainty.samples <- 10000L

# Verify seasonal specification
stopifnot(
  setequal(
    names(fit_prophet$seasonalities),
    c("daily", "weekly")
  )
)

cat("Daily Fourier order:", K24, "\n")
cat("Weekly Fourier order:", K168, "\n")
cat("Number of changepoints:",
    length(fit_prophet$changepoints), "\n")
cat("Changepoint prior scale:",
    fit_prophet$changepoint.prior.scale, "\n")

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
# 8. FUTURE TIMESTAMPS AND SIMULATED PREDICTIVE TRAJECTORIES
# ------------------------------------------------------------
future <- data.frame(ds = max(dates_train) + seq_len(H) * 3600)
stopifnot(all(future$ds == dates_test))
set.seed(forecast_seed)
forecast_start <- proc.time()["elapsed"]
samples <- prophet::predictive_samples(fit_prophet, future)
yPreds_transformed <- as.matrix(samples$yhat)
forecast_seconds <- as.numeric(proc.time()["elapsed"] - forecast_start)
stopifnot(nrow(yPreds_transformed) == H,
          ncol(yPreds_transformed) > 1L,
          all(is.finite(yPreds_transformed)))
cat("Predictive matrix dimensions:", dim(yPreds_transformed), "\n")

# Inspect the structure
str(samples)

# Names of the components
names(samples)

# Dimensions of each component
lapply(samples, dim)
# ------------------------------------------------------------
# 9. BACK-TRANSFORM ALL DRAWS TO MW
# ------------------------------------------------------------
inv <- function(x) {
  z <- (x + center_value) * scale_factor
  if (log_transform) exp(z) else z
}
yPreds <- inv(yPreds_transformed)
stopifnot(all(is.finite(yPreds)))
# No trajectories are discarded in this preliminary experiment.
cat("Trajectories exceeding 1e6 MW:", sum(colSums(yPreds > 1e6) > 0), "\n")

# ------------------------------------------------------------
# 10. EMPIRICAL PREDICTIVE DISTRIBUTIONS
# ------------------------------------------------------------
probs <- c(.025, .05, .10, .50, .90, .95, .975)
Q <- t(apply(yPreds, 1L, quantile, probs = probs, names = FALSE))
results <- data.frame(
  model = "Prophet", origin_id = origin_id,
  timestamp = dates_test, horizon = seq_len(H), actual = y_test_raw,
  mean = rowMeans(yPreds), median = Q[, 4],
  lower80 = Q[, 3], upper80 = Q[, 5],
  lower90 = Q[, 2], upper90 = Q[, 6],
  lower95 = Q[, 1], upper95 = Q[, 7],
  forecast_log = rowMeans(yPreds_transformed),
  sigma_log = apply(yPreds_transformed, 1L, sd)
)
results$AE <- abs(results$actual - results$median)
results$SE <- (results$actual - results$median)^2
results$CRPS_MW <- scoringRules::crps_sample(y = y_test_raw, dat = yPreds)

# Marginal predictive LPS: Rao-Blackwellized Gaussian mixture
# using the simulated trend and the fixed observation SD.
# Obtain deterministic additive seasonal terms without interval simulation.
lps_start <- proc.time()["elapsed"]
m_point <- fit_prophet
m_point$uncertainty.samples <- 0L
fc_point <- predict(m_point, future)
trend_draws <- as.matrix(samples$trend)
stopifnot(identical(dim(trend_draws), dim(yPreds_transformed)))
conditional_mu <- sweep(trend_draws, 1L, fc_point$additive_terms, "+")
obs_sd <- as.numeric(pars$sigma_obs) * fit_prophet$y.scale
standardized_noise <- (
  yPreds_transformed - conditional_mu
) / obs_sd

cat("Simulated noise mean:",
    mean(standardized_noise), "\n")

cat("Simulated noise SD:",
    sd(as.numeric(standardized_noise)), "\n")




stopifnot(length(obs_sd) == 1L, is.finite(obs_sd), obs_sd > 0)
logmeanexp <- function(v) {
  a <- max(v)
  if (!is.finite(a)) return(a)
  a + log(mean(exp(v - a)))
}
results$LPS <- vapply(seq_len(H), function(h) {
  logmeanexp(dnorm(test_nst[h], mean = conditional_mu[h, ],
                   sd = obs_sd, log = TRUE))
}, numeric(1L))
results$LPS_MW <- results$LPS - log(scale_factor)
if (log_transform) results$LPS_MW <- results$LPS_MW - log(y_test_raw)
lps_seconds <- as.numeric(proc.time()["elapsed"] - lps_start)

# ------------------------------------------------------------
# 11. FORECAST EVALUATION ON ORIGINAL SCALE
# ------------------------------------------------------------
metrics <- data.frame(
  model = "Prophet", origin_id = origin_id,
  MAE_MW = mean(results$AE), RMSE_MW = sqrt(mean(results$SE)),
  MAE_mean = mean(abs(y_test_raw - results$mean)),
  RMSE_mean = sqrt(mean((y_test_raw - results$mean)^2)),
  MAE_median = mean(results$AE), RMSE_median = sqrt(mean(results$SE)),
  CRPS_MW = mean(results$CRPS_MW), mean_LPS = mean(results$LPS),
  mean_LPS_MW = mean(results$LPS_MW)
)
for (level in c(80, 90, 95)) {
  lo <- results[[paste0("lower", level)]]
  hi <- results[[paste0("upper", level)]]
  alpha <- 1 - level / 100
  covered <- y_test_raw >= lo & y_test_raw <= hi
  width <- hi - lo
  IS <- width + 2 / alpha * (pmax(lo - y_test_raw, 0) + pmax(y_test_raw - hi, 0))
  results[[paste0("Coverage", level)]] <- as.integer(covered)
  results[[paste0("Width", level)]] <- width
  results[[paste0("IS", level)]] <- IS
  metrics[[paste0("Coverage", level)]] <- mean(covered)
  metrics[[paste0("Width", level)]] <- mean(width)
  metrics[[paste0("IS", level)]] <- mean(IS)
}
print(metrics, row.names = FALSE)

# ------------------------------------------------------------
# 12. COMPUTATIONAL TIMES AND SAVE RESULTS
# ------------------------------------------------------------
timing_summary <- data.frame(
  model = "Prophet",
  K24 = K24,
  K168 = K168,
  
  yearly_seasonality = FALSE,
  
  changepoint_spacing = nPerGroup,
  
  n_changepoints = length(
    fit_prophet$changepoints
  ),
  
  changepoint_prior_scale =
    fit_prophet$changepoint.prior.scale,
  
  mcmc_samples = fit_prophet$mcmc.samples,
  
  n_training = nrow(df_prophet),
  origin_id = origin_id,
  H = H,
  
  n_draws = ncol(yPreds),
  
  fit_seconds = fit_seconds,
  fit_minutes = fit_seconds / 60,
  
  forecast_seconds = forecast_seconds,
  forecast_minutes = forecast_seconds / 60,
  
  lps_seconds = lps_seconds,
  
  total_fit_forecast_seconds =
    fit_seconds + forecast_seconds
)
print(timing_summary, row.names = FALSE)
write.csv(timing_summary, file.path(output_dir, "prophet_timing.csv"), row.names = FALSE)
tag <- sprintf("%04d", origin_id)
write.csv(results, file.path(output_dir, paste0("prophet_origin_", tag, ".csv")), row.names = FALSE)
write.csv(metrics, file.path(output_dir, paste0("prophet_metrics_", tag, ".csv")), row.names = FALSE)
saveRDS(list(model = fit_prophet, K24 = K24, K168 = K168,
             origin_id = origin_id, train_start = min(dates_train),
             train_end = max(dates_train), test_start = min(dates_test),
             test_end = max(dates_test), center_value = center_value,
             scale_factor = scale_factor, log_transform = log_transform,
             timing = timing_summary, results = results, metrics = metrics,
             yPreds = yPreds, yPreds_transformed = yPreds_transformed,
             trend_draws = trend_draws, conditional_mu = conditional_mu,
             obs_sd = obs_sd),
        file.path(output_dir, paste0("prophet_origin_", tag, ".rds")))

# ------------------------------------------------------------
# 13. PLOT FORECAST AND SAVE PNG
# ------------------------------------------------------------
plot_forecast <- function() {
  ylim_all <- range(c(y_test_raw, results$mean, results$median,
                      results$lower95, results$upper95))
  plot(dates_test, y_test_raw, type = "n", ylim = ylim_all,
       xlab = "Time", ylab = "Electricity demand (MW)",
       main = sprintf("Prophet (K24=%d, K168=%d) - Origin %d", K24, K168, origin_id))
  polygon(c(dates_test, rev(dates_test)),
          c(results$lower95, rev(results$upper95)),
          col = adjustcolor("lightblue", alpha.f = .4), border = NA)
  lines(dates_test, results$lower95, col = "blue", lty = 3)
  lines(dates_test, results$upper95, col = "blue", lty = 3)
  lines(dates_test, y_test_raw, col = "red", lwd = 2)
  lines(dates_test, results$mean, col = "blue", lwd = 2)
  lines(dates_test, results$median, col = "darkgreen", lwd = 2, lty = 2)
  legend("topright", c("Actual", "Predictive mean", "Predictive median", "95% prediction interval"),
         col = c("red", "blue", "darkgreen", "blue"), lty = c(1, 1, 2, 3), bty = "n")
}

plot_forecast()
#dev.off()
if (interactive()) plot_forecast()

# Component plots using deterministic forecasts (no extra predictive simulations)
component_plot <- prophet::prophet_plot_components(m_point, fc_point)
ggplot2::ggsave(file.path(output_dir, "prophet_components.png"),
                plot = component_plot, width = 11, height = 9)
cat("\nSaved outputs to:", normalizePath(output_dir), "\n")


print(metrics, row.names = FALSE, digits = 6)

print(metrics, row.names = FALSE, digits = 6)

print(timing_summary, row.names = FALSE)
