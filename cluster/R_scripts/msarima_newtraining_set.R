library(smooth)

# ------------------------------------------------------------
# 1. SETTINGS
# ------------------------------------------------------------

data_file <- "C:/Users/Anna Fagerberg/Desktop/PROJECTS IN JULIA/DATA/AustralianElecPriceDemand202512_hourly.csv"

output_dir <- "results_msarima_model_selection"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

series_name <- "demand_VIC"

TRAIN_START  <- "2015-03-15 08:00:00"
FIRST_ORIGIN <- "2020-02-17 08:00:00"

train_length     <- 43200L
H                <- 168L
origin_spacing   <- 168L
n_selection      <- 20L
n_origins        <- 52L

log_transform <- TRUE
scale_factor  <- 1.0

center_mode   <- "first30median"
center_window <- 30L

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

stopifnot(file.exists(data_file))

df <- read.csv(data_file, stringsAsFactors = FALSE)

stopifnot(series_name %in% names(df))

date_candidates <- c(
  "timestamp", "datetime", "date_time",
  "DateTime", "Timestamp", "date", "Date"
)

date_col <- intersect(date_candidates, names(df))

if (length(date_col) == 0) {
  stop("Timestamp column not identified.")
}

date_col <- date_col[1]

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

stopifnot(
  !anyNA(y),
  all(is.finite(y)),
  all(y > 0),
  !anyDuplicated(dates)
)

# ------------------------------------------------------------
# 3. DEFINE MODEL SELECTION SAMPLE
# ------------------------------------------------------------

train_start <- as.POSIXct(TRAIN_START, tz = "UTC")
first_origin <- as.POSIXct(FIRST_ORIGIN, tz = "UTC")

# Explicitly compute all 52 forecast origin timestamps
origin_times <- first_origin +
  (0:(n_origins - 1L)) * origin_spacing * 3600

# Origin 20 and origin 21
origin20 <- origin_times[n_selection]
origin21 <- origin_times[n_selection + 1L]

# Last observation covered by origin 20
selection_end <- origin20 + (H - 1L) * 3600

# Initial training sample start
first_origin_idx <- match(first_origin, dates)

stopifnot(!is.na(first_origin_idx))

train_start_idx <- first_origin_idx - train_length

# End of extended training sample
selection_end_idx <- match(selection_end, dates)

stopifnot(!is.na(selection_end_idx))

# Extended training sample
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
  max(dates[train_idx]) < origin21
)

# Verify hourly grid
stopifnot(
  all(diff(as.numeric(dates[train_idx])) == 3600)
)

y_train_raw <- y[train_idx]
dates_train <- dates[train_idx]

# ------------------------------------------------------------
# 3B. PRINT EXACT MODEL SELECTION DESIGN
# ------------------------------------------------------------

cat("\n============================================\n")
cat("MSARIMA MODEL SELECTION SAMPLE\n")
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

# Median of FIRST 30 training observations
center_value <- median(
  y_train_scaled[seq_len(center_window)]
)

# Center
train_nst <- y_train_scaled - center_value
cat("Center value =", center_value, "\n")
cat("Scale factor =", scale_factor, "\n")
cat("Length of train_nst =", length(train_nst), "\n")

# Verify transformation
reconstructed <- (train_nst + center_value) * scale_factor

if (log_transform) {
  reconstructed <- exp(reconstructed)
}

stopifnot(
  isTRUE(all.equal(reconstructed, y_train_raw))
)


### Expect the data

z <- as.numeric(train_nst)

z1     <- diff(z, lag = 1)
z24    <- diff(z, lag = 24)
z168   <- diff(z, lag = 168)

z1_24  <- diff(z24, lag = 1)
z1_168 <- diff(z168, lag = 1)
z24_168 <- diff(z168, lag = 24)

par(mfrow = c(4, 2))

acf(z,        lag.max = 336, main = "No differencing")
acf(z1,       lag.max = 336, main = "Regular")
acf(z24,      lag.max = 336, main = "Daily")
acf(z168,     lag.max = 336, main = "Weekly")
acf(z1_24,    lag.max = 336, main = "Regular + daily")
acf(z1_168,   lag.max = 336, main = "Regular + weekly")
acf(z24_168,  lag.max = 336, main = "Daily + weekly")

par(mfrow = c(1, 1))

# ------------------------------------------------------------
# 5. AUTOMATIC MSARIMA MODEL SELECTION
# ------------------------------------------------------------
length(train_nst)


timing_auto <- system.time({
  
  model_auto <- smooth::auto.msarima(
    train_nst,
    orders = list(
      ar = c(7, 1, 6),
      i  = c(1, 0, 1),
      ma = c(0, 0, 0)
    ),
    initial = "backcasting",
    bounds = "admissible",
    loss = "likelihood",
    ic = "AICc",
    lags = c(1, 24, 168),
    h = 0,
    holdout = FALSE,
    silent = FALSE
  )
  
})

print(model_auto)

# ------------------------------------------------------------
# 6. SELECTED MODEL AND COMPUTATIONAL TIME
# ------------------------------------------------------------

print(model_auto)

cat("\nBIC:", BIC(model_auto), "\n")

cat("Model selection time (seconds):",
    timing_auto["elapsed"], "\n")

cat("Model selection time (minutes):",
    timing_auto["elapsed"] / 60, "\n")

cat("Model selection time (hours):",
    timing_auto["elapsed"] / 3600, "\n")

# ------------------------------------------------------------
# 7. SAVE SELECTED MODEL
# ------------------------------------------------------------

saveRDS(
  list(
    model = model_auto,
    timing = timing_auto,
    BIC = BIC(model_auto),
    train_start = min(dates_train),
    train_end = max(dates_train),
    train_length = length(train_nst),
    selection_origins = 1:20,
    evaluation_origins = 21:52,
    center_value = center_value,
    scale_factor = scale_factor
  ),
  file.path(output_dir, "MSARIMA_BIC_selection_20_origins.rds")
)

capture.output(
  print(model_auto),
  file = file.path(output_dir, "selected_model.txt")
)


##################
### Larger model
##################

# ============================================================
# 8. LOAD PREVIOUS MODEL SELECTION RESULTS
# ============================================================

previous_file <- file.path(
  output_dir,
  "MSARIMA_BIC_selection_20_origins.rds"
)

stopifnot(file.exists(previous_file))

previous_results <- readRDS(previous_file)

model_auto333 <- previous_results$model
timing_auto333 <- previous_results$timing

cat("\nPreviously selected model:\n")
print(model_auto333)

# Verify that the training sample is unchanged
stopifnot(
  length(train_nst) == previous_results$train_length,
  min(dates_train) == previous_results$train_start,
  max(dates_train) == previous_results$train_end,
  isTRUE(all.equal(
    center_value,
    previous_results$center_value
  )),
  isTRUE(all.equal(
    scale_factor,
    previous_results$scale_factor
  ))
)

# ============================================================
# 9. EXTENDED MSARIMA SEARCH SPACE
# ============================================================

orders344 <- list(
  ar = c(3, 3, 3),
  i  = c(1, 0, 1),
  ma = c(3, 4, 4)
)

cat("\nStarting extended model selection...\n")
cat("Training length:", length(train_nst), "\n")

timing_auto344 <- system.time({
  
  model_auto344 <- smooth::auto.msarima(
    train_nst,
    orders = orders344,
    initial = "backcasting",
    bounds = "admissible",
    loss = "likelihood",
    ic = "AICc",
    lags = c(1, 24, 168),
    h = 0,
    holdout = FALSE,
    silent = FALSE
  )
  
})

# ============================================================
# 10. SELECTED MODEL AND COMPUTATIONAL TIME
# ============================================================

cat("\nExtended search: selected model\n")
print(model_auto344)

cat("\nAIC:", AIC(model_auto344), "\n")
cat("BIC:", BIC(model_auto344), "\n")

cat("Model selection time (seconds):",
    timing_auto344["elapsed"], "\n")

cat("Model selection time (minutes):",
    timing_auto344["elapsed"] / 60, "\n")

cat("Model selection time (hours):",
    timing_auto344["elapsed"] / 3600, "\n")

# ============================================================
# 11. AICc FUNCTION
# ============================================================

AICc_fun <- function(fit) {
  
  ll <- logLik(fit)
  
  k <- attr(ll, "df")
  n <- nobs(fit)
  
  stopifnot(
    length(k) == 1L,
    length(n) == 1L,
    n > k + 1
  )
  
  AIC(fit) + 2 * k * (k + 1) / (n - k - 1)
}

cat("AICc:", AICc_fun(model_auto344), "\n")

# ============================================================
# 12. SAVE NEW MODEL SEPARATELY
# ============================================================

new_file <- file.path(
  output_dir,
  "MSARIMA_AICc_AR333_I101_MA344_selection_20_origins.rds"
)

saveRDS(
  list(
    model = model_auto344,
    timing = timing_auto344,
    search_orders = orders344,
    selection_criterion = "AICc",
    AIC = AIC(model_auto344),
    AICc = AICc_fun(model_auto344),
    BIC = BIC(model_auto344),
    train_start = min(dates_train),
    train_end = max(dates_train),
    train_length = length(train_nst),
    selection_origins = 1:20,
    evaluation_origins = 21:52,
    center_value = center_value,
    scale_factor = scale_factor
  ),
  new_file
)

capture.output(
  print(model_auto344),
  file = file.path(
    output_dir,
    "selected_model_AR333_I101_MA344.txt"
  )
)

# ============================================================
# 13. COMPARE BOTH SEARCH RESULTS
# ============================================================

comparison <- data.frame(
  Search = c(
    "AR333_I101_MA333",
    "AR333_I101_MA344"
  ),
  
  Selected_model = c(
    as.character(model_auto333$model),
    as.character(model_auto344$model)
  ),
  
  LogLik = c(
    as.numeric(logLik(model_auto333)),
    as.numeric(logLik(model_auto344))
  ),
  
  Parameters = c(
    attr(logLik(model_auto333), "df"),
    attr(logLik(model_auto344), "df")
  ),
  
  AIC = c(
    AIC(model_auto333),
    AIC(model_auto344)
  ),
  
  AICc = c(
    AICc_fun(model_auto333),
    AICc_fun(model_auto344)
  ),
  
  BIC = c(
    BIC(model_auto333),
    BIC(model_auto344)
  ),
  
  Time_seconds = c(
    unname(timing_auto333["elapsed"]),
    unname(timing_auto344["elapsed"])
  )
)

comparison$Time_minutes <- comparison$Time_seconds / 60

# Difference relative to the best AICc
comparison$Delta_AICc <-
  comparison$AICc - min(comparison$AICc)

# Sort by AICc
comparison <- comparison[
  order(comparison$AICc),
]

rownames(comparison) <- NULL

cat("\n============================================\n")
cat("MSARIMA MODEL SELECTION COMPARISON\n")
cat("============================================\n")

print(comparison, row.names = FALSE)

# ============================================================
# 14. IDENTIFY BEST MODEL
# ============================================================

candidate_models <- list(
  AR333_I101_MA333 = model_auto333,
  AR333_I101_MA344 = model_auto344
)

best_search <- comparison$Search[1]

best_model <- candidate_models[[best_search]]

cat("\nBest search space:", best_search, "\n")
cat("Best AICc:", comparison$AICc[1], "\n")

print(best_model)

# Improvement from extending the search
AICc_improvement <-
  AICc_fun(model_auto333) -
  AICc_fun(model_auto344)

cat("\nAICc improvement from extended search:",
    AICc_improvement, "\n")

# ============================================================
# 15. SAVE COMPARISON
# ============================================================

write.csv(
  comparison,
  file.path(
    output_dir,
    "MSARIMA_comparison_MA333_vs_MA344.csv"
  ),
  row.names = FALSE
)

cat("\nNew results saved in:\n")
cat(normalizePath(output_dir), "\n")
getwd()

### New evaluation
selected_orders_454 <- list(
  ar = c(1, 1, 1),
  i  = c(1, 0, 1),
  #ma = c(4, 5, 4)
)

timing_fixed454 <- system.time({
  
  model_fixed454 <- smooth::msarima(
    train_nst,
    orders = selected_orders_454,
    initial = "backcasting",
    bounds = "admissible",
    loss = "likelihood",
    lags = c(1, 24, 168),
    h = 0,
    holdout = FALSE,
    silent = FALSE
  )
  
})

print(model_fixed454)

cat("Estimation time (minutes):",
    timing_fixed454["elapsed"] / 60, "\n")

cat("AIC:", AIC(model_fixed454), "\n")
cat("AICc:", AICc_fun(model_fixed454), "\n")
cat("BIC:", BIC(model_fixed454), "\n")