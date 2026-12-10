using Statistics, DataFrames, Plots

############################################################
# Forecast Simulation
############################################################
x = logy_detrended
y_test_centered = logy_test_detrended

t_st = time()

yPreds, LPS_est, AE = PredLocalMultiSAR_SV_gr(
    nPredPerIter,
    y_test_centered,
    zₜall_orig,
    p1,
    season,
    statTrans,
    θₜpost,
    Hₜpost,
    ϕpost,
    σ²ₙpost,
    μpost,
    σₑₜpost,
    ϕ̃post,
    μ̃post,
    h̃post,
    σ̄²ₙpost,
    forecastHorizons;
    state_var_type      = state_var_type,
    obs_var_type        = obs_var_type,
    g_fc                = g_new,
    INTERCEPT           = INTERCEPT,

    H_freeze            = false,
    STATE_fixed         = true,
    SV_freeze           = true,
    INTERCEPT_freeze    = true,

    use_fourier         = false,
    intercept_dynamics  = intercept_dynamics,
    startcol            = 2,
    p_threshold         = p_threshold,

    scaling             = scaling,
    S_T                 = nothing
)

t_end = time()

println(
    "Elapsed: ",
    (t_end - t_st) / 60,
    " mins"
)


############################################################
# Forecast Diagnostics — Detrended Scale
############################################################

# ----------------------------------------------------------
# Log predictive score
# ----------------------------------------------------------

plot(
    forecastHorizons,
    LPS_est;
    xlabel = "Forecast horizon",
    ylabel = "LPS",
    legend = false
)


# ----------------------------------------------------------
# Absolute forecast error
# ----------------------------------------------------------

plot(
    forecastHorizons,
    AE;
    xlabel = "Forecast horizon",
    ylabel = "Absolute error — detrended scale",
    legend = false
)


############################################################
# Extract Forecast Results
############################################################

h_length = maximum(forecastHorizons)

@assert size(yPreds, 1) == h_length
@assert length(trend_test) >= h_length
@assert length(y_test) >= h_length

y_h50 = reshape(
    yPreds,
    h_length,
    1,
    size(yPreds, 2)
)


############################################################
# Deterministic Trend — Forecast Horizon
############################################################

# Trend on the log scale
trend_future = trend_test[1:h_length]

# For three-dimensional predictive arrays
trend_3d = reshape(trend_future, h_length, 1, 1)

# For two-dimensional predictive arrays
trend_2d = reshape(trend_future, h_length, 1)

@show extrema(trend_future)


############################################################
# Transform Forecasts Back — Restore Deterministic Trend
############################################################

h_length = maximum(forecastHorizons)

trend_future = trend_test[1:h_length]

trend_3d = reshape(trend_future, h_length, 1, 1)
trend_2d = reshape(trend_future, h_length, 1)

# Restore the trend and exponentiate
res_transf = exp.(y_h50 .+ trend_3d)

# Actual observations — directly from the original data
truth = reshape(y_test[1:h_length], :, 1)

@show size(res_transf)
@show extrema(res_transf)
@show extrema(truth)


# ----------------------------------------------------------
# Verify the back-transformation of the observations
# ----------------------------------------------------------

@assert isapprox(
    vec(truth),
    y_test[1:h_length]
) "Incorrect back-transformation of test observations."

@show size(res_transf)
@show extrema(res_transf)
@show extrema(truth)


@show sd
@show train_mean
@show log_transform

@show maximum(abs.(
    y_test_centered .+ trend_test .- log.(y_test)
))

############################################################
# Plot Forecast Distribution and Truth
############################################################

plt_vehicle = plot_state(
    res_transf[1:h_length, :, :];
    prefix   = "TV-SAR — deterministic trend",
    ylim     = (0, 500000),
    xlim     = (0, length(forecastHorizons)),
    true_phi = truth,
    alpha    = 0.05,
    use_hdi  = true
)

display(plt_vehicle)


############################################################
# Save Forecast Plot
############################################################

save_dir = raw"C:\Users\Anna Fagerberg\JuliaPackages\TVSAR_FORECAST\real_data\vehicle"

savefig(
    plt_vehicle,
    joinpath(
        save_dir,
        "TVSAR_vehicle_forecast_detrended.pdf"
    )
)


############################################################
# MAE and RMSE on the Original Scale — Unfiltered
############################################################

# Posterior predictive mean at each forecast horizon
y_pred_mean = vec(mean(res_transf; dims = 3))

# Posterior predictive median
y_pred_median = vec(median(res_transf; dims = 3))

# Observed values on the original scale
y_true = vec(truth)

# Forecast errors
errors_mean   = y_true .- y_pred_mean
errors_median = y_true .- y_pred_median

# Point forecast performance
MAE  = mean(abs.(errors_median))
MSE  = mean(errors_mean.^2)
RMSE = sqrt(MSE)

# Additional metrics
MAE_mean    = mean(abs.(errors_mean))
RMSE_median = sqrt(mean(abs2, errors_median))

println("\nUnfiltered forecast performance on original scale:")
println("------------------------------------------------")

println("MAE (median)  = ", round(MAE; digits = 3))
println("MAE (mean)    = ", round(MAE_mean; digits = 3))
println("RMSE (median) = ", round(RMSE_median; digits = 3))
println("RMSE (mean)   = ", round(RMSE; digits = 3))
println("MSE (mean)    = ", round(MSE; digits = 3))
println("Mean LPS      = ", round(mean(LPS_est); digits = 6))


############################################################
# Reverse Normalization and Restore Deterministic Trend
############################################################

center = train_mean

@assert isfinite(sd) && sd > 0

# Predictive draws on the original log scale
# BEFORE exponentiation

Y_transformed =
    yPreds .* sd .+
    center .+
    trend_2d

@show size(Y_transformed)


############################################################
# Filter Extreme Predictive Trajectories
############################################################

upper_threshold = 1e6

if log_transform

    valid_local = vec(
        all(
            isfinite.(Y_transformed) .&
            (Y_transformed .<= log(upper_threshold)),
            dims = 1
        )
    )

else

    valid_local = vec(
        all(
            isfinite.(Y_transformed) .&
            (Y_transformed .<= upper_threshold),
            dims = 1
        )
    )

end

nTotal_local    = size(yPreds, 2)
nRemoved_local  = count(!, valid_local)
nRetained_local = count(valid_local)

removal_pct = 100 * nRemoved_local / nTotal_local

@show sd
@show center
@show extrema(trend_future)

@show nTotal_local
@show nRetained_local
@show nRemoved_local
@show removal_pct

@show maximum(abs, yPreds)
@show extrema(Y_transformed)

@assert any(valid_local) "No valid predictive trajectories."


############################################################
# Back-transform Retained Forecasts to Original Scale
############################################################

if log_transform

    Y_local = exp.(Y_transformed[:, valid_local])

else

    Y_local = Y_transformed[:, valid_local]

end

@show size(Y_local)
@show extrema(Y_local)

@assert all(isfinite, Y_local)


############################################################
# Predictive Median and Mean
############################################################

median_local = vec(median(Y_local; dims = 2))
mean_local   = vec(mean(Y_local; dims = 2))

# Actual observations on the original VMT scale
y_actual = vec(truth)

@assert length(y_actual) == size(Y_local, 1)

@assert isapprox(
    y_actual,
    y_test[1:h_length]
)


############################################################
# Forecast Errors
############################################################

errors_median_local = y_actual .- median_local
errors_mean_local   = y_actual .- mean_local


############################################################
# Forecast Performance on the Original Scale
############################################################

MAE_median_local  = mean(abs, errors_median_local)
MSE_median_local  = mean(abs2, errors_median_local)
RMSE_median_local = sqrt(MSE_median_local)

MAE_mean_local  = mean(abs, errors_mean_local)
MSE_mean_local  = mean(abs2, errors_mean_local)
RMSE_mean_local = sqrt(MSE_mean_local)


############################################################
# CRPS on the Original Scale
############################################################

H = length(y_actual)

CRPS_local = zeros(H)

for h in 1:H

    draws = sort(collect(view(Y_local, h, :)))
    n = length(draws)

    CRPS_local[h] =
        mean(abs.(draws .- y_actual[h])) -
        sum(
            (2*i - n - 1) * draws[i]
            for i in 1:n
        ) / n^2

end

mean_CRPS_local = mean(CRPS_local)


############################################################
# 95% Prediction Intervals
############################################################

lower_local = [
    quantile(view(Y_local, h, :), 0.025)
    for h in 1:H
]

upper_local = [
    quantile(view(Y_local, h, :), 0.975)
    for h in 1:H
]

Coverage95_local = mean(
    (y_actual .>= lower_local) .&
    (y_actual .<= upper_local)
)

Width95_local = mean(
    upper_local .- lower_local
)

α = 0.05

IS95_local = mean(
    (upper_local .- lower_local) .+
    (2 / α) .* max.(lower_local .- y_actual, 0.0) .+
    (2 / α) .* max.(y_actual .- upper_local, 0.0)
)


############################################################
# Report Forecast Performance
############################################################

println("\nFiltered forecast performance on original scale:")
println("------------------------------------------------")

@show MAE_median_local
@show RMSE_median_local

@show MAE_mean_local
@show RMSE_mean_local

@show mean_CRPS_local

@show Coverage95_local
@show Width95_local
@show IS95_local

@show nRemoved_local
@show removal_pct

println("\nUnfiltered log predictive score:")
@show mean(LPS_est)


############################################################
# Summary Table
############################################################

local_metrics = DataFrame(

    MAE_median = [MAE_median_local],
    RMSE_median = [RMSE_median_local],

    MAE_mean = [MAE_mean_local],
    RMSE_mean = [RMSE_mean_local],

    mean_LPS_unfiltered = [mean(LPS_est)],

    CRPS = [mean_CRPS_local],

    Coverage95 = [Coverage95_local],
    Width95 = [Width95_local],
    IS95 = [IS95_local],

    nTotal = [nTotal_local],
    nRetained = [nRetained_local],
    nRemoved = [nRemoved_local],
    Removed_pct = [removal_pct]

)

show(local_metrics; allrows = true, allcols = true)


############################################################
# Plot Filtered Forecasts with Deterministic Trend
############################################################

plt_filtered = plot(
    time_test[1:H],
    median_local;
    ribbon = (
        median_local .- lower_local,
        upper_local .- median_local
    ),
    fillalpha = 0.20,
    color = :steelblue,
    linewidth = 2,
    label = "Predictive median and 95% PI",
    ylabel = "Vehicle miles traveled",
    xlabel = "Date",
    title = "TV-SAR — detrended data",
    legend = :bottomright,
    size = (1000, 500)
)

plot!(
    plt_filtered,
    time_test[1:H],
    y_actual;
    color = :black,
    linewidth = 2,
    label = "Observed VMT"
)

plot!(
    plt_filtered,
    time_test[1:H],
    exp.(trend_future);
    color = :red,
    linestyle = :dash,
    linewidth = 2,
    label = "Deterministic trend"
)

display(plt_filtered)