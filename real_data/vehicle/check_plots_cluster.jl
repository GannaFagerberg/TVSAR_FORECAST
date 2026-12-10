using TVSAR_FORECAST
using JLD2
using Plots
using Statistics
using Dates

# ============================================================
# 1. LOAD SAVED MINI-RUN RESULTS
# ============================================================

model_name = "SAR11"
origin_id = 1

plot_results_dir = joinpath(
    get(
        ENV,
        "TVSAR_RESULTS_DIR",
        joinpath(homedir(), "TVSAR_VEHICLE_SELECTION_SVDSP_V3")
    ),
    "mini"
)

path = joinpath(
    plot_results_dir,
    model_name,
    "origin_$(lpad(string(origin_id), 4, '0')).jld2"
)

@assert isfile(path) "Result file not found: $path"

d = JLD2.load(path)

# ============================================================
# 2. EXTRACT HISTORICAL POSTERIOR DRAWS
# ============================================================

theta_history = d["theta_history"]
timestamp_train = d["timestamp_train"]

p_reg = Int(d["p"][1])
p_seas = Int(d["p"][2])

n_time, n_states, n_draws = Base.size(theta_history)

@assert length(timestamp_train) == n_time
@assert n_states == 1 + p_reg + p_seas

# ============================================================
# 3. SEPARATE INTERCEPT, REGULAR AND SEASONAL STATES
# ============================================================

# Intercept — no transformation
theta_intercept = theta_history[:, 1:1, :]

# Regular AR block
idx_regular = 2:(1+p_reg)
theta_regular = theta_history[:, idx_regular, :]

# Seasonal AR block
idx_seasonal = (2+p_reg):(1+p_reg+p_seas)
theta_seasonal = theta_history[:, idx_seasonal, :]

# Validate dimensions
@assert Base.size(theta_intercept) == (n_time, 1, n_draws)
@assert Base.size(theta_regular) == (n_time, p_reg, n_draws)
@assert Base.size(theta_seasonal) == (n_time, p_seas, n_draws)

@show Base.size(theta_history)
@show Base.size(theta_intercept)
@show Base.size(theta_regular)
@show Base.size(theta_seasonal)

# ============================================================
# 4. TRANSFORM REGULAR AND SEASONAL AR COEFFICIENTS
# ============================================================

TVSAR_FORECAST.ARMA_THRESHOLD[] = 0.99

phi_regular = transform_theta(
    theta_regular;
    ztrans = "partials",
    negative_signs = true
)

phi_seasonal = transform_theta(
    theta_seasonal;
    ztrans = "partials",
    negative_signs = true
)

# Combine transformed coefficients with untransformed intercept
theta_transformed = cat(
    theta_intercept,
    phi_regular,
    phi_seasonal;
    dims = 2
)

# Validate transformed dimensions
@assert Base.size(phi_regular) == Base.size(theta_regular)
@assert Base.size(phi_seasonal) == Base.size(theta_seasonal)
@assert Base.size(theta_transformed) == Base.size(theta_history)

@show Base.size(theta_transformed)

# ============================================================
# 4. TRANSFORM AR COEFFICIENTS
# ============================================================

# Use the same threshold and transformation as estimation
TVSAR_FORECAST.ARMA_THRESHOLD[] = d["p_threshold"]

# Regular AR polynomial
phi_regular = transform_theta(
    theta_regular;
    ztrans = d["ztrans"],
    negative_signs = true
)

# Seasonal AR polynomial
phi_seasonal = transform_theta(
    theta_seasonal;
    ztrans = d["ztrans"],
    negative_signs = true
)

# Validate transformed dimensions
@assert size(phi_regular) == size(theta_regular)
@assert size(phi_seasonal) == size(theta_seasonal)

@assert all(isfinite, phi_regular)
@assert all(isfinite, phi_seasonal)

# Combine all coefficients
# Intercept remains untransformed

theta_transformed = cat(
    theta_intercept,
    phi_regular,
    phi_seasonal;
    dims = 2
)

@assert size(theta_transformed) == size(theta_history)

@show size(theta_transformed)

# ============================================================
# 5. PLOTTING FUNCTION
# ============================================================

function plot_vehicle_history(
    draws,
    dates;
    prefix = "Coefficient",
    level = 0.95
)

    ntime, ncoef, ndraw = size(draws)

    @assert length(dates) == ntime
    @assert 0 < level < 1

    tail = (1 - level) / 2

    figures = []

    for j in 1:ncoef

        med = [
            median(view(draws, t, j, :))
            for t in 1:ntime
        ]

        lower = [
            quantile(view(draws, t, j, :), tail)
            for t in 1:ntime
        ]

        upper = [
            quantile(view(draws, t, j, :), 1 - tail)
            for t in 1:ntime
        ]

        plt = plot(
            dates,
            med;
            ribbon = (
                med .- lower,
                upper .- med
            ),
            color = :steelblue,
            fillalpha = 0.20,
            linewidth = 1.5,
            title = ncoef == 1 ? prefix : "$prefix $j",
            ylabel = "Coefficient",
            legend = false,
            grid = false,
            framestyle = :box
        )

        push!(figures, plt)
    end

    return plot(
        figures...;
        layout = (ncoef, 1),
        size = (1100, 300 * ncoef),
        link = :x
    )
end

# ============================================================
# 6. PLOT INTERCEPT — UNTRANSFORMED
# ============================================================

fig_intercept = plot_vehicle_history(
    theta_intercept,
    timestamp_train;
    prefix = "Time-varying intercept"
)

display(fig_intercept)

# ============================================================
# 7. PLOT REGULAR AR COEFFICIENTS
# ============================================================

fig_regular = plot_vehicle_history(
    phi_regular,
    timestamp_train;
    prefix = "Regular AR coefficient"
)

display(fig_regular)

# ============================================================
# 8. PLOT SEASONAL AR COEFFICIENTS
# ============================================================

fig_seasonal = plot_vehicle_history(
    phi_seasonal,
    timestamp_train;
    prefix = "Seasonal AR coefficient"
)

display(fig_seasonal)

# ============================================================
# 9. HISTORICAL OBSERVATION VARIANCE
# ============================================================

sigma_e_history = d["sigma_e_history"]

@show Base.size(sigma_e_history)

@assert Base.size(sigma_e_history, 1) == length(timestamp_train)

# Convert standard deviations to variances
sigma2_e_history = sigma_e_history .^ 2


# Time × state × posterior draw
sigma2_e_3d = reshape(
    sigma2_e_history,
    Base.size(sigma2_e_history, 1),
    1,
    Base.size(sigma2_e_history, 2)
)

fig_obs_variance = plot_vehicle_history(
    sigma2_e_3d,
    timestamp_train;
    prefix = "Time-varying observation variance"
)

plot!(
    fig_obs_variance;
    ylabel = "Observation variance"
)

display(fig_obs_variance)


sigma_e_3d = reshape(
    sigma_e_history,
    Base.size(sigma_e_history, 1),
    1,
    Base.size(sigma_e_history, 2)
)

fig_obs_sd = plot_vehicle_history(
    sigma_e_3d,
    timestamp_train;
    prefix = "Time-varying observation standard deviation"
)

plot!(
    fig_obs_sd;
    ylabel = "Observation standard deviation"
)

display(fig_obs_sd)



# ============================================================
# 9. EXTRACT POSTERIOR PREDICTIVE DRAWS
# ============================================================

d = JLD2.load(path)

yPred = d["yPred"]
y_test = d["y_test"]
x_train = d["x_train"]

timestamp_test = d["timestamp_test"]
timestamp_train = d["timestamp_train"]

center_value = d["center_value"]

n_horizons, n_predictive = Base.size(yPred)

@show Base.size(yPred)
@show length(y_test)
@show first(timestamp_test)
@show last(timestamp_test)

@assert n_horizons == 24
@assert length(y_test) == n_horizons
@assert length(timestamp_test) == n_horizons
@assert all(isfinite, yPred)

function plot_vehicle_forecast(
    train,
    test,
    predictive_draws,
    dates_train,
    dates_test;
    n_history = 36,
    ylabel_text = "Observations",
    title_text = "Posterior predictive distribution"
)

    nh, nd = Base.size(predictive_draws)

    @assert length(test) == nh
    @assert length(dates_test) == nh
    @assert length(dates_train) == length(train)

    # --------------------------------------------------------
    # Posterior predictive quantiles
    # --------------------------------------------------------

    pred_median = [
        median(view(predictive_draws, h, :))
        for h in 1:nh
    ]

    lower80 = [
        quantile(view(predictive_draws, h, :), 0.10)
        for h in 1:nh
    ]

    upper80 = [
        quantile(view(predictive_draws, h, :), 0.90)
        for h in 1:nh
    ]

    lower95 = [
        quantile(view(predictive_draws, h, :), 0.025)
        for h in 1:nh
    ]

    upper95 = [
        quantile(view(predictive_draws, h, :), 0.975)
        for h in 1:nh
    ]

    # --------------------------------------------------------
    # Historical observations
    # --------------------------------------------------------

    idx = max(1, length(train)-n_history+1):length(train)

    plt = plot(
        dates_train[idx],
        train[idx];
        color = :black,
        linewidth = 1.8,
        label = "Training observations",
        xlabel = "Time",
        ylabel = ylabel_text,
        title = title_text,
        grid = false,
        framestyle = :box,
        size = (1200, 500),
        legend = :topleft
    )

    # --------------------------------------------------------
    # 95% predictive interval
    # --------------------------------------------------------

    plot!(
        plt,
        dates_test,
        pred_median;
        ribbon = (
            pred_median .- lower95,
            upper95 .- pred_median
        ),
        color = :steelblue,
        fillalpha = 0.15,
        linewidth = 0,
        label = "95% predictive interval"
    )

    # --------------------------------------------------------
    # 80% predictive interval
    # --------------------------------------------------------

    plot!(
        plt,
        dates_test,
        pred_median;
        ribbon = (
            pred_median .- lower80,
            upper80 .- pred_median
        ),
        color = :steelblue,
        fillalpha = 0.30,
        linewidth = 0,
        label = "80% predictive interval"
    )

    # --------------------------------------------------------
    # Predictive median
    # --------------------------------------------------------

    plot!(
        plt,
        dates_test,
        pred_median;
        color = :blue,
        linewidth = 2,
        label = "Predictive median"
    )

    # --------------------------------------------------------
    # Actual future observations
    # --------------------------------------------------------

    plot!(
        plt,
        vcat(dates_train[end:end], dates_test),
        vcat(train[end:end], test);
        color = :black,
        linewidth = 1.8,
        marker = :circle,
        markersize = 3,
        label = "Actual observations"
    )

    # Forecast origin
    vline!(
        plt,
        [first(dates_test)];
        color = :grey,
        linestyle = :dash,
        linewidth = 1.2,
        label = "Forecast start"
    )

    return plt
end

fig_forecast_log = plot_vehicle_forecast(
    x_train .+ center_value,
    y_test .+ center_value,
    yPred .+ center_value,
    timestamp_train,
    timestamp_test;
    n_history = 36,
    ylabel_text = "Log vehicle miles travelled",
    title_text = "$model_name — Log-scale forecasts"
)

display(fig_forecast_log)



# Back-transform each predictive trajectory
yPred_raw = exp.(yPred .+ center_value)

# Back-transform historical observations
x_train_raw = exp.(x_train .+ center_value)

# Actual future observations
y_test_raw = d["y_test_raw"]

fig_forecast_raw = plot_vehicle_forecast(
    x_train_raw,
    y_test_raw,
    yPred_raw,
    timestamp_train,
    timestamp_test;
    n_history = 36,
    ylabel_text = "Vehicle miles travelled",
    title_text = "$model_name — 24-month forecasts"
)

display(fig_forecast_raw)

### Ind trajectories
using Random

rng = MersenneTwister(1234)

n_paths = min(100, Base.size(yPred_raw, 2))

idx_paths = randperm(
    rng,
    Base.size(yPred_raw, 2)
)[1:n_paths]

fig_paths = plot(
    timestamp_test,
    yPred_raw[:, idx_paths];
    color = :steelblue,
    alpha = 0.10,
    linewidth = 0.7,
    label = false,
    size = (1200, 500),
    title = "$model_name — Predictive trajectories",
    ylabel = "Vehicle miles travelled",
    xlabel = "Time",
    grid = false
)

plot!(
    fig_paths,
    timestamp_test,
    y_test_raw;
    color = :black,
    linewidth = 2.5,
    marker = :circle,
    label = "Actual observations"
)

display(fig_paths)

### Covergae

lower95 = [
    quantile(view(yPred_raw, h, :), 0.025)
    for h in 1:n_horizons
]

upper95 = [
    quantile(view(yPred_raw, h, :), 0.975)
    for h in 1:n_horizons
]

inside95 = (y_test_raw .>= lower95) .&
           (y_test_raw .<= upper95)

coverage95 = mean(inside95)

@show coverage95
@show sum(inside95)
@show mean(upper95 .- lower95)
@show d["mean_LPS"]