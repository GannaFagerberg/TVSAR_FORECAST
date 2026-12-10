############################################################
# Forecast Setup
############################################################


H_freeze_fc         =  true    # Freeze DSP state innovation variance
STATE_fixed_fc      =  true   # Freeze all latent coefficient states
SV_freeze_fc        =  true   # Freeze observational volatility
INTERCEPT_freeze_fc =  true    # Freeze intercepta

nPerGroup_fit = modelSettings.nPerGroup   # 1
g_new         = 1

T      = length(y_g)
season = s1

forecastHorizons = collect(1:length(y_test))

nPredPerIter = 10
statTrans    = ztrans

log_transform = true

if algoSettings.scaling == :none
    scaling       = false
else
    scaling       = true
end

normalization = algoSettings.normalization
#local_S = false

############################################################
# Initial Lag Vector for Forecasting
############################################################

T_all = length(x)

zₜall_orig = reverse!(
    x[T_all - p_max[1] + 1:T_all]
)

activeLags = activeLags_ar

############################################################
# Posterior State at Forecast Origin
############################################################

θₜpost = SAR_res[1][T, :, :]

############################################################
# State-Innovation Variance Parameters
############################################################

if scaling
    S_T = copy(SAR_res[10])
    if !algoSettings.normalization
        S_T .*= sqrt(nPerGroup_fit / g_new)
    end
end

if algoSettings.state_var_type == :DSP

    Hₜpost = SAR_res[2][end, :, :] .-
             log(nPerGroup_fit) .+
             log(g_new)

    μpost = SAR_res[5] .-
            log(nPerGroup_fit) .+
            log(g_new)

    # Original-scale persistence
    ϕpost = SAR_res[4]

elseif algoSettings.state_var_type == :static

    if algoSettings.obs_var_type in (:SV, :SVDSP)

        if algoSettings.SAR_conditional
            static_var_post = SAR_res[10]
        else
            static_var_post = SAR_res[11]
        end

    elseif algoSettings.obs_var_type == :static

        if algoSettings.SAR_conditional
            error("Static state variance is not returned for conditional SAR with static observation variance.")
        else
            static_var_post = SAR_res[7]
        end

    else

        error("Unknown observation variance specification.")

    end

    # Convert state innovation variance to forecasting scale
    Hₜpost = static_var_post .* (g_new / nPerGroup_fit)

    ϕpost = nothing
    μpost = nothing

else

    error("Unknown state variance specification.")

end

############################################################
# Observation Variance at Forecast Origin
############################################################


if algoSettings.obs_var_type == :static
    σₑₜpost = SAR_res[3]
elseif algoSettings.obs_var_type in (:SV, :SVDSP)
    σₑₜpost = SAR_res[3][end, :]
else
    error("Unknown observation variance specification.")
end

@assert σₑₜpost isa AbstractVector
@assert length(σₑₜpost) == size(θₜpost, 2)
@assert all(isfinite, σₑₜpost)
@assert all(>(0), σₑₜpost)
############################################################
# Optional Fourier Terms
############################################################

if use_fourier

    fourier_coeffs = SAR_res[11][:, 25, :]   # static

    # fourier_coeffs = SAR_res[12]
    # fourier_coeffs = SAR_res[8]

    F_future = build_future_fourier_matrix(
        forecastHorizons;
        period = 24 * 365,
        K      = div(size(fourier_coeffs, 1), 2),
        t_last = T_all
    )

    S_future = F_future * fourier_coeffs

    four_s = reshape(
        S_future,
        size(S_future, 1),
        1,
        size(S_future, 2)
    )

    plot_state(
        four_s;
        prefix   = "Errors",
        ylim     = (-0.9, 0.9),
        xlim     = (0, 336),
        true_phi = nothing
    )

end


############################################################
# Optional SV / SVDSP Posterior Parameters
############################################################

σ²ₙpost = nothing
ϕ̃post   = nothing
μ̃post   = nothing
h̃post   = nothing
σ̄²ₙpost = nothing

# ----------------------------------------------------------
# Standard stochastic volatility
# ----------------------------------------------------------

if algoSettings.obs_var_type == :SV

    μ̃post   = SAR_res[6][1, :]
    ϕ̃post   = SAR_res[7][1, :]
    σ̄²ₙpost = SAR_res[9][1, :]

# ----------------------------------------------------------
# DSP stochastic volatility
# ----------------------------------------------------------

elseif algoSettings.obs_var_type == :SVDSP

    # Convert from estimation to forecasting group size
    log_group_ratio = log(g_new) - log(nPerGroup_fit)

    # Grouped DSP long-run mean
    μ̃post = SAR_res[6][1, :] .+ log_group_ratio

    # Terminal grouped DSP log-innovation variance
    h̃post = SAR_res[8][end, :] .+ log_group_ratio

    # Persistence is already on the ORIGINAL time scale
    ϕ̃post = SAR_res[7][1, :]

    σ̄²ₙpost = nothing

end

############################################################
# Forecast Simulation
############################################################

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
    σₑₜpost_test ,
    #σₑₜpost,
    ϕ̃post,
    μ̃post,
    h̃post,
    σ̄²ₙpost,
    forecastHorizons;

    state_var_type = state_var_type,
    obs_var_type   = obs_var_type,
    g_fc           = g_new,
    INTERCEPT      = INTERCEPT,

    H_freeze         = H_freeze_fc,
    STATE_fixed      = STATE_fixed_fc,
    SV_freeze        = SV_freeze_fc,
    INTERCEPT_freeze = INTERCEPT_freeze_fc,

    use_fourier        = false,
    intercept_dynamics = intercept_dynamics,
    startcol           = 2,
    p_threshold        = p_threshold,

    scaling = scaling,
    S_T     = scaling ? S_T : nothing,

    δ_state = 0.0,
    δ_sv    = 0.0
)

t_end = time()

println("Elapsed: ", (t_end - t_st) / 60, " mins")



############################################################
# Forecast Diagnostics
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
    ylabel = "Absolute error",
    legend = false
)


############################################################
# Extract Forecast Results
############################################################


h_length = maximum(forecastHorizons)

y_h50 = reshape(
    yPreds,
    length(y_test[1:h_length]),
    1,
    size(yPreds, 2)
)


############################################################
# Transform Forecasts Back
############################################################


y_mat = reshape(y_test_centered , :, 1)

if log_transform
    res_transf = exp.(y_h50 .* sd .+ train_mean)
    truth = exp.(y_mat[1:h_length, :] .* sd .+ train_mean)
else
    res_transf = y_h50 .* sd .+ train_mean
    truth = y_mat[1:h_length, :] .* sd .+ train_mean
end

#truth = reshape(y_test[1:h_length], :, 1)
############################################################
# Plot Forecast Distribution and Truth
############################################################

plt_vehicle=plot_state(
# res_transf[1:forecastHorizons,:,:] .+
    # future_seasonal[1:forecastHorizons];
    res_transf[1:h_length, :, :];
    prefix   = "TV-SAR(1,2)s=12",
    ylim     = (0, 500000),
    xlim     = (0, length(forecastHorizons)),
    true_phi = truth,
    alpha    = 0.05,
    use_hdi  = true
)

display(plt_vehicle)

save_dir = raw"C:\Users\Anna Fagerberg\JuliaPackages\TVSAR_FORECAST\real_data\vehicle"
savefig(
    plt_vehicle,
    joinpath(save_dir, "TVSAR_vehicle_forecast.pdf")
)


#############################



############################################################
# MAE and RMSE on the Original Scale
############################################################

using Statistics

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

# Additional metrics for the predictive mean
MAE_mean = mean(abs.(errors_mean))

# Report results
println("Forecast performance on the original scale:")
println("MAE (median) = ", round(MAE; digits = 3))
println("MAE (mean)   = ", round(MAE_mean; digits = 3))
println("MSE          = ", round(MSE; digits = 3))
println("RMSE         = ", round(RMSE; digits = 3))
println("Mean LPS     = ", round(mean(LPS_est); digits = 6))


### Extreme
using Statistics

############################################################
# Reverse normalization
############################################################

center = train_mean

@assert isfinite(sd) && sd > 0

Y_transformed = yPreds .* sd .+ center


############################################################
# Filter extreme predictive trajectories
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

nTotal_local   = size(yPreds, 2)
nRemoved_local = count(!, valid_local)
nRetained_local = count(valid_local)

removal_pct = 100 * nRemoved_local / nTotal_local

@show sd
@show center

@show nTotal_local
@show nRetained_local
@show nRemoved_local
@show removal_pct

@show maximum(abs, yPreds)
@show extrema(Y_transformed)

@assert any(valid_local) "No valid predictive trajectories."


############################################################
# Back-transform retained forecasts to original scale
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
# Predictive median and mean
############################################################

median_local = vec(median(Y_local, dims=2))
mean_local   = vec(mean(Y_local, dims=2))

# Use the already correctly back-transformed observations
y_actual = vec(truth)

@assert length(y_actual) == size(Y_local, 1)


############################################################
# Forecast errors
############################################################

errors_median_local = y_actual .- median_local
errors_mean_local   = y_actual .- mean_local


############################################################
# Forecast performance on the original scale
############################################################

MAE_median_local  = mean(abs, errors_median_local)
MSE_median_local  = mean(abs2, errors_median_local)
RMSE_median_local = sqrt(MSE_median_local)

MAE_mean_local  = mean(abs, errors_mean_local)
MSE_mean_local  = mean(abs2, errors_mean_local)
RMSE_mean_local = sqrt(MSE_mean_local)


############################################################
# CRPS on the original scale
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
# 95% prediction intervals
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

Width95_local = mean(upper_local .- lower_local)

α = 0.05

IS95_local = mean(
    (upper_local .- lower_local) .+
    (2 / α) .* max.(lower_local .- y_actual, 0.0) .+
    (2 / α) .* max.(y_actual .- upper_local, 0.0)
)


############################################################
# Report forecast performance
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
# Summary table
############################################################

using DataFrames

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

show(local_metrics; allrows=true, allcols=true)