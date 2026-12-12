using Statistics, DataFrames, Plots

############################################################
# FORECAST SETTINGS
############################################################

INTERCEPT = algoSettings.INTERCEPT
intercept_dynamics = modelSettings.intercept_dynamics

H_freeze_fc         = true
STATE_fixed_fc      = false
SV_freeze_fc        = false
INTERCEPT_freeze_fc = false

ν_student = df_student  # Must match Gibbs estimation

nPerGroup_fit = modelSettings.nPerGroup
g_new = 1

T = length(y_g)
T_all = length(x)
season = s1

forecastHorizons = collect(1:length(y_test))
nPredPerIter = 10

statTrans = ztrans
log_transform = true

obs_var_type = algoSettings.obs_var_type
state_var_type = algoSettings.state_var_type

seasonal_SV = get(modelSettings, :seasonal_SV, false)
seasonal_sv_post = seasonal_SV ? SAR_res[end] : nothing
seasonal_mean = get(modelSettings, :seasonal_mean, false)
seasonal_mean_post = seasonal_mean ?
    SAR_res[end - Int(seasonal_SV)] : nothing

@assert T_all == T * nPerGroup_fit "Training observations and grouped posterior must be aligned."
if seasonal_mean
    @assert hasproperty(seasonal_mean_post, :α_post)
    @assert seasonal_mean_post.T_all == T_all
end

scaling = algoSettings.scaling != :none
normalization = algoSettings.normalization

############################################################
# INTERCEPT SPECIFICATION
############################################################

LL = INTERCEPT && intercept_dynamics === :ll

STATIC_INTERCEPT = INTERCEPT &&
                   intercept_dynamics === :static

NO_LEVEL_INNOV = LL || STATIC_INTERCEPT

startcol = 1 + (INTERCEPT ? (LL ? 2 : 1) : 0)

if STATIC_INTERCEPT
    @assert !scaling "Static intercept with Fisher scaling not yet implemented."
end

############################################################
# INITIAL LAG VECTOR
############################################################

zₜall_orig = reverse(x[T_all-p_max[1]+1:T_all])
activeLags = activeLags_ar

############################################################
# TERMINAL POSTERIOR STATE
############################################################

θₜpost = SAR_res[1][T, :, :]
nState, nDraws = size(θₜpost)
nInnov = nState - Int(NO_LEVEL_INNOV)

log_group_ratio = log(g_new / nPerGroup_fit)

@show INTERCEPT intercept_dynamics
@show nState nInnov nDraws
@show startcol

############################################################
# VERIFY STATIC INTERCEPT
############################################################

if STATIC_INTERCEPT
    β_post = SAR_res[1][:, 1, :]
    max_intercept_change = maximum(abs, diff(β_post; dims=1))
    @assert max_intercept_change == 0.0
    @show max_intercept_change
    @show std(θₜpost[1, :])
    @show quantile(θₜpost[1, :], [0.025, 0.5, 0.975])
end

############################################################
# FISHER SCALING
############################################################

S_T = nothing
if scaling
    @assert obs_var_type != :StudentT """
    Set the verified S_T return index for StudentT
    before enabling Fisher scaling.
    """
    S_T = copy(SAR_res[10])
    @assert S_T isa AbstractMatrix
    @assert size(S_T) == (nInnov, nInnov)
    if !normalization
        S_T .*= sqrt(nPerGroup_fit / g_new)
    end
end

############################################################
# STATE INNOVATION VARIANCES
############################################################

if state_var_type == :DSP
    Hₜpost = SAR_res[2][end, :, :] .+ log_group_ratio
    μpost = SAR_res[5] .+ log_group_ratio
    ϕpost = SAR_res[4]
    @assert size(Hₜpost) == (nInnov, nDraws)
    @assert size(μpost) == size(Hₜpost)
    @assert size(ϕpost) == size(Hₜpost)

elseif state_var_type == :static
    if obs_var_type in (:SV, :SVDSP)
        static_var_post =SAR_res[algoSettings.SAR_conditional ? 10 : 11]
    elseif obs_var_type in (:static, :StudentT)
        @assert !algoSettings.SAR_conditional """
        Static state variance not returned
        for this conditional SAR.
        """
        static_var_post = SAR_res[7]
    else
        error("Unknown observation variance specification.")
    end

    Hₜpost = static_var_post .* (g_new / nPerGroup_fit)
    ϕpost = nothing
    μpost = nothing
    @assert size(Hₜpost) == (nInnov, nDraws)
    @assert all(Hₜpost .>= 0.0)
else
    error("Unknown state variance specification.")
end

@show size(θₜpost)
@show size(Hₜpost)

############################################################
# OBSERVATION NOISE
############################################################

# StudentT:
# SAR_res[3] contains the common Student-t scale,
# not the terminal conditional measurement SD.

if obs_var_type in (:static, :StudentT)
    σₑₜpost = SAR_res[3]
elseif obs_var_type in (:SV, :SVDSP)
    σₑₜpost = SAR_res[3][end, :]
    @assert length(σₑₜpost) == nDraws
    @assert all(isfinite, σₑₜpost)
    @assert all(>(0.0), σₑₜpost)

    @show quantile(σₑₜpost, [0.025, 0.5, 0.975])
else
    error("Unknown observation variance specification.")
end

@assert σₑₜpost isa AbstractVector
@assert length(σₑₜpost) == nDraws
@assert all(isfinite, σₑₜpost)
@assert all(>(0), σₑₜpost)

############################################################
# OBSERVATION VOLATILITY PARAMETERS
############################################################

σ²ₙpost = nothing
ϕ̃post = nothing
μ̃post = nothing
h̃post = nothing
σ̄²ₙpost = nothing

if obs_var_type == :SV
    μ̃post = SAR_res[6][1, :]
    ϕ̃post = SAR_res[7][1, :]
    σ̄²ₙpost = SAR_res[9][1, :]

    @assert length(μ̃post) == nDraws
@assert length(ϕ̃post) == nDraws
@assert length(σ̄²ₙpost) == nDraws

@assert all(isfinite, μ̃post)
@assert all(abs.(ϕ̃post) .< 1.0)
@assert all(isfinite, σ̄²ₙpost)
@assert all(>(0.0), σ̄²ₙpost)

@show extrema(μ̃post)
@show extrema(ϕ̃post)
@show extrema(σ̄²ₙpost)
elseif obs_var_type == :SVDSP
    μ̃post = SAR_res[6][1, :] .+ log_group_ratio
    h̃post = SAR_res[8][end, :] .+ log_group_ratio
    ϕ̃post = SAR_res[7][1, :]
end

############################################################
# FORECAST SIMULATION
############################################################

@show seasonal_mean seasonal_SV
if seasonal_mean
    mp = seasonal_mean_post
    @assert size(mp.α_post) == (2 * mp.K, nDraws)
    @assert all(isfinite, mp.α_post)
    F_future_mean = TVSAR_FORECAST.build_sv_fourier(
        maximum(forecastHorizons), mp.period, mp.K;
        first_t = T_all + 1
    )
    f_mean_future = F_future_mean * mp.α_post
    @assert all(isfinite, f_mean_future)
    @show extrema(vec(median(f_mean_future; dims=2)))
    if log_transform
        @show extrema(vec(median(exp.(sd .* f_mean_future); dims=2)))
    end
end

if seasonal_SV
    sp = seasonal_sv_post
    @assert sp.T_all == T_all
    @assert all(isapprox.(σₑₜpost,exp.(sp.h_terminal_post ./ 2)))
    F_all = TVSAR_FORECAST.build_sv_fourier(T_all + length(y_test),sp.period,sp.K)
    F_future = F_all[T_all+1:end, :]
    A_future = exp.((F_future * sp.γ_post) ./ 2)
    @show extrema(vec(median(A_future; dims=2)))
end

σₑₜpost_test = fill(median(σₑₜpost),length(σₑₜpost))
t_st = time()
yPreds, LPS_est, AE = PredLocalMultiSAR_SV_gr(
    nPredPerIter, y_test_centered, zₜall_orig,
    p1, season, statTrans,
    θₜpost, Hₜpost, ϕpost, σ²ₙpost, μpost, 
    σₑₜpost,
    #σₑₜpost_test,
    ϕ̃post, μ̃post, h̃post, σ̄²ₙpost, forecastHorizons;

    state_var_type=state_var_type,
    obs_var_type=obs_var_type,
    g_fc=g_new, INTERCEPT=INTERCEPT,

    H_freeze=H_freeze_fc,
    STATE_fixed=STATE_fixed_fc,
    SV_freeze=SV_freeze_fc,
    INTERCEPT_freeze=INTERCEPT_freeze_fc,

    use_fourier=false,
    intercept_dynamics=intercept_dynamics,
    startcol=startcol,
    p_threshold=p_threshold,

    scaling=scaling, S_T=S_T,
    δ_state=0.0, δ_sv=0.0,
    ν_student=ν_student,
    seasonal_sv_post = seasonal_sv_post,
    seasonal_mean_post = seasonal_mean_post
)

elapsed_forecast = (time() - t_st) / 60

println("Elapsed: ", elapsed_forecast, " mins")

############################################################
# HORIZON-SPECIFIC SCORES
############################################################

display(plot(forecastHorizons, LPS_est;xlabel="Forecast horizon",ylabel="LPS",legend=false))
display(plot(forecastHorizons, AE;xlabel="Forecast horizon",ylabel="Absolute error",legend=false))

############################################################
# BACK-TRANSFORMATION
############################################################

h_length = maximum(forecastHorizons)
center = train_mean
upper_threshold = 1e6
@assert isfinite(sd) && sd > 0
Y_transformed = yPreds .* sd .+ center
truth = reshape(
    log_transform ?
        exp.(y_test_centered[1:h_length] .* sd .+ center) :
        y_test_centered[1:h_length] .* sd .+ center,
    :, 1
)

y_actual = vec(truth)
@assert length(y_actual) == size(yPreds, 1)
#@assert all(isapprox.(y_actual, vec(y_test[1:h_length]); rtol=1e-8))

############################################################
# FILTER PREDICTIVE TRAJECTORIES
############################################################

valid_numerical = vec(all(isfinite, Y_transformed; dims=1))
limit = log_transform ? log(upper_threshold) : upper_threshold
valid_local = valid_numerical .&vec(all(Y_transformed .<= limit; dims=1))
nTotal_local = size(yPreds, 2)
nRetained_local = count(valid_local)
nRemoved_local = count(!, valid_local)
removal_pct = 100 * nRemoved_local / nTotal_local
@show count(valid_numerical)
@show nTotal_local nRetained_local nRemoved_local
@show removal_pct

@show maximum(abs, yPreds)
@show extrema(Y_transformed)

@assert any(valid_local) "No valid predictive trajectories."

Y_local = log_transform ? exp.(Y_transformed[:, valid_local]) : Y_transformed[:, valid_local]
@assert all(isfinite, Y_local)
@show size(Y_local)
@show extrema(Y_local)

############################################################
# UNFILTERED EMPIRICAL POINT FORECASTS
############################################################

Y_raw = log_transform ? exp.(Y_transformed[:, valid_numerical]) : Y_transformed[:, valid_numerical]
if size(Y_raw, 2) > 0 
    y_pred_median = vec(median(Y_raw; dims=2))
    y_pred_mean = vec(mean(Y_raw; dims=2))
    println("\nUnfiltered predictive performance:")
    @show mean(abs, y_actual .- y_pred_median)
    @show mean(abs, y_actual .- y_pred_mean)
    @show sqrt(mean(abs2, y_actual .- y_pred_median))
    @show sqrt(mean(abs2, y_actual .- y_pred_mean))
end

############################################################
# FILTERED POINT FORECASTS
############################################################

median_local = vec(median(Y_local; dims=2))
mean_local = vec(mean(Y_local; dims=2))
errors_median_local = y_actual .- median_local
errors_mean_local = y_actual .- mean_local
MAE_median_local = mean(abs, errors_median_local)
RMSE_median_local = sqrt(mean(abs2, errors_median_local))
MAE_mean_local = mean(abs, errors_mean_local)
RMSE_mean_local = sqrt(mean(abs2, errors_mean_local))

############################################################
# CRPS
############################################################

H = length(y_actual)
CRPS_local = zeros(H)
for h in 1:H
    draws = sort(collect(view(Y_local, h, :)))
    n = length(draws)
    CRPS_local[h] =mean(abs.(draws .- y_actual[h])) -sum((2*i-n-1)*draws[i] for i in 1:n) / n^2
end
mean_CRPS_local = mean(CRPS_local)

############################################################
# PREDICTIVE INTERVALS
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
    upper_local .- lower_local .+
    (2/α) .* max.(lower_local .- y_actual, 0.0) .+
    (2/α) .* max.(y_actual .- upper_local, 0.0)
)

############################################################
# FORECAST PERFORMANCE SUMMARY
############################################################

local_metrics = DataFrame(

    MAE_median=[MAE_median_local],
    RMSE_median=[RMSE_median_local],

    MAE_mean=[MAE_mean_local],
    RMSE_mean=[RMSE_mean_local],

    mean_LPS_unfiltered=[mean(LPS_est)],
    CRPS=[mean_CRPS_local],

    Coverage95=[Coverage95_local],
    Width95=[Width95_local],
    IS95=[IS95_local],

    nTotal=[nTotal_local],
    nRetained=[nRetained_local],
    nRemoved=[nRemoved_local],
    Removed_pct=[removal_pct]
)

println("\nFiltered predictive performance:")

show(local_metrics; allrows=true, allcols=true)

println()

############################################################
# MODEL LABEL
############################################################

intercept_label = if !INTERCEPT
    "No intercept"
elseif STATIC_INTERCEPT
    "Static intercept"
elseif LL
    "Local linear trend"
else
    "RW intercept"
end

seasonality_label = if seasonal_mean && seasonal_SV
    "Seasonal mean + volatility"
elseif seasonal_mean
    "Seasonal mean"
elseif seasonal_SV
    "Seasonal volatility"
else
    "No deterministic seasonality"
end

model_label =
    "TV-SAR($(join(p1, ","))) / $(obs_var_type) / $(intercept_label) / $(seasonality_label)"

############################################################
# PREDICTIVE DISTRIBUTION
############################################################

plt_vehicle = plot(
    forecastHorizons, median_local;

    ribbon=(
        median_local .- lower_local,
        upper_local .- median_local
    ),

    label="Predictive median / 95% interval",
    xlabel="Forecast horizon",
    ylabel="Observed series (original scale)",

    title=model_label,
    linewidth=2
)

plot!(
    plt_vehicle, forecastHorizons, y_actual;
    label="Actual",
    color=:black,
    linewidth=2
)

display(plt_vehicle)

# savefig(
#     plt_vehicle,
#     "TVSAR_vehicle_$(obs_var_type)_$(intercept_dynamics).pdf"
# )



#### It seems good forecasting - better with annual seasonality