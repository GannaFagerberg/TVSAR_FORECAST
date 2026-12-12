############################################################
# Model Type and Configuration
############################################################

using Revise
using Pkg
Pkg.activate(raw"C:\Users\Anna Fagerberg\JuliaPackages\TVSAR_FORECAST")
using TVSAR_FORECAST 

using Revise
using PDMats
using LinearAlgebra
using Random
using BandedMatrices
using Plots
using Statistics

#using Pkg
#Pkg.activate(raw"C:\Users\Anna Fagerberg\JuliaPackages\TVSAR_FORECAST.jl")
#using TVSAR_FORECAST 

# ----------------------------------------------------------
# Deterministic Fourier terms
# ----------------------------------------------------------

# deterministic_fourier = false

# if deterministic_fourier
#     x_all = x_data - s_year
# else
#     x_all = x_data
# end


############################################################
# Australian Electricity Demand — Victoria
# Rolling-window forecast evaluation: origins 21–72
############################################################

using Revise
using TVSAR_FORECAST
using CSV
using DataFrames
using Dates
using Statistics
using Plots

# ============================================================
# 1. Load data
# ============================================================

data_dir = raw"C:\Users\Anna Fagerberg\Desktop\PROJECTS IN JULIA\DATA"

df = CSV.read(
    joinpath(data_dir, "AustralianElecPriceDemand202512_hourly.csv"),
    DataFrame
)

df.datetime = DateTime.(df.datetime)
sort!(df, :datetime)

# ============================================================
# 2. Forecast experiment settings
# ============================================================

origin = 21

nTrain = 43200
H = 168

nPerGroup = 720
origin_spacing = 168

TRAIN_START  = DateTime(2015, 3, 15, 8)
FIRST_ORIGIN = DateTime(2020, 2, 17, 8)

@assert origin in 21:72
@assert nTrain % nPerGroup == 0

# ============================================================
# 3. Identify training and test samples
# ============================================================

dates = df.datetime

train_start_idx = findfirst(==(TRAIN_START), dates)
first_origin_idx = findfirst(==(FIRST_ORIGIN), dates)

@assert !isnothing(train_start_idx)
@assert !isnothing(first_origin_idx)

@assert first_origin_idx - train_start_idx == nTrain

# Original cluster origin numbering
test_start_idx = first_origin_idx +
                 (origin - 1) * origin_spacing

test_end_idx = test_start_idx + H - 1

train_end_idx = test_start_idx - 1
train_start_idx = train_end_idx - nTrain + 1

@assert train_start_idx >= 1
@assert test_end_idx <= nrow(df)

df_train = df[train_start_idx:train_end_idx, :]
df_test  = df[test_start_idx:test_end_idx, :]

# ------------------------------------------------------------
# Training and test dates
# ------------------------------------------------------------

train_start = first(df_train.datetime)
train_end   = last(df_train.datetime)

test_start = first(df_test.datetime)
test_end   = last(df_test.datetime)

@show origin
@show train_start
@show train_end
@show test_start
@show test_end

# ============================================================
# 4. Extract training and test observations
# ============================================================

# Training data
y_train = Float64.(df_train.demand_VIC)
data_train = copy(y_train)

time_train = df_train.datetime
timestamp_train = df_train.datetime

# Test data
y_test_raw = Float64.(df_test.demand_VIC)

time_test = df_test.datetime
timestamp_test = df_test.datetime

# ============================================================
# 5. Validation
# ============================================================

@assert length(y_train) == nTrain
@assert length(y_test_raw) == H

@assert last(time_train) + Hour(1) == first(time_test)

@assert all(y_train .> 0)
@assert all(y_test_raw .> 0)

@assert length(y_train) % nPerGroup == 0

@show length(y_train)
@show length(y_test_raw)
@show length(y_train) ÷ nPerGroup

@show first(timestamp_train)
@show last(timestamp_train)

@show first(timestamp_test)
@show last(timestamp_test)

# ============================================================
# 6. Transformation — same as on the cluster
# ============================================================
logy = log.(y_train)
sd = 1.0
train_mean = median(logy[1:30])
# Centered log training observations
x = logy ./ sd .- train_mean
x_train = copy(x)

# Centered log test observations
y_test_centered = log.(y_test_raw) ./ sd .- train_mean
y_test = copy(y_test_centered)
forecast_horizon = H

@show train_mean
@show extrema(x)
@show extrema(y_test_centered)

# Verify inverse transformation
@assert all(isapprox.(exp.((x .+ train_mean) .* sd), y_train))
@assert all(isapprox.(exp.((y_test_centered .+ train_mean) .* sd), y_test_raw))

# ============================================================
# 7. Plot training and test observations
# ============================================================
plot(timestamp_train,x;xlabel = "Date",ylabel = "Centered log demand",title = "Training sample — Origin $origin",label = false)
plot(timestamp_test,y_test_raw;xlabel = "Date",ylabel = "Demand (MW)",title = "Test sample — Origin $origin",label = false)

############################################################
# Data
############################################################

x = x_train
T = length(x)
# T /(30)


############################################################
# Model Specification
############################################################
#use_fourier = false # have nor embedded here yet
scaled      = false
fisher_informed_prior_to = false # maybe stabler tarjetories

#model_type = :SMA
model_type  = :SAR
#model_type = :SARMA

SAR_conditional = model_type == :SAR ? false : false

# Variance specification
obs_var_type   = :SVDSP  # :SV, :SVDSP, :static, :StudentT
state_var_type = :DSP

INTERCEPT = true
intercept_dynamics =  :rw #:rw, :ll, :static
startcol = INTERCEPT ? (intercept_dynamics == :ll ? 3 : 2) : 1
df_student = 3.0

# Deterministic annual mean seasonality
seasonal_mean   = false
period_mean     = 24 * 365
K_mean          = 2
σ₀_mean_fourier = 0.1

# Deterministic annual measurement volatility seasonality
seasonal_SV     = false
period_SV       = 24*365
K_SV            = 2
σ₀_SV_fourier   = 1.0/sqrt(2)

nPerGroup = 24*30

############################################################
#  Model specification, etc
############################################################

if model_type == :SMA

    season = s1 = s2 = [1, 24, 24*7, 24*364]
    p      = p1 = p2 = [2, 1, 1, 1]
    pFit   = sum(p2)

elseif model_type == :SARMA

    s1 = s2 = [1, 24, 24*7]
    p1 = [2, 1, 1]
    p2 = [1, 1, 1]
    pFit = sum(p1) + sum(p2)

elseif model_type == :SAR

    season = s1 = s2 = [1, 24, 24*7]
    p      = p1 = p2 = [2, 3, 3]
    pFit   = sum(p1)

else
    error("model_type must be :SAR, :SMA, or :SARMA")
end

# Total number of params
nLags = pFit + (INTERCEPT ? (intercept_dynamics == :ll ? 2 : 1) : 0)

# Total number of lags in all AR and MA polynomials
p_max = [sum(p1 .* s1), sum(p2 .* s2)]

############################################################
# Prior Parameters
############################################################

if model_type in (:SARMA, :SMA)
    fitted_model = Arima(x,order    = [5, 2, 5],seasonal = [5, 1, 5])
    residuals      = fitted_model[:residuals]
    resid_variance = fitted_model[:sigma2]
    fitted_model = Arima(x[1:100],order = [2, 2, 5],seasonal = [5, 1, 5],include_mean = false,include_drift = true,include_constant = false)
    resid_variance = fitted_model[:sigma2]
    σ0 = sqrt(resid_variance)

elseif model_type == :SAR
    
    @time fitted_model = Arima(
        x[1:200],
        order = [2, 2, 5],
        seasonal = [5, 2, 5],
        include_mean = false,
        include_drift = false,
        include_constant = true
    )

    resid_variance = fitted_model[:sigma2]
    σ0 = sqrt(resid_variance)
else
    error("model_type must be :SAR, :SMA, or :SARMA")
end


# ============================================================
# Construct regressors by model type
# ============================================================

if model_type == :SARMA
    # MA regressors
    init_errors = vcat(fill(0.0, p_max[2]),residuals)

    _, Z_ma, T = SetupARReg(init_errors[:, 1],p_max[2])

    # AR regressors
    init_y = fill(mean(x[1:50]), p_max[1])
    obs    = vcat(init_y, x)

    Y, Z_ar, T = SetupARReg(obs,p_max[1])

    # Active lags
    activeLags_ar = FindActiveLagsMultiSAR(p1, s1)
    activeLags_ma = FindActiveLagsMultiSAR(p2, s2)

    Z_ar = Z_ar[:, activeLags_ar]
    Z_ma = Z_ma[:, activeLags_ma]

    # Combined design
    Z = hcat(Z_ar, Z_ma)


elseif model_type == :SMA

    Y = x

    # Initialize MA errors
    init_errors = vcat(fill(median(Y), p_max[2]),residuals)

    # Active MA lags and regressors
    activeLags_ma = FindActiveLagsMultiSAR(p2, s2)

    _, Z, T = SetupARReg_active(init_errors[:, 1],activeLags_ma)

    activeLags_ar = activeLags_ma
    errors_reg    = init_errors


    elseif model_type == :SAR

        # Active AR lags
        activeLags_ar = FindActiveLagsMultiSAR(p1, s1)
        activeLags_ma = activeLags_ar

        maxlag = maximum(activeLags_ar)

        @assert maxlag == p_max[1]

        # --------------------------------------------------------
        # Initialize observations / presample values
        # --------------------------------------------------------

        if SAR_conditional

            # Condition on the first maxlag actual observations
            obs = copy(x)

        else

            # Artificial presample observations
            init_y = fill(mean(x[1:50]), maxlag)

            obs = vcat(init_y, x)

        end

        # --------------------------------------------------------
        # Construct regressors
        # --------------------------------------------------------

        Y, Z, T = SetupARReg_active(obs, activeLags_ar)

        # --------------------------------------------------------
        # Validate dimensions and alignment
        # --------------------------------------------------------

        Y_expected = SAR_conditional ? x[maxlag+1:end] : x

        @assert length(Y) == length(Y_expected)
        @assert Y ≈ Y_expected
        @assert size(Z, 1) == length(Y)
        @assert size(Z, 2) == length(activeLags_ar)
        @assert T == length(Y)

        @show activeLags_ar
        @show maxlag
        @show size(Y)
        @show size(Z)
        @show T
else
    error("model_type must be :SAR, :SMA, or :SARMA")
end


# ============================================================
# Posterior shape parameters
# ============================================================

alpha_sigma = 0.001
beta_sigma  = 0.001

if model_type == :SAR
    alpha_sigma_hat = alpha_sigma + T / 2
    alpha_sigma_hat_state = alpha_sigma + (T / nPerGroup - 1) / 2
else
    alpha_sigma_hat = alpha_sigma + T / 2
end


############################################################
# Grouping
############################################################
# Number of observations per group

# Needed for inference of the initial presample y-values
#group_map = build_group_map(p_max[1],nPerGroup)

# Grouped Observations and Regressors
y_g = group_vector(Y,nPerGroup)

Cargs   = [Z[t,:] for t in 1:T]
Cargs_g =  group_vector_view(Cargs, nPerGroup)

cache_ar = build_sarma_cache(p1, s1, activeLags_ar)   # single cache
cache_ma = build_sarma_cache(p2, s2, activeLags_ma)   # single cache (if needed)
      
relu = true
    if relu == true
    ztrans = "partials"
    clipped_partials = true
    p_threshold      = 0.99 #OBS! 0.99 seems better than 0.9999
else
    ztrans = "monahan" 
    clipped_partials = false
    p_threshold      = 1000.0
    #ztrans = "linear" 
    #ztrans  = "sigmoid" 
end

### Settings
nIter = 1000
nBurn = 1000

###############
# FILTER TYPE
###############
iterated  = false
if iterated 
    num_iters = 5
else
    num_iters = 1
end

filtering_methods = ("iekf", "iekfl", "iukf", "iukfl", "iplf", "diplf")
kf_method         = filtering_methods[1]

# Variance components
var_mat = fill(0.25^2, nLags)   # MA coeffs unchanged

if INTERCEPT
    var_mat[1] = 1.0^2     # level c₀ (weak prior)
    #var_mat[1] = 5^2 
    if intercept_dynamics ==:ll
        var_mat[2] = 0.005^2       # slope d₀ (STRONG shrinkage)
    end
end

Σ₀ = PDMat(Diagonal(var_mat))
μ₀ = zeros(nLags)

if INTERCEPT && model_type == :SMA
    μ₀[1] = mean(Y[1:100])
end

# ============================================================
# Fisher-based prior at t = 0
# ============================================================

if fisher_informed_prior_to
    n_init = T
    priorparam_μ = mean(Y[1:n_init])
    n₀ = nPerGroup
    Z_init = @view Z[1:n_init, :]
    μ₀, Σ₀ = prior_t0_gaussian(priorparam_μ,n₀,nLags,Z_init,σ0^2,cache_ar;INTERCEPT = INTERCEPT,startcol = startcol,ztrans = ztrans,negative_signs = true,FisherInfo_initial = FisherInfo_full_initial_gaussian)
    max_sd = 0.3
    sd₀ = sqrt.(diag(Σ₀))
    scaling = min.(1.0, max_sd ./ sd₀)
    D = Diagonal(scaling)
    Σ₀ = Hermitian(D * Matrix(Σ₀) * D)

    @show diag(Σ₀)
    @show sqrt.(diag(Σ₀))
    @show eigvals(Σ₀)
    @show cond(Matrix(Σ₀))
    @assert isposdef(Σ₀)
    @assert maximum(diag(Σ₀)) <= max_sd^2 + 1e-12
end

priorSettings = (
    # DSP priors
    ϕ₀ = 0.5, κ₀ = 0.3,
    m₀ = -15.0 + log(nPerGroup), σ₀ = 3.0,
    ν₀ = 3.0, ψ₀ = 1.0,

    # Initial state
    μ₀ = μ₀, Σ₀ = Σ₀,

    # Observation noise
    σₑ = fill(σ0, T),
    alpha_sigma = alpha_sigma, beta_sigma = beta_sigma,
    alpha_sigma_hat = alpha_sigma_hat,

    # UKF / IEKF and data transformation
    α_ukf = 1e-3, β_ukf = 2.0, κ_ukf = 0,
    x_mean = train_mean, sd = 1
)

modelSettings = (
    # Model structure
    nPerGroup = nPerGroup,
    s1 = s1, p1 = p1, s2 = s2, p2 = p2,
    p_max = p_max, nLags = nLags,
    iterations = num_iters,

    # Measurement equation
    Cargs = Cargs_g, Z = Z,
    activeLags_ma = activeLags_ma, activeLags_ar = activeLags_ar,
    cache_ma = cache_ma, cache_ar = cache_ar,
    ztrans = ztrans,

    # DSP / mixture settings
    updateσₙ = false, nMixComp = 10,
    α = 0.5, β = 0.5,

    # SV / SVDSP priors
    ϕ̄₀ = 0.5, κ̄₀ = 0.3,
    m̄₀ = obs_var_type == :SV ? -15.0 : -15.0 + log(nPerGroup),
    σ̄₀ = 3.0,
    ν̄₀ = 3.0,
    ψ̄₀ = obs_var_type == :SV ? 0.5 : 1.0,

    # SV / SVDSP initialization
    ϕ̄ = 0.5,
    μ̄ = obs_var_type == :SV ? -15.0 : -15.0 + log(nPerGroup),
    σ̄²ₙ = obs_var_type == :SV ? 0.25 : 1.0,

    # Intercept and MA presample
    intercept_dynamics = intercept_dynamics,
    T_use = 2*p_max[2],

    # Seasonal measurement volatility
    seasonal_SV = seasonal_SV,
    period_SV = period_SV,
    K_SV = K_SV,
    σ₀_SV_fourier = σ₀_SV_fourier
)

algoSettings = (
    # MCMC control
    nBurn = nBurn, nIter = nIter + nBurn,

    # Model specification
    INTERCEPT = INTERCEPT,
    resid_label = iterated, method_label = Symbol(kf_method),
    model_type = model_type, SAR_conditional = SAR_conditional,
    obs_var_type = obs_var_type,       # :SV, :SVDSP, :StudentT, :static
    state_var_type = state_var_type,   # :DSP, :static

    # Regressors and stationarity
    ma_regressor_type = :median_freeze,
    clipped_partials = clipped_partials, p_threshold = p_threshold,
    presample_AR = :posterior, presample_MA = :posterior,

    # State innovation scaling
    scaling = :none,                  # :full, :diagonal, :none
    FisherInfo = nothing, normalization = false,
    fixed_scaling = true, nCalibScale = nothing,

    # Adaptation and thinning
    freeze_iter = 1000, thin_factor = 10
)
        
nCalibScale = 1000
#scaling      = :none

#scaling   = :none
scaling   = :none
#scaling    = :diag
#scaling   = :fulllocal
#scaling   = :diaglocal

FisherInfo = get(
    Dict(
        :none        => nothing,
        :full        => FisherInfo_full_global_gaussian,
        :fulllocal   => FisherInfo_full_local_gaussian,
        :diag        => FisherInfo_full_global_gaussian,
        :diaglocal   => FisherInfo_full_local_gaussian,
    ),
    scaling,
) do
    error("Unknown scaling method: $scaling")
end

#scatter(sun, y)
algoSettings = (;algoSettings...,scaling = scaling,FisherInfo = FisherInfo,nCalibScale=nCalibScale);
#dataSettings = (y=y, X=X, covSel=covSel, nPerGroup=nPerGroup, p_threshold=p_threshold, nreg=nreg);

modelSettings = merge(
    modelSettings,
    (
        seasonal_mean   = seasonal_mean,
        period_mean     = period_mean,
        K_mean          = K_mean,
        σ₀_mean_fourier = σ₀_mean_fourier,

        seasonal_SV     = seasonal_SV,
        period_SV       = period_SV,
        K_SV            = K_SV,
        σ₀_SV_fourier   = σ₀_SV_fourier
    )
)


t_st = time()
Random.seed!(1)
elapsed = @elapsed begin
SAR_res = GibbsSamplerTVSARMA_full(y_g, Y, priorSettings, modelSettings, algoSettings; 
                                  save_filtering = false, ν_student = df_student)
end
println("Elapsed: ", elapsed / 60, " mins")



γ_sv_post = SAR_res[end].γ_post

# Seasonal amplitude for each posterior draw
amplitude_post = sqrt.(vec(sum(abs2, γ_sv_post; dims=1)))

probs = [0.025, 0.5, 0.975]

@show quantile(amplitude_post, probs)

# Seasonal minimum SD multiplier
@show quantile(exp.(-amplitude_post ./ 2), probs)

# Seasonal maximum SD multiplier
@show quantile(exp.(amplitude_post ./ 2), probs)

# Peak-to-trough SD ratio
@show quantile(exp.(amplitude_post), probs)


#SAR_res_seasonal_original = deepcopy(SAR_res)

#SAR_res = deepcopy(SAR_res_seasonal_original)
#SAR_res_SV_original = deepcopy(SAR_res)

#1.77



seasonal_mean = get(modelSettings, :seasonal_mean, false)
seasonal_SV   = get(modelSettings, :seasonal_SV, false)

@assert seasonal_mean

seasonal_mean_post = seasonal_SV ?
    SAR_res[end-1] : SAR_res[end]

α_mean_post = seasonal_mean_post.α_post

@show size(α_mean_post)
@show extrema(α_mean_post)
@show α_mean_post[:, 1:5]

@assert all(isfinite, α_mean_post)
@assert any(x -> !iszero(x), α_mean_post)


amplitude1 = sqrt.(
    α_mean_post[1, :].^2 .+
    α_mean_post[2, :].^2
)

amplitude2 = sqrt.(
    α_mean_post[3, :].^2 .+
    α_mean_post[4, :].^2
)

@show quantile(amplitude1, [0.025, 0.5, 0.975])
@show quantile(amplitude2, [0.025, 0.5, 0.975])

@show mean(amplitude2 .> amplitude1)