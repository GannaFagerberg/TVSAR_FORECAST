# Reusable estimation script. Run after a dataset-specific initialization script.
# Required inputs: x_train (transformed training vector), train_mean, sd.
# Optional: use a different sampler explicitly for :SMA or :SARMA.
using TVSAR_FORECAST, PDMats, LinearAlgebra, Random, Statistics

# ========================== EDIT SETTINGS HERE ==========================
cfg = (
    model_type = :SAR, SAR_conditional = false,
    s1 = [1, 24, 168], p1 = [2, 3, 3],  # AR seasons and orders
    s2 = [1, 24, 168], p2 = [1, 1, 1],  # MA seasons and orders (SAR ignores)
    nPerGroup = 720,

    INTERCEPT = true, intercept_dynamics = :rw,  # :rw, :ll, :static
    obs_var_type = :SVDSP, state_var_type = :DSP,  # :SV, :SVDSP, :static, :StudentT; :DSP, :static
    df_student = 3.0,

    seasonal_mean = false, period_mean = 24*365, K_mean = 2, σ₀_mean_fourier = 0.1,
    seasonal_SV = false, period_SV = 24*365, K_SV = 2, σ₀_SV_fourier = 1.0/sqrt(2),
    
    nIter = 1000, nBurn = 1000, thin_factor = 10, seed = 1,  # nIter excludes burn-in
    
    kf_method = :iekf, iterated = false, num_iters_iterated = 5,
    ztrans = "partials", clipped_partials = true, 
    p_threshold = 0.99,
    presample_AR = :posterior, presample_MA = :posterior, ma_regressor_type = :median_freeze,
    scaling = :none, normalization = false, fixed_scaling = true, nCalibScale = 1000,
    fisher_informed_prior_to = false, fisher_max_sd = 0.3, freeze_iter = 1000,
    save_filtering = false,
    # Initialization of measurement SD (nothing = use ARIMA on training data)
    sigma_init = nothing, arima_n_sar = 200, arima_n_ma = 100,
    arima_sar = (order=[2,2,5], seasonal=[5,2,5], include_mean=false, include_drift=false, include_constant=true),
    arima_ma_resid = (order=[5,2,5], seasonal=[5,1,5]),
    arima_ma_sd = (order=[2,2,5], seasonal=[5,1,5], include_mean=false, include_drift=true, include_constant=false),
    # State and measurement priors (same defaults as original script)
    ϕ₀ = 0.5, κ₀ = 0.3, m₀_base = -15.0, σ₀ = 3.0, ν₀ = 3.0, ψ₀ = 1.0,
    alpha_sigma = 0.001, beta_sigma = 0.001,
    coeff_sd = 0.25, intercept_sd = 1.0, slope_sd = 0.005,
    updateσₙ = false, nMixComp = 10, α = 0.5, β = 0.5,
    ϕ̄₀ = 0.5, κ̄₀ = 0.3, m̄₀_base = -15.0, σ̄₀ = 3.0, ν̄₀ = 3.0,
    ψ̄₀_sv = 0.5, ψ̄₀_svdsp = 1.0, ϕ̄_init = 0.5,
    σ̄²ₙ_sv = 0.25, σ̄²ₙ_svdsp = 1.0,
    α_ukf = 1e-3, β_ukf = 2.0, κ_ukf = 0
)

# ========================== GENERAL ESTIMATION ==========================
function fit_tvsar(x_train, train_mean, sd, cfg; sampler=GibbsSamplerTVSARMA_full, allow_general_sampler=false)
    (; model_type, SAR_conditional, nPerGroup, INTERCEPT, intercept_dynamics, obs_var_type, state_var_type, nIter, nBurn, thin_factor, seasonal_mean, seasonal_SV, scaling, ztrans, clipped_partials, p_threshold) = cfg
    @assert model_type in (:SAR, :SMA, :SARMA)
    @assert model_type == :SAR || allow_general_sampler "The current package sampler is SAR-only. Supply the original general sampler and set allow_general_sampler=true for SMA/SARMA."
    @assert !SAR_conditional || model_type == :SAR
    @assert obs_var_type in (:SV, :SVDSP, :static, :StudentT)
    @assert state_var_type in (:DSP, :static)
    @assert intercept_dynamics in (:rw, :ll, :static)
    @assert !(INTERCEPT && intercept_dynamics == :static) || scaling == :none
    @assert !seasonal_SV || obs_var_type in (:SV, :SVDSP)
    @assert nPerGroup > 0 && thin_factor > 0 && nBurn >= 0 && nIter >= thin_factor
    @assert isfinite(sd) && sd > 0 && isfinite(train_mean)
    x = Float64.(vec(x_train))
    @assert !isempty(x) && all(isfinite, x)

    # Model dimensions: mirror inactive polynomial settings as in original code.
    s1, p1, s2, p2 = copy(cfg.s1), copy(cfg.p1), copy(cfg.s2), copy(cfg.p2)
    if model_type == :SAR
        s2, p2 = copy(s1), copy(p1)
    elseif model_type == :SMA
        s1, p1 = copy(s2), copy(p2)
    end
    for (s, p) in ((s1,p1), (s2,p2))
        @assert length(s) == length(p) && !isempty(s) && all(s .> 0) && all(p .>= 0) && sum(p) > 0
    end
    season = s1
    p = p1
    pFit = model_type == :SARMA ? sum(p1) + sum(p2) : model_type == :SMA ? sum(p2) : sum(p1)
    nLags = pFit + (INTERCEPT ? (intercept_dynamics == :ll ? 2 : 1) : 0)
    startcol = INTERCEPT ? (intercept_dynamics == :ll ? 3 : 2) : 1
    p_max = [sum(p1 .* s1), sum(p2 .* s2)]

    # Measurement SD and MA residual initialization (training data only).
    residuals = nothing
    if model_type in (:SARMA, :SMA)
        fitted_model = Arima(x; cfg.arima_ma_resid...)
        residuals = vec(fitted_model[:residuals])
        @assert length(residuals) == length(x) && all(isfinite, residuals)
    end
    if isnothing(cfg.sigma_init)
        if model_type == :SAR
            @assert length(x) >= cfg.arima_n_sar "Reduce arima_n_sar or supply sigma_init."
            fitted_model = Arima(x[1:cfg.arima_n_sar]; cfg.arima_sar...)
        else
            @assert length(x) >= cfg.arima_n_ma "Reduce arima_n_ma or supply sigma_init."
            fitted_model = Arima(x[1:cfg.arima_n_ma]; cfg.arima_ma_sd...)
        end
        σ0 = sqrt(fitted_model[:sigma2])
    else
        σ0 = Float64(cfg.sigma_init)
    end
    @assert isfinite(σ0) && σ0 > 0

    # AR/MA regressors (same presample conventions as original script).
    activeLags_ar = FindActiveLagsMultiSAR(p1, s1)
    activeLags_ma = FindActiveLagsMultiSAR(p2, s2)
    if model_type == :SARMA
        init_errors = vcat(fill(0.0, p_max[2]), residuals)
        _, Z_ma, T = SetupARReg(init_errors[:, 1], p_max[2])
        init_y = fill(mean(x[1:min(50,end)]), p_max[1])
        Y, Z_ar, T = SetupARReg(vcat(init_y, x), p_max[1])
        Z = hcat(Z_ar[:,activeLags_ar], Z_ma[:,activeLags_ma])
    elseif model_type == :SMA
        Y = x
        init_errors = vcat(fill(median(Y), p_max[2]), residuals)
        _, Z, T = SetupARReg_active(init_errors[:,1], activeLags_ma)
    else
        maxlag = maximum(activeLags_ar)
        @assert maxlag == p_max[1]
        @assert !SAR_conditional || length(x) > maxlag
        obs = SAR_conditional ? copy(x) : vcat(fill(mean(x[1:min(50,end)]), maxlag), x)
        Y, Z, T = SetupARReg_active(obs, activeLags_ar)
        Y_expected = SAR_conditional ? x[maxlag+1:end] : x
        @assert length(Y) == length(Y_expected) && Y ≈ Y_expected
        @assert size(Z,2) == length(activeLags_ar)
    end
    @assert T == length(Y) == size(Z,1)
    @assert T % nPerGroup == 0 "The effective training length T=$T must be divisible by nPerGroup=$nPerGroup (after conditional presample removal)."

    # Grouping and caches
    y_g = group_vector(Y, nPerGroup)
    Cargs = [Z[t,:] for t in 1:T]
    Cargs_g = group_vector_view(Cargs, nPerGroup)
    cache_ar = build_sarma_cache(p1, s1, activeLags_ar)
    cache_ma = build_sarma_cache(p2, s2, activeLags_ma)
    @assert length(y_g) == T ÷ nPerGroup && all(length(y) == nPerGroup for y in y_g)

    # Initial state prior
    var_mat = fill(cfg.coeff_sd^2, nLags)
    if INTERCEPT
        var_mat[1] = cfg.intercept_sd^2
        if intercept_dynamics == :ll
            var_mat[2] = cfg.slope_sd^2
        end
    end
    μ₀, Σ₀ = zeros(nLags), PDMat(Diagonal(var_mat))
    if INTERCEPT && model_type == :SMA
        μ₀[1] = mean(Y[1:min(100,end)])
    end
    if cfg.fisher_informed_prior_to
        @assert model_type == :SAR "The supplied Fisher prior initialization was written for SAR."
        μ₀, Σ₀ = prior_t0_gaussian(mean(Y), nPerGroup, nLags, view(Z,1:T,:), σ0^2, cache_ar; INTERCEPT=INTERCEPT, startcol=startcol, ztrans=ztrans, negative_signs=true, FisherInfo_initial=FisherInfo_full_initial_gaussian)
        D = Diagonal(min.(1.0, cfg.fisher_max_sd ./ sqrt.(diag(Σ₀))))
        Σ₀ = Hermitian(D * Matrix(Σ₀) * D)
        @assert isposdef(Σ₀) && maximum(diag(Σ₀)) <= cfg.fisher_max_sd^2 + 1e-12
    end

    # Keep NamedTuple field order: the sampler unpacks positionally.
    alpha_sigma_hat = cfg.alpha_sigma + T/2
    priorSettings = (
        ϕ₀=cfg.ϕ₀, κ₀=cfg.κ₀, m₀=cfg.m₀_base+log(nPerGroup), σ₀=cfg.σ₀, ν₀=cfg.ν₀, ψ₀=cfg.ψ₀,
        μ₀=μ₀, Σ₀=Σ₀, σₑ=fill(σ0,T), alpha_sigma=cfg.alpha_sigma, beta_sigma=cfg.beta_sigma, alpha_sigma_hat=alpha_sigma_hat,
        α_ukf=cfg.α_ukf, β_ukf=cfg.β_ukf, κ_ukf=cfg.κ_ukf, x_mean=train_mean, sd=sd
    )
    m̄_init = obs_var_type == :SV ? cfg.m̄₀_base : cfg.m̄₀_base + log(nPerGroup)
    modelSettings = (
        nPerGroup=nPerGroup, s1=s1, p1=p1, s2=s2, p2=p2, p_max=p_max, nLags=nLags, iterations=cfg.iterated ? cfg.num_iters_iterated : 1,
        Cargs=Cargs_g, Z=Z, activeLags_ma=activeLags_ma, activeLags_ar=activeLags_ar, cache_ma=cache_ma, cache_ar=cache_ar, ztrans=ztrans,
        updateσₙ=cfg.updateσₙ, nMixComp=cfg.nMixComp, α=cfg.α, β=cfg.β,
        ϕ̄₀=cfg.ϕ̄₀, κ̄₀=cfg.κ̄₀, m̄₀=m̄_init, σ̄₀=cfg.σ̄₀, ν̄₀=cfg.ν̄₀, ψ̄₀=obs_var_type == :SV ? cfg.ψ̄₀_sv : cfg.ψ̄₀_svdsp,
        ϕ̄=cfg.ϕ̄_init, μ̄=m̄_init, σ̄²ₙ=obs_var_type == :SV ? cfg.σ̄²ₙ_sv : cfg.σ̄²ₙ_svdsp, intercept_dynamics=intercept_dynamics, T_use=2*p_max[2],
        seasonal_SV=seasonal_SV, period_SV=cfg.period_SV, K_SV=cfg.K_SV, σ₀_SV_fourier=cfg.σ₀_SV_fourier,
        seasonal_mean=seasonal_mean, period_mean=cfg.period_mean, K_mean=cfg.K_mean, σ₀_mean_fourier=cfg.σ₀_mean_fourier
    )
    FisherInfo = get(Dict(:none=>nothing, :full=>FisherInfo_full_global_gaussian, :fulllocal=>FisherInfo_full_local_gaussian, :diag=>FisherInfo_full_global_gaussian, :diaglocal=>FisherInfo_full_local_gaussian), scaling) do
        error("Unknown scaling method: $scaling")
    end
    algoSettings = (
        nBurn=nBurn, nIter=nIter+nBurn, INTERCEPT=INTERCEPT, resid_label=cfg.iterated, method_label=Symbol(cfg.kf_method), model_type=model_type,
        SAR_conditional=SAR_conditional, obs_var_type=obs_var_type, state_var_type=state_var_type, ma_regressor_type=cfg.ma_regressor_type,
        clipped_partials=clipped_partials, p_threshold=p_threshold, presample_AR=cfg.presample_AR, presample_MA=cfg.presample_MA,
        scaling=scaling, FisherInfo=FisherInfo, normalization=cfg.normalization, fixed_scaling=cfg.fixed_scaling, nCalibScale=cfg.nCalibScale,
        freeze_iter=cfg.freeze_iter, thin_factor=thin_factor
    )

    # Estimation: preserve original seed placement immediately before Gibbs.
    @show model_type obs_var_type state_var_type T nPerGroup length(y_g) nLags σ0 nIter nBurn thin_factor
    Random.seed!(cfg.seed)
    elapsed = @elapsed SAR_res = sampler(y_g, Y, priorSettings, modelSettings, algoSettings; save_filtering=cfg.save_filtering, ν_student=cfg.df_student)
    println("Elapsed: ", elapsed/60, " mins")
    @show size(SAR_res[1])
    return (; SAR_res, priorSettings, modelSettings, algoSettings, x, Y, Z, T, y_g, Cargs, Cargs_g, s1, p1, s2, p2, season, p, pFit, p_max, nLags, startcol, activeLags_ar, activeLags_ma, cache_ar, cache_ma, σ0, μ₀, Σ₀, elapsed)
end

# ========================== RUN ==========================
fit = fit_tvsar(x_train, train_mean, sd, cfg)
# Existing forecasting scripts can continue using familiar variable names.
(; SAR_res, priorSettings, modelSettings, algoSettings, x, Y, Z, T, y_g, Cargs, Cargs_g, s1, p1, s2, p2, season, p, pFit, p_max, nLags, startcol, activeLags_ar, activeLags_ma, cache_ar, cache_ma, σ0, μ₀, Σ₀, elapsed) = fit
(; model_type, SAR_conditional, nPerGroup, INTERCEPT, intercept_dynamics, obs_var_type, state_var_type, nIter, nBurn, thin_factor, df_student, seasonal_mean, period_mean, K_mean, σ₀_mean_fourier, seasonal_SV, period_SV, K_SV, σ₀_SV_fourier, scaling, normalization, ztrans, clipped_partials, p_threshold) = cfg
scaled = scaling != :none

# Optional Fourier diagnostics (per-harmonic amplitudes, not combined extrema).
probs = [0.025, 0.5, 0.975]
if seasonal_mean
    seasonal_mean_post = seasonal_SV ? SAR_res[end-1] : SAR_res[end]
    α_mean_post = seasonal_mean_post.α_post
    @show size(α_mean_post) extrema(α_mean_post)
    for k in 1:K_mean
        amplitude = sqrt.(α_mean_post[2*k-1,:].^2 .+ α_mean_post[2*k,:].^2)
        println("Mean harmonic $k amplitude quantiles: ", quantile(amplitude, probs))
    end
end
if seasonal_SV
    γ_sv_post = SAR_res[end].γ_post
    @show size(γ_sv_post) extrema(γ_sv_post)
    for k in 1:K_SV
        amplitude = sqrt.(γ_sv_post[2*k-1,:].^2 .+ γ_sv_post[2*k,:].^2)
        println("Log-variance harmonic $k amplitude quantiles: ", quantile(amplitude, probs))
    end
end
