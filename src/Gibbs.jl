function GibbsSamplerTVSARMA_full(y_g, Y, priorSettings, modelSettings, algoSettings; save_filtering::Bool = false,ν_student::Float64 = 5.0)

    # Dimensions
    T = length(y_g)

    # Prior settings
    ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀, μ₀, Σ₀,
    σₑ, alpha_sigma, beta_sigma, alpha_sigma_hat,
    α_ukf, β_ukf, κ_ukf, x_mean, sd = priorSettings

    # Algorithm settings
    nBurn, nIter, INTERCEPT, resid_label,method_label, model_type,
    SAR_conditional, obs_var_type , state_var_type, ma_regressor_type,
    clipped_partials,p_threshold, presample_AR,presample_MA,scaling,
    FisherInfo,normalization,fixed_scaling,nCalibScale,freeze_iter,thin_factor  = algoSettings
    model_type == :SAR || error("This sampler supports only :SAR.")

    # Model settings
    nPerGroup, s1, p1, s2, p2, p_max, nLags, iterations,
    Cargs, Z, activeLags_ma, activeLags_ar,
    cache_ma, cache_ar, ztrans,updateσₙ, nMixComp, α, β, ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
    ϕ̄v, μ̄v, σ̄²ₙ,intercept_dynamics, T_use = modelSettings

    # Optional seasonal measurement volatility
    seasonal_SV = get(modelSettings, :seasonal_SV, false)
    period_SV   = get(modelSettings, :period_SV, 364)
    K_SV        = seasonal_SV ? get(modelSettings, :K_SV, 1) : 0
    σ₀_SV_fourier = get(modelSettings, :σ₀_SV_fourier, 1.0)
    @assert !seasonal_SV || obs_var_type in (:SV, :SVDSP)
    @assert K_SV >= 0

    # NEW: Optional deterministic mean seasonality
    seasonal_mean = get(modelSettings, :seasonal_mean, false)
    period_mean   = get(modelSettings, :period_mean, 364)
    K_mean        = seasonal_mean ? get(modelSettings, :K_mean, 2) : 0
    σ₀_mean_fourier = get(modelSettings, :σ₀_mean_fourier, 0.1)
    @assert K_mean >= 0
    @assert period_mean > 0
    @assert σ₀_mean_fourier > 0

    # END NEW
    STATIC_INTERCEPT = INTERCEPT && intercept_dynamics === :static
    NO_LEVEL_INNOV = INTERCEPT && intercept_dynamics in (:ll, :static)
    nInnov = nLags - Int(NO_LEVEL_INNOV)
    if STATIC_INTERCEPT
        @assert scaling == :none "Static intercept with Fisher scaling not yet implemented."
    end

    # Thinning
    nPost = nIter - nBurn  # 13000 - 3000 = 10000
    nThin = div(nPost, thin_factor)  # 10000 / 10 = 700
    thin_idx = 0

    # :rw -> old random-walk intercept
    # Number of state components used by intercept
    nInterceptStates = INTERCEPT ? (intercept_dynamics === :ll ? 2 : 1) : 0

    # Derived dimensions
    T_all = T * nPerGroup

    # Seasonal measurement volatility
    F_sv = build_sv_fourier(T_all, period_SV, K_SV)
    γ_sv = zeros(Float64, 2*K_SV)
    f_sv = zeros(Float64, T_all)
    residuals_sv = zeros(Float64, T_all)
    h_sv_expanded = zeros(Float64, T_all)
    @show seasonal_SV
    @show period_SV
    @show K_SV
    @show size(F_sv)
    @show length(γ_sv)
    @show length(f_sv)

    # startcol is now automatic and consistent everywhere
    startcol = 1 + nInterceptStates
    stopcol  = nLags

    # Deterministic mean seasonality
    F_mean = build_sv_fourier(T_all, period_mean, K_mean)
    α_mean = zeros(Float64, 2*K_mean)
    f_mean = zeros(Float64, T_all)

    # Preallocated buffer for seasonally adjusted observations
    Y_mean_adjusted = copy(Y)
    y_g_mean_adjusted = deepcopy(y_g)
    @show seasonal_mean
    @show period_mean
    @show K_mean
    @show size(F_mean)
    @show length(α_mean)

    # Initialize latent processes
    # Log-χ² mixture approximation
    ω, m, v   = SetUpLogChi2Mixture(nMixComp, 1)
    mixLogχ²₁ = prepare_logchi2_mix10(ω, m, v)
    postDist  = zeros(T, nMixComp)

    # Initial latent state values
    σₑ = reshape(σₑ, :, 1)

    # Student-t measurement noise initialisation
    if obs_var_type == :StudentT
        σ²_student, λ_student, σₑ =
            init_student_t_noise(σₑ, T_all)

        # Neutral initial local precisions
        λ_student .= 1.0

        # Conditional measurement standard deviations
        σₑ .= reshape(sqrt.(σ²_student ./ λ_student), :, 1)
    end
    μ  = fill(m₀, nLags)
    H = fill(m₀, T, nLags)
    H_prev = fill(m₀, T, nLags)
    Hpost  = zeros(T, nLags,  nThin)
    ξ      = ones(T, nLags)
    ϕpost  = zeros(nLags,  nThin)
    μpost  = zeros(nLags,  nThin)
    ϕ = fill(ϕ₀, nLags)
    S  = zeros(Int, T, nLags)
    σ²ₙ = fill(updateσₙ ? 1.0 : 1.0, nLags) ## Measurement noise scaling
    if INTERCEPT && intercept_dynamics in (:ll, :static)

        # State ordering: [c_t, d_t, coefficients...]
        # No stochastic volatility on level c_t
        Hpost  = zeros(T, nLags-1,  nThin)
        ϕpost  = zeros(nLags-1,  nThin)
        μpost  = zeros(nLags-1,  nThin)
        μ  = fill(m₀, nLags-1)
        ϕ = fill(ϕ₀, nLags-1)
        H = fill(m₀, T, nLags-1)
        ξ  = ones(T, nLags-1)
        S  = zeros(Int, T, nLags-1)
        σ²ₙ = fill(updateσₙ ? 1.0 : 1.0, nLags-1)
    end
    H̃     = H .- m₀
    state = zeros(T + 1, nLags)
    A = Matrix{Float64}(LinearAlgebra.I, nLags, nLags)
    if INTERCEPT
        if intercept_dynamics === :ll

            # local linear trend:
            A[1, 2] = 1.0
        end
    end
    B = zeros(nLags)
    U = zeros(T, 1)

    # Storage for MCMC draws
    θpost = zeros(T, nLags, nThin)
    μ_T_post = save_filtering ? zeros(nLags, nThin) : nothing
    Σ_T_post = save_filtering ? zeros(nLags, nLags, nThin) : nothing

    # Deterministic mean seasonality posterior
    α_mean_post = zeros(Float64, 2*K_mean, nThin)
    if obs_var_type in (:SV, :SVDSP)
        if nPerGroup>1
            σₑpost = zeros(T, nThin)
        else
            σₑpost = zeros(T_all, nThin)
        end
    else
        σₑpost = zeros(nThin)
    end
    λ_student_post = obs_var_type == :StudentT ?
    zeros(T_all, nThin) : nothing
    Σ_filt = zeros(T, nLags,  nThin)
    Σ_pred = zeros(T, nLags,  nThin)
    μ_filt = zeros(T, nLags,  nThin)
    μ_pred = zeros(T, nLags,  nThin)
    static_state_var = zeros(nInnov, nThin)

    # Remaining code
    total_params = size(Z, 2)
    σₑ² = similar(σₑ)
    Dᵩ = BandedMatrix(-1 => repeat([-ϕ[1]], T-1),0 => Ones(T))

    # Observation equation setup
    σ0 = σₑ[1]
    σy = Statistics.var(@view Y[1:min(end, 30)])
    y_mx      = zeros(p_max[1], 1, nThin)
    residuals = fill(0.0, T_all)
    ϕ_mat      = Matrix{Float64}(undef, total_params, T)
    ϕ_expanded = Matrix{Float64}(undef, total_params, T_all)

    # Stochastic volatility buffers
    if obs_var_type in (:SV, :SVDSP)
        pre_length = 0

        # Latent volatility dimension
        T_sv = nPerGroup > 1 ? T : T_all
        h̄ = fill(Float64(m̄₀), T_sv)
        h̃ = h̄ .- m̄₀
        hstar = fill(Float64(m̄₀), T_sv + 1)
        ξ̄ = ones(T_sv)
        postDistsv = zeros(T_sv, nMixComp)
        Ssv        = zeros(Int, T_sv)

        # Posterior storage
        μ̃post   = zeros(T_sv, nThin)
        ϕ̃post   = zeros(T_sv, nThin)
        σ̄²ₙpost = zeros(T_sv, nThin)
        h̃post = zeros(T_sv, nThin)

        # Seasonal measurement volatility posterior
        γ_sv_post = zeros(Float64, 2*K_SV, nThin)
        h_sv_terminal_post = zeros(Float64, nThin)

        # Original-scale and grouped standard deviations
        σₑ_full = Vector{Float64}(undef, T_all)
        σₑ_g    = Vector{Float64}(undef, T_sv)

        # Grouped SVDSP workspace
        ws_svdsp = if obs_var_type == :SVDSP && nPerGroup > 1
            GroupedSVDSPWorkspace(T_all, T)
        else
            nothing
        end
    end

    # Static state variance
    static_var = zeros(nInnov)
    if state_var_type == :static
        static_var .= exp.(H[1, :])
    end

    # DSP buffers
    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)
    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)
    @show T
    @show length(zprev_buf)
    @show length(zcurr_buf)
    prop_sd_phi = fill(0.05, nInnov)
    acc_phi     = zeros(Int, nInnov)

    # SAR buffers
    intercept_true = zeros(nThin, T)
    pFit = sum(p1)
    p = p_max[1]
    maxlag = p
    kl     = length(activeLags_ar)
    ws_presample = build_presample_workspace(maxlag, activeLags_ar)
    group_map = build_group_map(p,nPerGroup)
    int_exp = zeros(Float64, p)
    x0_buf  = zeros(Float64, p)
    m0_buf  = zeros(Float64, p)
    ws = IEKFWorkspace(nLags, nPerGroup, kl, pFit; T = Float64)

    # Common buffers
    cond_mean_post = zeros(Float64, T_all)
    cond_mean      = zeros(Float64, T_all)
    residuals      = zeros(Float64, T_all)
    group_map_T = build_group_map(T_all,nPerGroup)

    # Temporary AR transformation buffers
    maxp = maximum(p1)
    φtmp = zeros(Float64, maxp)
    Ptmp = zeros(Float64, maxp)
    ϕtmp = zeros(Float64, maxp, maxp)

    # Buffers for backward sampling
    KG_buf   = zeros(nLags, nLags)
    tmp_vec  = zeros(nLags)
    tmp_mat  = zeros(nLags, nLags)
    tmp_mat2 = zeros(nLags, nLags)
    if scaling == :full || scaling == :fulllocal ||scaling == :diag || scaling == :diaglocal || scaling == :full_global

    # SCALING - now only for SAR!!!
    Svec = zeros(nLags, nLags, T) # Storage for scaling matrices
        println("Calibrating Scaling matrix the Gibbs run with no scaling")
        algoSettingsCalibrate = (; algoSettings..., scaling = :none, nIter = nCalibScale, nBurn = round(Int, 0.1 * nCalibScale), normalization = false, fixed_scaling = false, thin_factor = 1)
        priorSettings = (; priorSettings..., m₀ = m₀);
        modelSettingsCalibrate = (; modelSettings..., Cargs = deepcopy(Cargs), Z = copy(Z))
        resCalibrate = GibbsSamplerTVSARMA_full(y_g, Y, priorSettings, modelSettingsCalibrate, algoSettingsCalibrate; save_filtering = false)
        θpost0 = resCalibrate[1]
        mu_hat = zeros(eltype(θpost0), nLags)

        ### Scaling based on all obs.
        if scaling == :full || scaling == :fulllocal
            for t in 1:T #t=1

                # Reference state at time t
                @views for j in eachindex(mu_hat)
                    mu_hat[j] = median(θpost0[t, j, :])
                end

                # Fisher information
                if scaling == :full

                # Group-adjusted Fisher scaling
                FI = Matrix(nPerGroup * FisherInfo_full_global_gaussian(mu_hat, σₑ[1]^2, Cargs, cache_ar, ws; INTERCEPT = INTERCEPT, startcol = startcol, ztrans = ztrans, negative_signs = true)/T_all)
                else  # scaling == :fulllocal
                    FI = Matrix(FisherInfo_full_global_gaussian(mu_hat, σₑ[1]^2, Cargs, cache_ar, ws; INTERCEPT = INTERCEPT, startcol = startcol, ztrans = ztrans, negative_signs = true))
                end

                # Numerical regularization
                @inbounds for i in axes(FI, 1)
                    FI[i, i] += eps()
                end

                # Full inverse Fisher
                FIinv = try
                    inv(Symmetric(FI))
                catch
                    @warn "Using pseudoinverse for Fisher information at t=$t"
                    pinv(FI)
                end

                # Optional trace normalization
                scale = normalization ? tr(FIinv) / nLags : 1.0

                # Symmetric full Fisher square root
                Svec[:, :, t] .= sqrt(Symmetric(FIinv / scale))
            end

        ### Scaling based on diagonal contributions only based on grouped contribution
        elseif scaling == :diag || scaling == :diaglocal
            for t in 1:T
                @views for j in eachindex(mu_hat)
                    mu_hat[j] = median(θpost0[t, j, :])
                end
                if scaling == :diag
                    FI = Matrix(nPerGroup * FisherInfo_full_global_gaussian(mu_hat, σₑ[1]^2, Cargs, cache_ar, ws; INTERCEPT = INTERCEPT, startcol = startcol, ztrans = ztrans, negative_signs = true) / T_all)
                else
                    FI = Matrix(FisherInfo_full_global_gaussian(mu_hat, σₑ[1]^2, Cargs, cache_ar, ws; INTERCEPT = INTERCEPT, startcol = startcol, ztrans = ztrans, negative_signs = true))
                end
                @inbounds for i in axes(FI, 1)
                    FI[i, i] += eps()
                end

                # Full inverse Fisher
                FIinv = inv(Symmetric(FI))
                scale = normalization ? tr(FIinv) / nLags : 1.0

                # Keep diagonal of the full inverse
                Svec[:, :, t] .= 0.0
                @inbounds for i in axes(FIinv, 1)
                    Svec[i, i, t] = sqrt(FIinv[i, i] / scale)
                end
            end

        # Define the scaling matrix
        ScaleMat =
            if fixed_scaling
                (par, μ, t) -> Svec[:, :, t]
            elseif scaling == :full
                (par, μ, t) -> sqrt(inv(Symmetric(groupSizes[t] * FisherInfo(par, μ, t) /T_all)))
            elseif scaling == :diag
                (par, μ, t) -> Diagonal(sqrt(inv(Symmetric(groupSizes[t] * FisherInfo(par, μ, t) / T_all))))
            elseif scaling == :fulllocal
                (par, μ, t) -> sqrt(pinv(Symmetric(FisherInfo(par, μ, t))))
            elseif scaling == :diaglocal
                (par, μ, t) -> Diagonal(sqrt(pinv(Symmetric(FisherInfo(par, μ, t)))))
            elseif scaling == :none
                (par, μ, t) -> I(nState)
            else
                error("Invalid scaling option. Choose :full, :diag, :fulllocal, diaglocal or :none.")
            end
        end
        end
    cache_use = cache_ar

    #GIBBS LOOP
    local init_y
   for i in 1:nIter # i=1

    # Draw local level using FFBS
    Σₙ = state_var_type == :DSP ? LogVol2Covs(H) : Vol2Covs(static_var)
    if scaling != :none
        Σₙ = apply_fisher_scaling(Σₙ, Svec)
    end

    # seems pretty fast and small allocation
    @inbounds @. σₑ² = σₑ .* σₑ

    # Update the state
    Σₑ_g  = group_vector(σₑ², nPerGroup) #500-element Vector{Vector{Float64}}

    #500-element Vector{Vector{Vector{Float64}}}:
    # Adjust observations for deterministic mean seasonality
    if seasonal_mean

        # Current deterministic seasonal contribution
        mul!(f_mean, F_mean, α_mean)

        # Adjust observations at the original frequency
        @inbounds for t in 1:T_all
            Y_mean_adjusted[t] = Y[t] - f_mean[t]
        end

        # Update grouped observations in-place
        @inbounds for b in 1:T
            offset = (b - 1) * nPerGroup
            for j in 1:nPerGroup
                y_g_mean_adjusted[b][j] =
                    Y_mean_adjusted[offset + j]
            end
        end
    end
    y_g_ffbs = seasonal_mean ? y_g_mean_adjusted : y_g
    ffbs_res = FFBSx(U, y_g_ffbs, A, B, Cargs, Σₑ_g, Σₙ, μ₀, Σ₀, iterations, α_ukf, β_ukf, κ_ukf, ws; resid_check = resid_label, mode = method_label, startcol = startcol, INTERCEPT = INTERCEPT, negative_signs = true, cache = cache_use, ztrans = ztrans, clipped_partials = clipped_partials, p_threshold = p_threshold, intercept_dynamics = intercept_dynamics, scaled = false, return_filtering = save_filtering)
    if save_filtering
        state, μ_T, Σ_T = ffbs_res
    else
        state = ffbs_res
    end
    if STATIC_INTERCEPT
        @assert all(state[:, 1] .== state[end, 1])
    end

    ### NEW
    # Store aligned posterior draws for EKF forecasting
    # BEFORE updating volatility processes
    if save_filtering &&
    i > nBurn &&
    ((i - nBurn) % thin_factor == 0)
        thin_idx += 1

        # Store deterministic mean seasonality
        if seasonal_mean
            α_mean_post[:, thin_idx] .= α_mean
        end

        # Sampled states
        θpost[:, :, thin_idx] .= state[2:end, :]

        # Terminal filtering moments
        μ_T_post[:, thin_idx] .= μ_T
        Σ_T_post[:, :, thin_idx] .= Σ_T

        # State innovation volatility
        Hpost[:, :, thin_idx] .= H
        ϕpost[:, thin_idx] .= ϕ
        μpost[:, thin_idx] .= μ
        if state_var_type == :static
            static_state_var[:, thin_idx] .= static_var
        end

        # Observation variance draws
        if obs_var_type in (:SV, :SVDSP)
            if nPerGroup > 1
                σₑpost[:, thin_idx] .=vec(σₑ)[1:nPerGroup:T_all]
            else
                σₑpost[:, thin_idx] .= vec(σₑ)
            end
        elseif obs_var_type == :StudentT

            # Store the common Student-t scale
            σₑpost[thin_idx] = sqrt(σ²_student)

            # Store observation-specific local precisions
            λ_student_post[:, thin_idx] .= λ_student
        else
            σₑpost[thin_idx] = σₑ[1]
        end

        # Observation-volatility parameters
   if obs_var_type == :SV
        μ̃post[:, thin_idx]   .= μ̄v
        ϕ̃post[:, thin_idx]   .= ϕ̄v
        σ̄²ₙpost[:, thin_idx] .= σ̄²ₙ
        if seasonal_SV
            γ_sv_post[:, thin_idx] .= γ_sv
            h_sv_terminal_post[thin_idx] = h̄[end]

            # Store stochastic measurement SD without seasonality
            σₑpost[:, thin_idx] .= exp.(h̄ ./ 2)

            # Temporary diagnostic
            if thin_idx <= 3
                @show thin_idx
                @show γ_sv_post[:, thin_idx]
            end
        end
    elseif obs_var_type == :SVDSP
        h̃post[:, thin_idx] .= h̄
        μ̃post[:, thin_idx] .= μ̄v
        ϕ̃post[:, thin_idx] .= ϕ̄v
        if seasonal_SV
            γ_sv_post[:, thin_idx] .= γ_sv
            h_sv_terminal_post[thin_idx] = hstar[end]

            # Stochastic measurement SD excluding seasonality
            σₑpost[:, thin_idx] .= exp.(hstar[2:end] ./ 2)
        end
    end

        # Presample observations used by the current FFBS
        if !SAR_conditional
            y_mx[:, :, thin_idx] .= init_y
        end
    end

    ### NEW
    # Update log-volatility evolution
    if INTERCEPT && intercept_dynamics in (:ll, :static)
        omega = diff(state[:, 2:end], dims=1)
    else
        omega = diff(state, dims=1)
    end
    @assert size(omega, 2) == nInnov

    # Standardize state innovations by Fisher scaling
    # omega_t <- S_t^{-1} omega_t
    if scaling != :none
        tmp = similar(view(omega, 1, :))
        for t in 1:T
            if intercept_dynamics === :ll

                # c_t itself has been removed from omega,
                # so use the corresponding Fisher submatrix
                St = @view Svec[2:end, 2:end, t]
                tmp .= St \ @view(omega[t, :])
            else
                St = @view Svec[:, :, t]
                tmp .= St \ @view(omega[t, :])
            end
            @view(omega[t, :]) .= tmp
        end
    end
    if state_var_type == :DSP
        if nPerGroup == 1
            update_dsp!(omega, S, H, H̃, ξ, ϕ, μ, σ²ₙ, ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀, mixLogχ²₁, m, v, postDist, Dᵩ; offset = eps(), updateσₙ = updateσₙ, α = α, β = β)
        else
            update_dsp_grouped!(omega, S, H, H̃, ξ, ϕ, μ, σ²ₙ, ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀, mixLogχ²₁, m, v, postDist, Dᵩ; g = nPerGroup, zprev_buf = zprev_buf, zcurr_buf = zcurr_buf, prop_sd_phi = prop_sd_phi, acc_phi = acc_phi, updateσₙ = updateσₙ, α = α, β = β, INTERCEPT = INTERCEPT)
        end
    else

        ### Var.
        alpha_state_hat = alpha_sigma + size(omega, 1) / 2
        static_var .= compute_noise_SARMA(alpha_state_hat, beta_sigma, omega)
    end

    # SAR regressors and residuals
    # Expand AR coefficients
    @views @inbounds for t in 1:T
        row = state[t+1, startcol:stopcol]
        out = ϕ_mat[:, t]
        MultiSARMAtoReg_cached!(out, row, cache_ar; ztrans = ztrans, negative_signs = true)
    end
    expand_grouped_states_fast!(ϕ_expanded, ϕ_mat, nPerGroup, T_all)
    ϕ_sum = vec(sum(ϕ_expanded; dims=1))

    # AR presample
    if !SAR_conditional
        init_y, Z = build_AR_init_opt_orig!(x0_buf, int_exp, m0_buf, group_map, ws_presample, Y, state, ϕ_expanded, activeLags_ar, p1, s1, p_max, σₑ², σy; INTERCEPT = INTERCEPT, cond_sma = nothing, Z = Z, l = nPerGroup, presample_method = presample_AR, fourier_c = seasonal_mean ? f_mean : nothing)
    end

    # Conditional mean and residuals
    compute_conditional_mean!(cond_mean, Z, ϕ_expanded, state, group_map_T; INTERCEPT = INTERCEPT)
    compute_residuals!(residuals, Y, cond_mean)

    # Recompute Cargs
    if !SAR_conditional
        @inbounds copyto!(Cargs[1][1], view(Z, 1, :))
    end

    # Update deterministic mean seasonality
    if seasonal_mean

        # Sample Fourier coefficients conditional on
        # current SAR states and measurement variance
        update_mean_seasonality!(α_mean, Y, cond_mean, F_mean, σₑ; prior_sd = σ₀_mean_fourier)

        # Reconstruct deterministic seasonal mean
        mul!(f_mean, F_mean, α_mean)

        # Update full conditional mean and residuals
        @inbounds for t in 1:T_all
            cond_mean[t] += f_mean[t]
            residuals[t] = Y[t] - cond_mean[t]
        end

        # Initial diagnostics
        if i <= 5
            @show i
            @show α_mean
            @show extrema(f_mean)
        end
    end

    # Update observation noise / SV
    if obs_var_type == :SV

        # 1. Update stochastic log-volatility
        h̄, ϕ̄v, μ̄v, σ̄²ₙ =
            UpdateErrorVolatility_Gaussian_grouped!(residuals, h̄, ϕ̄v, μ̄v, σ̄²ₙ, ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀, mixLogχ²₁, m, v; g = nPerGroup, offsetSV = eps(), f_sv = seasonal_SV ? f_sv : nothing)
        if seasonal_SV

            # 2. Sample seasonal Fourier coefficients
            update_sv_seasonality!(γ_sv, residuals, h̄, F_sv, mixLogχ²₁, m, v; g = nPerGroup, prior_sd = σ₀_SV_fourier, offsetSV = eps())
            if i <= 5
                @show i
                @show γ_sv
            end

            # 3. Recompute seasonal log-variance
            compute_sv_seasonality!(f_sv, F_sv, γ_sv)
            if i <= 5
                @show extrema(f_sv)
            end

            # 4. Reconstruct total measurement SD
            expand_seasonal_sv_sd!(σₑ, h̄, f_sv, nPerGroup)
        else

            # Ordinary Gaussian SV — unchanged
            expand_gaussian_sv_sd!(σₑ, h̄, nPerGroup)
        end
    elseif obs_var_type == :SVDSP
            if nPerGroup > 1

                # Grouped SVDSP
                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v =
                    UpdateErrorVolatility_DSP_grouped(residuals, h̄, hstar, h̃, ξ̄, ϕ̄v, μ̄v, ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀, mixLogχ²₁, postDistsv, m, v, Ssv, σ0^2, ws_svdsp; g = nPerGroup, σ̄²ₙ = 1.0, offsetSV = eps(), f_sv = seasonal_SV ? f_sv : nothing)
                if seasonal_SV

                # Stochastic measurement log-variance, excluding hstar[1]
                h_sv = view(hstar, 2:length(hstar))

                # Sample seasonal Fourier coefficients
                update_sv_seasonality!(γ_sv, residuals, h_sv, F_sv, mixLogχ²₁, m, v; g = nPerGroup, prior_sd = σ₀_SV_fourier, offsetSV = eps())

                # Reconstruct deterministic seasonal log-variance
                compute_sv_seasonality!(f_sv, F_sv, γ_sv)

                # Reconstruct total measurement SD
                expand_seasonal_sv_sd!(σₑ, h_sv, f_sv, nPerGroup)
            else

                # Ordinary SVDSP — unchanged
                @inbounds for b in 1:T
                    σₑ_g[b] = exp(hstar[b + 1] / 2)
                end
                expand_sigma_grouped!(σₑ, σₑ_g, nPerGroup, T_all; divide_by_sqrt_group = false)
            end
            else

                # Original ungrouped SVDSP
                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v =
                    UpdateErrorVolatility_DSP(residuals, h̄, hstar, h̃, ξ̄, ϕ̄v, μ̄v, ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀, mixLogχ²₁, postDistsv, m, v, Ssv, σ0^2; σ̄²ₙ = 1.0, offsetSV = eps())
                @inbounds for t in 1:T_all
                    σₑ[t] = exp(hstar[t + 1] / 2)
                end
            end
        elseif obs_var_type == :static
            σₑ = compute_noise_SARMA(alpha_sigma_hat, beta_sigma, residuals)
            σₑ = fill(σₑ, T_all, 1)
        elseif obs_var_type == :StudentT

        # Student-t measurement noise
        @assert length(residuals) == T_all
        σ²_student = update_student_t_noise!(σₑ, λ_student, residuals, σ²_student, ν_student, alpha_sigma, beta_sigma)
        else
            error("obs_var_type must be :SV, :SVDSP, " *":static or :StudentT")
        end

        # Store draws
        if !save_filtering && i > nBurn && ((i - nBurn) % thin_factor == 0)
            thin_idx += 1

            # Store deterministic mean seasonality
            if seasonal_mean
                α_mean_post[:, thin_idx] .= α_mean
            end
            θpost[:, :, thin_idx] .= state[2:end, :]
            Hpost[:, :, thin_idx] .= H

            # Observation variance draws
            if obs_var_type in (:SV, :SVDSP)
                if nPerGroup > 1
                    σₑpost[:, thin_idx] .=vec(σₑ)[1:nPerGroup:T_all]
                else
                    σₑpost[:, thin_idx] .= vec(σₑ)
                end
            elseif obs_var_type == :StudentT

                # Store the common Student-t scale
                σₑpost[thin_idx] = sqrt(σ²_student)

                # Store observation-specific local precisions
                λ_student_post[:, thin_idx] .= λ_student
            else
                σₑpost[thin_idx] = σₑ[1]
            end
            ϕpost[:, thin_idx] .= ϕ
            μpost[:, thin_idx] .= μ

            # Static state variance
            if state_var_type == :static
                static_state_var[:, thin_idx] .= static_var
            end

            # Observation-volatility parameters
            if obs_var_type == :SV
            μ̃post[:, thin_idx]   .= μ̄v
            ϕ̃post[:, thin_idx]   .= ϕ̄v
            σ̄²ₙpost[:, thin_idx] .= σ̄²ₙ
            if seasonal_SV
                γ_sv_post[:, thin_idx] .= γ_sv
                h_sv_terminal_post[thin_idx] = h̄[end]

                # Stochastic measurement SD without seasonality
                σₑpost[:, thin_idx] .= exp.(h̄ ./ 2)

                # Temporary diagnostic
                if thin_idx <= 3
                    @show thin_idx
                    @show γ_sv_post[:, thin_idx]
                end
            end
    elseif obs_var_type == :SVDSP
        h̃post[:, thin_idx] .= h̄
        μ̃post[:, thin_idx] .= μ̄v
        ϕ̃post[:, thin_idx] .= ϕ̄v
        if seasonal_SV
            γ_sv_post[:, thin_idx] .= γ_sv
            h_sv_terminal_post[thin_idx] = hstar[end]

            # Stochastic measurement SD excluding seasonality
            σₑpost[:, thin_idx] .= exp.(hstar[2:end] ./ 2)
        end
        end

            # Model-specific storage
            if !SAR_conditional
                y_mx[:, :, thin_idx] .= init_y
            end
        end
        end # end Gibbs

        # Return draws
    if !SAR_conditional
        if obs_var_type in (:SV, :SVDSP)
            res = (θpost, Hpost, σₑpost, ϕpost, μpost, μ̃post, ϕ̃post, h̃post, σ̄²ₙpost, y_mx, static_state_var)
        else
            res = (θpost, Hpost, σₑpost, ϕpost, μpost, y_mx, static_state_var, cond_mean_post)
        end
    else
        if obs_var_type in (:SV, :SVDSP)
            res = (θpost, Hpost, σₑpost, ϕpost, μpost, μ̃post, ϕ̃post, h̃post, σ̄²ₙpost, static_state_var, intercept_true)
        else
            res = (θpost, Hpost, σₑpost, ϕpost, μpost)
        end
    end

    # NEW: Student-t local precision posterior
    if obs_var_type == :StudentT
        res = (res..., λ_student_post)
    end

    # Terminal filtering moments
    res = save_filtering ? (res..., μ_T_post, Σ_T_post) : res

    # Optional deterministic mean seasonality posterior
    if seasonal_mean
        seasonal_mean_post = (α_post = α_mean_post, period = period_mean, K      = K_mean, T_all  = T_all)
        res = (res..., seasonal_mean_post)
    end

    # Optional seasonal volatility posterior
    if seasonal_SV
        seasonal_sv_post = (γ_post = γ_sv_post, h_terminal_post = h_sv_terminal_post, period = period_SV, K = K_SV, T_all = T_all)
        res = (res..., seasonal_sv_post)
    end
    return res
end

