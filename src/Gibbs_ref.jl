

# ============================================================
# IEKF workspace (UPDATED)
# - Keeps your old (S, K, Joseph) path
# - Adds extra buffers for the "ny-large" exact information-form path
# ============================================================

struct IEKFWorkspace{T}
    # --- old path buffers ---
    C̄::Matrix{T}          # ny×n
    resid::Vector{T}       # ny
    K::Matrix{T}           # n×ny
    tmp_ny_n::Matrix{T}    # ny×n
    tmp_n_ny::Matrix{T}    # n×ny
    tmp_n_n::Matrix{T}     # n×n
    tmp_n_n2::Matrix{T}    # n×n
    S::Matrix{T}           # ny×ny
    U::Matrix{T}           # ny×ny
    I_n::Matrix{T}         # n×n

    reg_terms::Vector{T}   # nreg
    Jg::Matrix{T}          # nreg×pfit  (your jacobian buffer)

    # --- new path buffers (ny-large info-form, exact) ---
    tmp_ny::Vector{T}      # ny   (R^{-1} * resid)
    b::Vector{T}           # n    (C' R^{-1} resid)
    δ::Vector{T}           # n    (state increment)
    W::Matrix{T}           # n×n  (C' R^{-1} C)
    A::Matrix{T}           # n×n  (I + Ω̄ W)
    X::Matrix{T}           # n×n  (scratch for solves/products)

     # --- NEW sequential EKF buffer ---
    v::Vector{T}           # n   (Σ * c_j)

    #v::Vector{T}      # n
    δμ::Vector{T}     # n
    
end


function IEKFWorkspace(n::Int, ny::Int, nreg::Int, pfit::Int; T=Float64)
    IEKFWorkspace{T}(
        # old
        zeros(T, ny, n),
        zeros(T, ny),
        zeros(T, n, ny),
        zeros(T, ny, n),
        zeros(T, n, ny),
        zeros(T, n, n),
        zeros(T, n, n),
        zeros(T, 1, 1), # for seq.
        zeros(T, 1, 1), # for seq.
        #zeros(T, ny, ny),
        #zeros(T, ny, ny),
        Matrix{T}(LinearAlgebra.I, n, n),

        zeros(T, nreg),
        zeros(T, nreg, pfit),

        # new
        zeros(T, ny),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n, n),
        zeros(T, n, n),
        zeros(T, n, n),
        
        # --- NEW sequential EKF buffer ---
        #zeros(T, n)   # v = Σ * c_j

        # in constructor add:
        zeros(T, n),      # v
        zeros(T, n),      # δμ
    )
end


function GibbsSamplerTVSARMA_full(y_g, Y, priorSettings, modelSettings, algoSettings;
    save_filtering::Bool = false,ν_student::Float64 = 5.0)
    # ==================================================
    # Dimensions
    # ==================================================
    T = length(y_g)

    #intercept_dynamics = :ll   # or :rw
    #intercept_dynamics = INTERCEPT ? :ll : :none

    # ==================================================
    # Prior settings
    # ==================================================
    ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀, μ₀, Σ₀,
    σₑ, alpha_sigma, beta_sigma, alpha_sigma_hat,
    α_ukf, β_ukf, κ_ukf, x_mean, sd = priorSettings

    # ==================================================
    # Algorithm settings
    # ==================================================
    nBurn, nIter, INTERCEPT, resid_label,method_label, model_type,
    SAR_conditional, obs_var_type , state_var_type, ma_regressor_type,
    clipped_partials,p_threshold, presample_AR,presample_MA,scaling,
    FisherInfo,normalization,fixed_scaling,nCalibScale,freeze_iter,thin_factor  = algoSettings 

    if save_filtering && model_type != :SAR
        error("Filtering storage currently supported only for :SAR.")
    end

    # ==================================================
    # Model settings
    # ==================================================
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

    STATIC_INTERCEPT = INTERCEPT && intercept_dynamics === :static
    NO_LEVEL_INNOV = INTERCEPT && intercept_dynamics in (:ll, :static)
    nInnov = nLags - Int(NO_LEVEL_INNOV)

    if STATIC_INTERCEPT
        @assert scaling == :none "Static intercept with Fisher scaling not yet implemented."
        @assert model_type == :SAR "Static intercept currently supported only for SAR."
    end

    # ==================================================
    # Thinning
    # ==================================================
    #thin_factor = 1
    nPost = nIter - nBurn  # 13000 - 3000 = 10000
    nThin = div(nPost, thin_factor)  # 10000 / 10 = 700  
    thin_idx = 0

    # ==================================================
    # Intercept dynamics switch (NEW)
    # ==================================================
    # :rw -> old random-walk intercept
    # :ll -> new local linear trend (second difference)
    # set to :rw if you want the old behavior

    # Number of state components used by intercept
    nInterceptStates = INTERCEPT ? (intercept_dynamics === :ll ? 2 : 1) : 0

    # ==================================================
    # Derived dimensions
    # ==================================================
    T_all = T * nPerGroup

    # ==================================================
    # Seasonal measurement volatility
    # ==================================================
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

    # ==================================================
    # Initialize latent processes
    # ==================================================
    #δ = fill(0.0, nLags)

    # ==================================================
    # Log-χ² mixture approximation
    # ==================================================
    ω, m, v   = SetUpLogChi2Mixture(nMixComp, 1)
    mixLogχ²₁ = prepare_logchi2_mix10(ω, m, v)

    #mixLogχ²₁, m, v = SetUpLogChi2Mixture(nMixComp, 1) # Only 5 and 10 component supported
    #S = zeros(Int, T, nLags)
    postDist  = zeros(T, nMixComp)
   
    # ==================================================
    # Initial latent state values
    # ==================================================
    σₑ = reshape(σₑ, :, 1)

    # ==================================================
    # Student-t measurement noise initialisation
    # ==================================================
    if obs_var_type == :StudentT

        σ²_student, λ_student, σₑ =
            init_student_t_noise(σₑ, T_all)

        # Neutral initial local precisions
        λ_student .= 1.0

        # Conditional measurement standard deviations
        σₑ .= reshape(
            sqrt.(σ²_student ./ λ_student),
            :, 1
        )

    end

    μ  = fill(m₀, nLags)
    H = fill(m₀, T, nLags)
    H_prev = fill(m₀, T, nLags)

    Hpost  = zeros(T, nLags,  nThin)
    ξ      = ones(T, nLags)
    ϕpost  = zeros(nLags,  nThin)
    μpost  = zeros(nLags,  nThin)
    #intercept_true = zeros(nThin, T_all )
    
    ϕ = fill(ϕ₀, nLags)
    S  = zeros(Int, T, nLags)
    σ²ₙ = fill(updateσₙ ? 1.0 : 1.0, nLags) ## Measurement noise scaling
    
    #scale_post  = zeros(nLags,  nThin)

    if INTERCEPT && intercept_dynamics in (:ll, :static)
        # State ordering: [c_t, d_t, coefficients...]
        # No stochastic volatility on level c_t
        Hpost  = zeros(T, nLags-1,  nThin)
        ϕpost  = zeros(nLags-1,  nThin)
        μpost  = zeros(nLags-1,  nThin)

        μ  = fill(m₀, nLags-1)
        ϕ = fill(ϕ₀, nLags-1)
        H = fill(m₀, T, nLags-1)

        #if INTERCEPT
        #H[:,1] .= -10 + log(l)
        #end

        ξ  = ones(T, nLags-1)
        S  = zeros(Int, T, nLags-1)
        σ²ₙ = fill(updateσₙ ? 1.0 : 1.0, nLags-1)
    end

    H̃     = H .- m₀
    state = zeros(T + 1, nLags)

    # ==================================================
    # State transition matrix A (UPDATED)
    # ==================================================
    A = Matrix{Float64}(LinearAlgebra.I, nLags, nLags)

    if INTERCEPT
        if intercept_dynamics === :ll
            # local linear trend:
            # c_t = c_{t-1} + d_{t-1}
            # d_t = d_{t-1}
            A[1, 2] = 1.0
        end
        # :rw needs no change (identity already does it)
    end

    # ==================================================
    # Control input (unchanged)
    # ==================================================
    B = zeros(nLags)
    U = zeros(T, 1)

    # ==================================================
    # Storage for MCMC draws
    # ==================================================

    θpost = zeros(T, nLags, nThin)
    μ_T_post = save_filtering ? zeros(nLags, nThin) : nothing
    Σ_T_post = save_filtering ? zeros(nLags, nLags, nThin) : nothing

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

    # ==================================================
    # Remaining code
    # ==================================================

    total_params = size(Z, 2)
    Cargs_raw = [Vector{Float64}(undef, total_params) for _ in 1:T_all] 
    σₑ² = similar(σₑ)
    Dᵩ = BandedMatrix(-1 => repeat([-ϕ[1]], T-1),0 => Ones(T))
  
    # ==================================================
    # Observation equation setup
    # ==================================================

    if model_type == :SMA

        σy = nothing
        σ0 = σₑ[1]

        ψ_mat      = Matrix{Float64}(undef, total_params, T)
        ψ_expanded = Matrix{Float64}(undef, total_params, T_all)

        residuals = fill(0.0, T_all)
        errors    = fill(0.0, T_all + p_max[2])

        #freeze_iter = 1000
        errors_med  = zeros(T_all + p_max[2], freeze_iter)
        errors_mx  = reshape(
            errors_med,
            T_all + p_max[2],
            1,
            freeze_iter
        )

        Z_fixed     = nothing


    elseif model_type == :SARMA

        σ0 = σₑ[1]
        σy = σₑ[1]^2

        ar_zcols = 1:length(activeLags_ar)
        ma_zcols = (length(activeLags_ar)+1):total_params

        Z_ar = copy(@view Z[:, ar_zcols])
        Z_ma = copy(@view Z[:, ma_zcols])

        #Z_ar = Z[:, 1:length(activeLags_ar)]
        #Z_ma = Z[:, length(activeLags_ar)+1:total_params]

        σy = var(@view Y[1:min(end, 30)])

        errors = fill(0.0, T_all + p_max[2])
        y_mx   = zeros(p_max[1], 1, nThin)

        ϕ_mat      = Matrix{Float64}(undef, length(activeLags_ar), T)
        ϕ_expanded = Matrix{Float64}(undef, length(activeLags_ar), T_all)

        ψ_mat      = Matrix{Float64}(undef, length(activeLags_ma), T)
        ψ_expanded = Matrix{Float64}(undef, length(activeLags_ma), T_all)

        nθ_ar = sum(p1)
        nθ_ma = sum(p2)

        ar_cols = startcol : (startcol + nθ_ar - 1)
        ma_cols = (startcol + nθ_ar) : (startcol + nθ_ar + nθ_ma - 1)

        freeze_iter = 1000
        errors_med = zeros(T_all + p_max[2], freeze_iter)
        errors_mx  = reshape(
            errors_med,
            T_all + p_max[2],
            1,
            freeze_iter
        )
        Z_fixed     = nothing


    elseif model_type == :SAR

        σ0 = σₑ[1]
        σy = Statistics.var(@view Y[1:min(end, 30)])
        y_mx      = zeros(p_max[1], 1, nThin)
        residuals = fill(0.0, T_all)
        ϕ_mat      = Matrix{Float64}(undef, total_params, T)
        ϕ_expanded = Matrix{Float64}(undef, total_params, T_all)


    else
        error("model_type must be :SAR, :SMA, or :SARMA")
    end


    ############################################################
    # Stochastic volatility buffers
    ############################################################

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

        ########################################################
        # Posterior storage
        ########################################################

        μ̃post   = zeros(T_sv, nThin)
        ϕ̃post   = zeros(T_sv, nThin)
        σ̄²ₙpost = zeros(T_sv, nThin)
        h̃post = zeros(T_sv, nThin)

        # Seasonal measurement volatility posterior
        γ_sv_post = zeros(Float64, 2*K_SV, nThin)
        h_sv_terminal_post = zeros(Float64, nThin)

        ########################################################
        # Original-scale and grouped standard deviations
        ########################################################

        σₑ_full = Vector{Float64}(undef, T_all)
        σₑ_g    = Vector{Float64}(undef, T_sv)

        ########################################################
        # Grouped SVDSP workspace
        ########################################################

        ws_svdsp = if obs_var_type == :SVDSP && nPerGroup > 1
            GroupedSVDSPWorkspace(T_all, T)
        else
            nothing
        end
    end

    # ==================================================
    # Static state variance
    # ==================================================

    static_var = zeros(nInnov)
    if state_var_type == :static
        static_var .= exp.(H[1, :])
    end

    # ==================================================
    # DSP buffers
    # ==================================================

    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)

    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)

    @show T
    @show length(zprev_buf)
    @show length(zcurr_buf)

    prop_sd_phi = fill(0.05, nInnov)
    acc_phi     = zeros(Int, nInnov)

    # ==================================================
    # AR / MA / ARMA buffers
    # ==================================================

    kl_ar = length(activeLags_ar)
    kl_ma = length(activeLags_ma)

    if model_type == :SAR

        intercept_true = zeros(nThin, T)

        pFit = sum(p1)

        p = p_max[1]

        maxlag = p
        kl     = length(activeLags_ar)

        ws_presample = build_presample_workspace(
            maxlag,
            activeLags_ar
        )

        group_map = build_group_map(p,nPerGroup)

        int_exp = zeros(Float64, p)
        x0_buf  = zeros(Float64, p)
        m0_buf  = zeros(Float64, p)

        ws = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl,
            pFit;
            T = Float64
        )


    elseif model_type == :SMA

        pFit = sum(p2)

        q         = p_max[2]
        maxlag_ma = maximum(activeLags_ma)
        kl        = length(activeLags_ma)

        ws_sma = build_SMA_workspace(q)

        # SMA does not use AR presample buffers
        int_exp = nothing
        x0_buf  = nothing
        m0_buf  = nothing

        ws = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl,
            pFit;
            T = Float64
        )


    elseif model_type == :SARMA

        #pFit = sum(p1)

        maxlag_ma = maximum(activeLags_ma)

        intercept_true = zeros(nThin, T)

        nma = length(ma_cols)

        if INTERCEPT
            nar_inter = length(ar_cols) + 1
            nar       = length(ar_cols)
        else
            nar       = length(ar_cols)
            nar_inter = nar
        end


        # --------------------------------------------------
        # AR buffers
        # --------------------------------------------------

        p     = p_max[1]
        kl_ar = length(activeLags_ar)

        ws_AR_presample = build_presample_workspace(
            p,
            activeLags_ar
        )

        group_map_ar = build_group_map(
            p,
            nPerGroup
        )

        int_exp = zeros(Float64, p)
        x0_buf  = zeros(Float64, p)
        m0_buf  = zeros(Float64, p)

        ws_ar = IEKFWorkspace(
            nar_inter,
            nPerGroup,
            kl_ar,
            nar;
            T = Float64
        )


        # --------------------------------------------------
        # MA buffers
        # --------------------------------------------------

        q     = p_max[2]
        kl_ma = length(activeLags_ma)

        ws_sma = build_SMA_workspace(q)

        ws_ma = IEKFWorkspace(
            nma,
            nPerGroup,
            kl_ma,
            nma;
            T = Float64
        )

        # --------------------------------------------------
        # Full SARMA workspace
        # --------------------------------------------------

        pFit = sum(p1) + sum(p2)
        ws_sarma = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl_ar + kl_ma,
            pFit;
            T = Float64
        )
    end


    # ==================================================
    # Common buffers
    # ==================================================

    cond_mean_post = zeros(Float64, T_all)
    cond_mean      = zeros(Float64, T_all)
    residuals      = zeros(Float64, T_all)

    group_map_T = build_group_map(T_all,nPerGroup)

    # ==================================================
    # Temporary AR transformation buffers
    # ==================================================

    maxp = maximum(p1)

    φtmp = zeros(Float64, maxp)
    Ptmp = zeros(Float64, maxp)
    ϕtmp = zeros(Float64, maxp, maxp)


    # ==================================================
    # Buffers for backward sampling
    # ==================================================

    KG_buf   = zeros(nLags, nLags)
    tmp_vec  = zeros(nLags)
    tmp_mat  = zeros(nLags, nLags)
    tmp_mat2 = zeros(nLags, nLags)

 
    if scaling == :full || scaling == :fulllocal ||scaling == :diag || scaling == :diaglocal || scaling == :full_global 
        
    # ==================================================
    # SCALING - now only for SAR!!!
    # ==================================================
    Svec = zeros(nLags, nLags, T) # Storage for scaling matrices


        println("Calibrating Scaling matrix the Gibbs run with no scaling")

        algoSettingsCalibrate = (;
            algoSettings...,
            scaling = :none,
            nIter = nCalibScale,
            nBurn = round(Int, 0.1 * nCalibScale),
            normalization = false,
            fixed_scaling = false,
            thin_factor = 1
        )

        priorSettings = (; priorSettings..., m₀ = m₀);


        modelSettingsCalibrate = (;
            modelSettings...,
            Cargs = deepcopy(Cargs),
            Z = copy(Z)
        )

        resCalibrate = GibbsSamplerTVSARMA_full(
            y_g, Y,
            priorSettings,
            modelSettingsCalibrate,
            algoSettingsCalibrate;
            save_filtering = false
        )

        θpost0 = resCalibrate[1]
        
        mu_hat = zeros(eltype(θpost0), nLags)

        ### Scaling based on all obs.
        if scaling == :full || scaling == :fulllocal

            for t in 1:T #t=1

                # --------------------------------------------------
                # Reference state at time t
                # --------------------------------------------------
                @views for j in eachindex(mu_hat)
                    mu_hat[j] = median(θpost0[t, j, :])
                end

                # --------------------------------------------------
                # Fisher information
                # --------------------------------------------------
                if scaling == :full

                # Group-adjusted Fisher scaling
                FI = Matrix(nPerGroup *
                 FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true)/T_all)

                else  # scaling == :fulllocal
                    FI = Matrix(
                             FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true))
                        
                end

                # --------------------------------------------------
                # Numerical regularization
                # --------------------------------------------------
                @inbounds for i in axes(FI, 1)
                    FI[i, i] += eps()
                end

                # --------------------------------------------------
                # Full inverse Fisher
                # --------------------------------------------------
                FIinv = try
                    inv(Symmetric(FI))
                catch
                    @warn "Using pseudoinverse for Fisher information at t=$t"
                    pinv(FI)
                end

                # --------------------------------------------------
                # Optional trace normalization
                # --------------------------------------------------
                scale = normalization ? tr(FIinv) / nLags : 1.0

                # --------------------------------------------------
                # Symmetric full Fisher square root
                # --------------------------------------------------
                Svec[:, :, t] .= sqrt(Symmetric(FIinv / scale))
            end

        ### Scaling based on diagonal contributions only based on grouped contribution
        elseif scaling == :diag || scaling == :diaglocal

            for t in 1:T

                @views for j in eachindex(mu_hat)
                    mu_hat[j] = median(θpost0[t, j, :])
                end

                if scaling == :diag
                    FI = Matrix(nPerGroup *
                            FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true) / T_all)
                else
                    FI = Matrix(FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true))
                end

                @inbounds for i in axes(FI, 1)
                    FI[i, i] += eps()
                end

                # Full inverse Fisher
                FIinv = inv(Symmetric(FI))

                # Remove common inverse-Fisher magnitude if requested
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
                error("Invalid scaling option. Choose :full, :diag,     
                    :fulllocal, diaglocal or :none.")
            end

        end

        end


        if model_type in (:SAR, :SMA)
            cache_use =
                model_type == :SAR ? cache_ar :
                model_type == :SMA ? cache_ma :
                error("Invalid model type")
        end


    ######
    #GIBBS LOOP
    ######

    local init_y

   for i in 1:nIter # i=1

    # ==================================================
    # Draw local level using FFBS
    # ==================================================
    
    Σₙ = state_var_type == :DSP ? LogVol2Covs(H) : Vol2Covs(static_var)

    if scaling != :none
        Σₙ = apply_fisher_scaling(Σₙ, Svec)
    end

    # seems pretty fast and small allocation

    # ==================================================
    # Precompute σₑ² in-place (NO allocation)
    # ==================================================
    @inbounds @. σₑ² = σₑ .* σₑ
   
    # ==================================================
    # Update the state
    # ==================================================

    Σₑ_g  = group_vector(σₑ², nPerGroup) #500-element Vector{Vector{Float64}}
    #500-element Vector{Vector{Vector{Float64}}}:

    if model_type == :SARMA

         state = FFBSx_sarma(
            U, y_g, A, B, Cargs, Σₑ_g, Σₙ, μ₀, Σ₀,
            iterations, α_ukf, β_ukf, κ_ukf, ws_ar, ws_ma, ws_sarma, kl_ar,kl_ma;
            resid_check = resid_label,
            mode = method_label,
            startcol = startcol,
            INTERCEPT = INTERCEPT,
            ar_cols = ar_cols,
            ma_cols = ma_cols,
            nar_inter = nar_inter,
            cache_ar = cache_ar,
            cache_ma = cache_ma,
            ztrans = ztrans,
            clipped_partials = clipped_partials,
            p_threshold = p_threshold,
            intercept_dynamics = intercept_dynamics
        )
        
    else

        ffbs_res = FFBSx(
            U, y_g, A, B, Cargs, Σₑ_g, Σₙ, μ₀, Σ₀,
            iterations, α_ukf, β_ukf, κ_ukf, ws;
            resid_check = resid_label,
            mode = method_label,
            startcol = startcol,
            INTERCEPT = INTERCEPT,
            negative_signs = model_type == :SAR,
            cache = cache_use,
            ztrans = ztrans,
            clipped_partials = clipped_partials,
            p_threshold = p_threshold,
            intercept_dynamics = intercept_dynamics,
            scaled = false,
            return_filtering = save_filtering
        )

        if save_filtering
            state, μ_T, Σ_T = ffbs_res
        else
            state = ffbs_res
        end

        if STATIC_INTERCEPT
            @assert all(state[:, 1] .== state[end, 1])
        end
    end
        
    ### NEW

    # ==================================================
    # Store aligned posterior draws for EKF forecasting
    # BEFORE updating volatility processes
    # ==================================================

    if save_filtering &&
    i > nBurn &&
    ((i - nBurn) % thin_factor == 0)

        thin_idx += 1

        # --------------------------------------------------
        # Sampled states
        # --------------------------------------------------

        θpost[:, :, thin_idx] .= state[2:end, :]

        # --------------------------------------------------
        # Terminal filtering moments
        # --------------------------------------------------

        μ_T_post[:, thin_idx] .= μ_T
        Σ_T_post[:, :, thin_idx] .= Σ_T

        # --------------------------------------------------
        # State innovation volatility
        # --------------------------------------------------

        Hpost[:, :, thin_idx] .= H

        ϕpost[:, thin_idx] .= ϕ
        μpost[:, thin_idx] .= μ

        if state_var_type == :static
            static_state_var[:, thin_idx] .= static_var
        end

        # --------------------------------------------------
        # Observation variance draws
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Observation-volatility parameters
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Presample observations used by the current FFBS
        # --------------------------------------------------

        if !SAR_conditional
            y_mx[:, :, thin_idx] .= init_y
        end
    end

    ### NEW
    
    # ==================================================
    # Update log-volatility evolution
    # ==================================================
    
    if INTERCEPT && intercept_dynamics in (:ll, :static)
        omega = diff(state[:, 2:end], dims=1)
    else
        omega = diff(state, dims=1)
    end

    @assert size(omega, 2) == nInnov

    # --------------------------------------------------
    # Standardize state innovations by Fisher scaling
    # omega_t <- S_t^{-1} omega_t
    # --------------------------------------------------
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

            update_dsp!(
                omega, S, H, H̃, ξ, ϕ, μ, σ²ₙ,
                ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
                mixLogχ²₁, m, v, postDist, Dᵩ;
                offset = eps(),
                updateσₙ = updateσₙ,
                α = α,
                β = β
            )

        else

            update_dsp_grouped!(
                omega, S, H, H̃, ξ, ϕ, μ, σ²ₙ,
                ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
                mixLogχ²₁, m, v, postDist, Dᵩ;
                g = nPerGroup,
                zprev_buf = zprev_buf,
                zcurr_buf = zcurr_buf,
                prop_sd_phi = prop_sd_phi,
                acc_phi = acc_phi,
                updateσₙ = updateσₙ,
                α = α,
                β = β,
                INTERCEPT = INTERCEPT
            )

        end

    else

        ### Var.
        alpha_state_hat = alpha_sigma + size(omega, 1) / 2
        static_var .= compute_noise_SARMA(
            alpha_state_hat,
            beta_sigma,
            omega
        )

    end

    # ============================================================
    # Infer errors / construct regressors
    # model_type ∈ (:SAR, :SMA, :SARMA)
    # ============================================================

    if model_type == :SARMA

        @inbounds Threads.@threads for t in 1:T
            row    = view(state, t+1, ar_cols)
            out_ar = view(ϕ_mat, :, t)

            MultiSARMAtoReg_cached!(
                out_ar,
                row,
                cache_ar;
                ztrans = ztrans,
                negative_signs = true
            )
        end

        expand_grouped_states_fast!(
            ϕ_expanded,
            ϕ_mat,
            nPerGroup,
            T_all
        )

        ϕ_sum = vec(sum(ϕ_expanded; dims=1))


        # --------------------------------------------------------
        # Expand MA coefficients
        # --------------------------------------------------------

        @inbounds Threads.@threads for t in 1:T
            row    = view(state, t+1, ma_cols)
            out_ma = view(ψ_mat, :, t)

            MultiSARMAtoReg_cached!(
                out_ma,
                row,
                cache_ma;
                ztrans = ztrans,
                negative_signs = false
            )
        end

        expand_grouped_states_fast!(
            ψ_expanded,
            ψ_mat,
            nPerGroup,
            T_all
        )

        # --------------------------------------------------------
        # AR presample stage
        # --------------------------------------------------------

        ma_sums = Vector{Float64}(undef, p_max[1])
        obs_ar  = Vector{Float64}(undef, p_max[1])

        @inbounds for t in 1:p_max[1]

            ma_sums[t] = dot(
                @view(Z_ma[t, :]),
                @view(ψ_expanded[:, t])
            )

            obs_ar[t] = Y[t] - ma_sums[t]
        end

        init_y, Z_ar = build_AR_init_opt_orig!(
            x0_buf,
            int_exp,
            m0_buf,
            group_map_ar,
            ws_AR_presample,
            obs_ar,
            state,
            ϕ_expanded,
            activeLags_ar,
            p1,
            s1,
            p_max,
            σₑ²,
            σy;
            INTERCEPT = INTERCEPT,
            cond_sma  = ma_sums[1],
            Z         = Z_ar,
            l         = nPerGroup
        )


        # --------------------------------------------------------
        # Learn MA regressors, then freeze
        # --------------------------------------------------------
        
        obs_ma = copy(Y)
        @inbounds for t in 1:T_all# t=1
            obs_ma[t] -= dot(@view(Z_ar[t, :]), @view(ϕ_expanded[:, t]))
        end

        if ma_regressor_type == :median_freeze

            # ------------------------------------------------------
            # Phase 1: ordinary/current-error MA reconstruction
            # ------------------------------------------------------
            if i <= freeze_iter

                errors_reg = build_MA_errors_banded(
                    errors,
                    obs_ma,
                    state,
                    ψ_expanded,
                    activeLags_ma,
                    p2,
                    s2,
                    p_max,
                    σₑ²,
                    σ0,
                    T_use,
                    nPerGroup;
                    ws_sma = ws_sma,
                    INTERCEPT = INTERCEPT,
                    ztrans = ztrans,
                    presample_mode = presample_MA,
                    use_σ0_for_presample = true
                )

                # Ordinary MA regressors based on current errors
                _, Z_ma, _ = SetupARReg_active(
                    errors_reg,
                    activeLags_ma
                )

                # Current reconstructed errors
                residuals .= errors_reg[maxlag_ma+1:end]

            # ------------------------------------------------------
            # Phase 2: Z_ma is already frozen at median-error design
            # ------------------------------------------------------
            else

                compute_conditional_mean!(
                    cond_mean,
                    Z_ma,
                    ψ_expanded,
                    state,
                    group_map_T;
                    INTERCEPT = INTERCEPT
                )

                compute_residuals!(
                    residuals,
                    obs_ma,
                    cond_mean
                )
            end


        elseif ma_regressor_type == :current

            # ------------------------------------------------------
            # Always use current reconstructed errors
            # ------------------------------------------------------

            errors_reg = build_MA_errors_banded(
                errors,
                obs_ma,
                state,
                ψ_expanded,
                activeLags_ma,
                p2,
                s2,
                p_max,
                σₑ²,
                σ0,
                T_use,
                nPerGroup;
                ws_sma = ws_sma,
                INTERCEPT = INTERCEPT,
                ztrans = ztrans,
                presample_mode = presample_MA,
                use_σ0_for_presample = true
            )

            _, Z_ma, _ = SetupARReg_active(
                errors_reg,
                activeLags_ma
            )

            residuals .= errors_reg[maxlag_ma+1:end]

        else

            error("ma_regressor_type must be :median_freeze or :current")

        end


        # ------------------------------------------------------
        # Recombine AR and MA design matrices
        # ------------------------------------------------------
        @views begin
            Z[:, ar_zcols] .= Z_ar
            Z[:, ma_zcols] .= Z_ma
        end

   elseif model_type == :SMA

    # ========================================================
    # SMA
    # ========================================================

    # --------------------------------------------------------
    # Expand MA coefficients
    # --------------------------------------------------------

    @inbounds Threads.@threads for t in 1:T
        row = view(state, t+1, startcol:stopcol)
        out = view(ψ_mat, :, t)

        MultiSARMAtoReg_cached!(
            out,
            row,
            cache_ma;
            ztrans = ztrans,
            negative_signs = false
        )
    end

    expand_grouped_states_fast!(
        ψ_expanded,
        ψ_mat,
        nPerGroup,
        T_all
    )


    # ========================================================
    # MA regressor construction
    # ========================================================

    if ma_regressor_type == :median_freeze

        # ----------------------------------------------------
        # Phase 1: ordinary/current-error algorithm
        # ----------------------------------------------------
        if i <= freeze_iter

            errors_reg = build_MA_errors_banded(
                errors,
                Y,
                state,
                ψ_expanded,
                activeLags_ma,
                p2,
                s2,
                p_max,
                σₑ²,
                σ0,
                T_use,
                nPerGroup;
                ws_sma = ws_sma,
                INTERCEPT = INTERCEPT,
                ztrans = ztrans,
                presample_mode = presample_MA,
                use_σ0_for_presample = true
            )

            # Ordinary MA regressors based on current errors
            _, Z, _ = SetupARReg_active(
                errors_reg,
                activeLags_ma
            )

            # Current reconstructed errors for variance update
            residuals .= errors_reg[maxlag_ma+1:end]


        # ----------------------------------------------------
        # Phase 2: Z is already frozen at median-error design
        # ----------------------------------------------------
        else

            compute_conditional_mean!(
                cond_mean,
                Z,
                ψ_expanded,
                state,
                group_map_T;
                INTERCEPT = INTERCEPT
            )

            compute_residuals!(
                residuals,
                Y,
                cond_mean
            )
        end


    elseif ma_regressor_type == :current

        # ----------------------------------------------------
        # Always use current reconstructed errors
        # ----------------------------------------------------

        errors_reg = build_MA_errors_banded(
            errors,
            Y,
            state,
            ψ_expanded,
            activeLags_ma,
            p2,
            s2,
            p_max,
            σₑ²,
            σ0,
            T_use,
            nPerGroup;
            ws_sma = ws_sma,
            INTERCEPT = INTERCEPT,
            ztrans = ztrans,
            presample_mode = presample_MA,
            use_σ0_for_presample = true
        )

        _, Z, _ = SetupARReg_active(
            errors_reg,
            activeLags_ma
        )

        residuals .= errors_reg[maxlag_ma+1:end]


    else

        error(
            "ma_regressor_type must be :median_freeze or :current"
        )

    end

    elseif model_type == :SAR

        # ========================================================
        # SAR
        # ========================================================

        # --------------------------------------------------------
        # Expand AR coefficients
        # --------------------------------------------------------

        @views @inbounds for t in 1:T
            row = state[t+1, startcol:stopcol]
            out = ϕ_mat[:, t]

            MultiSARMAtoReg_cached!(
                out,
                row,
                cache_ar;
                ztrans = ztrans,
                negative_signs = true
            )
        end

        expand_grouped_states_fast!(
            ϕ_expanded,
            ϕ_mat,
            nPerGroup,
            T_all
        )

        ϕ_sum = vec(sum(ϕ_expanded; dims=1))


        # --------------------------------------------------------
        # AR presample
        # --------------------------------------------------------

        if !SAR_conditional

            init_y, Z = build_AR_init_opt_orig!(
                x0_buf,
                int_exp,
                m0_buf,
                group_map,
                ws_presample,
                Y,
                state,
                ϕ_expanded,
                activeLags_ar,
                p1,
                s1,
                p_max,
                σₑ²,
                σy;
                INTERCEPT = INTERCEPT,
                cond_sma = nothing,
                Z = Z,
                l = nPerGroup,
                presample_method = presample_AR
            )
        end


        # --------------------------------------------------------
        # Conditional mean and residuals
        # --------------------------------------------------------

        compute_conditional_mean!(
            cond_mean,
            Z,
            ϕ_expanded,
            state,
            group_map_T;
            INTERCEPT = INTERCEPT
        )

        compute_residuals!(
            residuals,
            Y,
            cond_mean
        )

    else

        error("model_type must be :SAR, :SMA, or :SARMA")

    end

    # ============================================================
    # Store MA errors during adaptation and freeze median design
    # ============================================================

    if model_type in (:SMA, :SARMA) &&
        ma_regressor_type == :median_freeze &&
        i <= freeze_iter

            @views errors_med[:, i] .= errors_reg

            if i == freeze_iter

                med_error = vec(
                    median(
                        @view(errors_med[:, 1:freeze_iter]),
                        dims = 2
                    )
                )

                if model_type == :SMA

                    _, Z, _ = SetupARReg_active(
                        med_error,
                        activeLags_ma
                    )

                elseif model_type == :SARMA

                    _, Z_ma, _ = SetupARReg_active(
                        med_error,
                        activeLags_ma
                    )

                    # Put frozen MA design into combined SARMA Z
                    @views Z[:, ma_zcols] .= Z_ma

                end
            end
        end

    # ============================================================
    # Recompute Cargs
    # ============================================================

    if model_type == :SAR

        if !SAR_conditional
            @inbounds copyto!(
                Cargs[1][1],
                view(Z, 1, :)
            )
        end

    elseif model_type == :SMA || model_type == :SARMA

        build_Cargs_fast_threaded!(
            Cargs_raw,
            Z,
            T_all
        )

        Cargs = group_vector(
            Cargs_raw,
            nPerGroup
        )

    end

    # ==================================================
    # Update observation noise / SV
    # ==================================================

    if obs_var_type == :SV

        # 1. Update stochastic log-volatility
        h̄, ϕ̄v, μ̄v, σ̄²ₙ =
            UpdateErrorVolatility_Gaussian_grouped!(
                residuals,
                h̄, ϕ̄v, μ̄v, σ̄²ₙ,
                ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                mixLogχ²₁, m, v;
                g = nPerGroup,
                offsetSV = eps(),
                f_sv = seasonal_SV ? f_sv : nothing
            )

        if seasonal_SV

            # 2. Sample seasonal Fourier coefficients
            update_sv_seasonality!(
                γ_sv, residuals, h̄,
                F_sv, mixLogχ²₁, m, v;
                g = nPerGroup,
                prior_sd = σ₀_SV_fourier,
                offsetSV = eps()
            )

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
            expand_seasonal_sv_sd!(
                σₑ, h̄, f_sv, nPerGroup
            )

        else

            # Ordinary Gaussian SV — unchanged
            expand_gaussian_sv_sd!(
                σₑ, h̄, nPerGroup
            )

        end

    elseif obs_var_type == :SVDSP

            if nPerGroup > 1

                ####################################################
                # Grouped SVDSP
                ####################################################

                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v =
                    UpdateErrorVolatility_DSP_grouped(
                        residuals,
                        h̄, hstar, h̃, ξ̄, ϕ̄v, μ̄v,
                        ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                        mixLogχ²₁, postDistsv, m, v, Ssv,
                        σ0^2,
                        ws_svdsp;
                        g = nPerGroup,
                        σ̄²ₙ = 1.0,
                        offsetSV = eps(),
                        f_sv = seasonal_SV ? f_sv : nothing
                    )

                if seasonal_SV

                # Stochastic measurement log-variance, excluding hstar[1]
                h_sv = view(hstar, 2:length(hstar))

                # Sample seasonal Fourier coefficients
                update_sv_seasonality!(
                    γ_sv, residuals, h_sv,
                    F_sv, mixLogχ²₁, m, v;
                    g = nPerGroup,
                    prior_sd = σ₀_SV_fourier,
                    offsetSV = eps()
                )

                # Reconstruct deterministic seasonal log-variance
                compute_sv_seasonality!(f_sv, F_sv, γ_sv)

                # Reconstruct total measurement SD
                expand_seasonal_sv_sd!(
                    σₑ, h_sv, f_sv, nPerGroup
                )

            else

                # Ordinary SVDSP — unchanged
                @inbounds for b in 1:T
                    σₑ_g[b] = exp(hstar[b + 1] / 2)
                end

                expand_sigma_grouped!(
                    σₑ, σₑ_g, nPerGroup, T_all;
                    divide_by_sqrt_group = false
                )

            end
            else

                ####################################################
                # Original ungrouped SVDSP
                ####################################################

                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v =
                    UpdateErrorVolatility_DSP(
                        residuals,
                        h̄, hstar, h̃, ξ̄, ϕ̄v, μ̄v,
                        ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                        mixLogχ²₁, postDistsv, m, v, Ssv,
                        σ0^2;
                        σ̄²ₙ = 1.0,
                        offsetSV = eps()
                    )

                @inbounds for t in 1:T_all

                    σₑ[t] = exp(hstar[t + 1] / 2)

                end

            end

        elseif obs_var_type == :static

            σₑ = compute_noise_SARMA(
                alpha_sigma_hat,
                beta_sigma,
                residuals
            )

            σₑ = fill(σₑ, T_all, 1)

        elseif obs_var_type == :StudentT

        ######################################################
        # Student-t measurement noise
        ######################################################

        @assert length(residuals) == T_all

        σ²_student = update_student_t_noise!(
                σₑ,
                λ_student,
                residuals,
                σ²_student,
                ν_student,
                alpha_sigma,
                beta_sigma)
        else
            error("obs_var_type must be :SV, :SVDSP, " *":static or :StudentT")
        end

        # ==================================================
        # Store draws
        # ==================================================

        if !save_filtering && i > nBurn && ((i - nBurn) % thin_factor == 0)

            thin_idx += 1
            #idx = i - nBurn

            θpost[:, :, thin_idx] .= state[2:end, :]
            Hpost[:, :, thin_idx] .= H
            
            # --------------------------------------------------
            # Observation variance draws
            # --------------------------------------------------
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

            #scale_post[:, thin_idx] .= σ²ₙ
            #cond_mean_post[:, thin_idx] .= cond_mean

            # --------------------------------------------------
            # Static state variance
            # --------------------------------------------------

            if state_var_type == :static
                static_state_var[:, thin_idx] .= static_var
            end

            # --------------------------------------------------
            # Observation-volatility parameters
            # --------------------------------------------------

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


            # --------------------------------------------------
            # Model-specific storage
            # --------------------------------------------------

            if model_type == :SARMA

                #errors_mx[:, :, thin_idx] .= residuals
                y_mx[:, :, thin_idx] .= init_y

            elseif model_type == :SAR

                if !SAR_conditional
                    y_mx[:, :, thin_idx] .= init_y
                end

                #intercept_true[thin_idx,:] = x_mean .* (1 .- ϕ_sum) + state[2:end, 1]
                #intercept_true[thin_idx,:] =x_mean .* (1 .- ϕ_sum) + sd .* state[2:end, 1]

                #elseif model_type == :SMA
                #    errors_mx[:, :, thin_idx] .= errors_reg

            end
        end

        end # end Gibbs

        # ==================================================
        # Return draws
        # ==================================================

        if model_type == :SARMA

            return θpost, Hpost, σₑpost, ϕpost, μpost, errors_mx, y_mx


        elseif model_type == :SMA

            return θpost, Hpost, σₑpost, ϕpost, μpost, errors_mx


    elseif model_type == :SAR

        if !SAR_conditional

            if obs_var_type in (:SV, :SVDSP)

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    μ̃post, ϕ̃post, h̃post, σ̄²ₙpost,
                    y_mx, static_state_var
                )

            else

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    y_mx, static_state_var, cond_mean_post
                )

            end

        else

            if obs_var_type in (:SV, :SVDSP)

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    μ̃post, ϕ̃post, h̃post, σ̄²ₙpost,
                    static_state_var, intercept_true
                )

            else

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost
                )

            end

        end

        # ==================================================
        # NEW: Student-t local precision posterior
        # ==================================================

        if obs_var_type == :StudentT

            res = (res..., λ_student_post)

        end

       # ==================================================
        # Terminal filtering moments
        # ==================================================

        res = save_filtering ?
            (res..., μ_T_post, Σ_T_post) : res

        # ==================================================
        # Optional seasonal volatility posterior
        # ==================================================

        if seasonal_SV

            seasonal_sv_post = (
                γ_post = γ_sv_post,
                h_terminal_post = h_sv_terminal_post,
                period = period_SV,
                K = K_SV,
                T_all = T_all
            )

            res = (res..., seasonal_sv_post)

        end

        return res

    else

        error(
            "No valid model type selected: model_type=$model_type. " *
            "Use :SAR, :SMA, or :SARMA."
        )

    end

    end
    
### FFBS
function FFBSx(
    U, y_g, A, B,  Cargs, Σₑ, Σₙ, μ₀, Σ₀, max_iterations,
    α_ukf, β_ukf, κ_ukf, ws;
    resid_check::Bool = true,
    mode::Symbol=:iekf,
    startcol =    startcol,
    INTERCEPT::Bool=true,
    negative_signs::Bool = true,
    cache::SARMARegCache,
    ztrans::AbstractString = "partials",
    clipped_partials::Bool = false,
    p_threshold::Float64 = Inf,
    intercept_dynamics::Union{Symbol,Nothing} = nothing,
    scaled::Bool = false,
    Sdiag = nothing,
    filter_only::Bool = false,
    return_filtering::Bool = false
)

   # unpack what you use inside
    #(; cache_ar, l, intercept_dynamics,  ztrans) = modelSettings
    #Σₑ=σₑ .^2
    #Σₑ=Σₑ_g 
    
    T = size(y_g, 1)
    n = length(μ₀)
    ny = length(y_g[1])
    q = size(U, 2)

    staticA      = ndims(A) != 3
    staticΣₙ     = !(ndims(Σₙ) == 3 || eltype(Σₙ) <: PDMat)
    staticCargs  = !(Cargs isa Vector)

    # UT weights (unchanged)
    use_sigma = mode in (:iukf, :iukfl, :iplf, :diplf)
    if use_sigma
        λ  = α_ukf^2 * (n + κ_ukf) - n
        ωₘ = [λ/(n + λ); ones(2*n)/(2*(n + λ))]
        ωₛ = [λ/(n + λ) + (1 - α_ukf^2 + β_ukf); ωₘ[2:end]]
        γ  = sqrt(n + λ)
    else
        ωₘ = ωₛ = nothing
        γ  = 0.0
    end

    μ = copy(μ₀)
    Σ = Matrix(Σ₀)

    μ̄_buf = similar(μ)
    Ω̄_buf = similar(Σ)
    tmp_n_n = similar(Σ)

    μ_upd = similar(μ)
    Σ_upd = similar(Σ)

    nreg = length(cache.activeLags)
    
    Σₙ_buf = similar(Σ)

    μ_filter = zeros(T, n)
    Σ_filter = zeros(n, n, T)
    μ_pred   = zeros(T, n)
    Σ_pred   = zeros(n, n, T)

    #Σₑt = Diagonal(zeros(ny))
    At   = A

    KG_buf   = zeros(n, n)
    tmp_vec  = zeros(n)
    tmp_mat  = zeros(n,n)
    tmp_mat2 = zeros(n, n)

    #  0.025405 seconds (1.86 k allocations: 1.209 MiB)
     @views @inbounds for t in 1:T #t=1

        #At      = staticA ? A : view(A, :, :, t)
        Cargs_t = staticCargs ? Cargs : Cargs[t]

        #Σₑt = Diagonal(Σₑ_g[t])
        #copyto!(Σₑt.diag, Σₑ_g[t])

        if INTERCEPT && intercept_dynamics in (:ll, :static)
            Σₙ_base = staticΣₙ ? Σₙ : Σₙ[t]
            fill!(Σₙ_buf, 0.0)
            Σₙ_buf[2:end, 2:end] .= Σₙ_base
            Σₙt = Σₙ_buf
        else
            Σₙt = staticΣₙ ? Σₙ : Σₙ[t]
        end

        u = (q == 1) ? U[t] : view(U, t, :)
        y = y_g[t]

        # predict
        mul!(μ̄_buf, At, μ)
        μ̄_buf .+= B * u

        mul!(tmp_n_n, At, Σ)
        mul!(Ω̄_buf, tmp_n_n, At')
        #Ω̄_buf .+= Σₙt

        if scaled==true
            Σₙt_scaled  = copy(Σₙt)
            Σₙt_scaled[diagind(Σₙt_scaled)] .*= Sdiag
            Ω̄_buf .+= Σₙt_scaled
        else
            Ω̄_buf .+= Σₙt
        end
     
        kalmanfilter_update_IEKF_seq!(
            μ_upd, Σ_upd,
            μ̄_buf, Ω̄_buf,
            u, y, At, B,
            Cargs_t,
            Σₑ[t],
            #Σₑt, 
            γ, ωₘ, ωₛ,
            max_iterations,
            resid_check,
            Val(mode),
            ws;
            cache    = cache,
            ztrans   = ztrans,
            clipped_partials = clipped_partials,
            INTERCEPT   = INTERCEPT,
            p_threshold = p_threshold,
            startcol    = startcol,
            negative_signs = negative_signs
        )

        # swap
        μ, μ_upd = μ_upd, μ
        Σ, Σ_upd = Σ_upd, Σ
        μ_filter[t, :]    .= μ
        Σ_filter[:, :, t] .= Σ
        μ_pred[t, :]      .= μ̄_buf
        Σ_pred[:, :, t]   .= Ω̄_buf
    end

    # ==================================================
    # Return terminal filtering moments for forecasting
    # ==================================================

    static_intercept = INTERCEPT && intercept_dynamics === :static

    if filter_only
        return copy(μ), copy(Σ)
    end

    # ---- backward sampling ----
    X = zeros(T, n)

    @views begin
        copyto!(tmp_mat, Σ_filter[:, :, T])
        @inbounds for i in 1:n
            tmp_mat[i, i] += 1e-12
        end
        Htmp = Hermitian(tmp_mat)   # create once OUTSIDE
        FT = cholesky!(Htmp)
        randn!(tmp_vec)
        mul!(tmp_vec, FT.L, tmp_vec)
        copyto!(view(X, T, :), view(μ_filter, T, :))
        @inbounds for i in 1:n
            X[T, i] += tmp_vec[i]
        end
    end

    #At_next = ndims(A) == 3 ? @view(A[:, :, t+1]) : A
   @inbounds for t = (T-1):-1:1 #t=1
        xt      = @view X[t, :]
        xnext   = @view X[t+1, :]
        μfilt   = @view μ_filter[t, :]
        Σfilt   = @view Σ_filter[:, :, t]
        μpred   = @view μ_pred[t+1, :]
        Σpred   = @view Σ_pred[:, :, t+1]
        BackwardSim!(xt,xnext, μfilt,Σfilt,μpred,Σpred,A,KG_buf, tmp_vec, tmp_mat, tmp_mat2;
        static_intercept = static_intercept)
    end
   
    x0 = zeros(n)
    BackwardSim!(x0,view(X, 1, :),μ₀,Σ₀,view(μ_pred, 1, :), view(Σ_pred, :, :, 1),A, KG_buf, tmp_vec, tmp_mat, tmp_mat2;
    static_intercept = static_intercept)

    if return_filtering
        return [x0'; X],
            copy(μ_filter[T, :]),
            copy(Σ_filter[:, :, T])
    else
        return [x0'; X]
    end
end

###


function kalmanfilter_update_IEKF_seq!(
    μ::V,
    Σ::M,
    μ̄::V,
    Ω̄::M,
    u,
    y::V,
    A,
    B,
    Cargs,
    Σₑ::AbstractVector,
    γ::Real,
    ωₘ::Union{Nothing,AbstractVector},
    ωₛ::Union{Nothing,AbstractVector},
    max_iterations::Int,
    resid_check::Bool,
    ::Val{MODE},
    ws::IEKFWorkspace;
    cache::SARMARegCache,
    #jcache, 
    ztrans::AbstractString="partials",
    clipped_partials::Bool=false,
    INTERCEPT::Bool=false,
    p_threshold::Float64=Inf,
    startcol::Int,
    negative_signs::Bool = true
) where {
    MODE,
    V<:StridedVector,
    M<:StridedMatrix
}

    n  = length(μ̄)
    ny = length(y)

    # workspace views
    C̄        = ws.C̄
    resid     = ws.resid
    K         = ws.K
    tmp_ny_n  = ws.tmp_ny_n
    tmp_n_ny  = ws.tmp_n_ny
    tmp_n_n   = ws.tmp_n_n
    tmp_n_n2  = ws.tmp_n_n2
    S         = ws.S
    Ubuf      = ws.U
    I_n       = ws.I_n
    reg_terms = ws.reg_terms
    Jg        = ws.Jg

  
    @views begin
        # --------------------------------------------------
        # compute regression terms ψ(θ)
        # --------------------------------------------------
        θ₀ = INTERCEPT ? μ̄[1] : zero(eltype(μ̄))
        θ_work = INTERCEPT ? μ̄[startcol:end] : μ̄

        MultiSARMAtoReg_cached!(reg_terms,θ_work,cache;ztrans=ztrans,negative_signs=negative_signs)
        # --------------------------------------------------
        # Jacobian
        # -------------------------------------------------
        jacobian_C_fast!(C̄,reg_terms,Jg,μ̄,Cargs,cache,INTERCEPT=INTERCEPT,ztrans=ztrans,startcol=startcol,negative_signs=negative_signs)
        if INTERCEPT
            @assert all(C̄[:, 1] .== 1.0)
        end

        # --------------------------------------------------
        # residuals: y − h(μ̄)
        # --------------------------------------------------
        compute_resid!(resid, y, reg_terms, Cargs, θ₀)
        # ==================================================
        # CASE 1: sequential EKF for grouped observations
        # ==================================================
    
        if ny > 1
        ekf_update_sequential_diagR2!(μ,Σ,μ̄, Ω̄, C̄,resid,Σₑ,ws;joseph = false)
        clamp_partials!(μ, startcol, p_threshold)
        return nothing
    end

    # ==================================================
    # CASE 2: scalar fallback (ny == 1)
    # ==================================================

    tmp = similar(μ)
    mul!(tmp, Ω̄, view(C̄,1,:))
    s = dot(view(C̄,1,:), tmp) + Σₑ[1]

    # K = Ω̄ * C̄' / s
    @inbounds for i in 1:n
        K[i,1] = zero(eltype(K))
        for k in 1:n
            K[i,1] += Ω̄[i,k] * C̄[1,k]
        end
        K[i,1] /= s
    end

    # μ = μ̄ + K * resid
    @inbounds for i in 1:n
        μ[i] = μ̄[i] + K[i,1] * resid[1]
    end

    clamp_partials!(μ, startcol, p_threshold)

    # Joseph covariance update
    @inbounds for i in 1:n, j in 1:n
        tmp_n_n[i,j] = I_n[i,j] - K[i,1] * C̄[1,j]
    end

    mul!(tmp_n_n2, tmp_n_n, Ω̄)
    mul!(Σ, tmp_n_n2, tmp_n_n')

    @inbounds for i in 1:n, j in 1:n
        Σ[i,j] += K[i,1] * Σₑ[1] * K[j,1]
    end

    @inbounds for j in 1:n, i in j+1:n
        Σ[i,j] = Σ[j,i]
    end

    return nothing
    
    end
end



"""
Sequential EKF update for diagonal measurement noise R = Diagonal(r).

This is *exactly equivalent* (up to floating point order) to the batch EKF update
when:
- you use the same fixed Jacobian C̄ computed at μ̄
- measurement noises are independent (R diagonal)
- you update using the same linearized model

Arguments:
- μ, Σ     : updated mean/cov (written in-place)
- μ̄, Ω̄    : predicted mean/cov
- C̄        : ny × n Jacobian at μ̄
- resid     : ny residuals y - h(μ̄) (computed with same μ̄)
- Rdiag     : vector length ny with diagonal entries of R
- ws        : workspace with buffers (see below)
"""

function ekf_update_sequential_diagR2!(
    μ,
    Σ,
    μ̄,
    Ω̄,
    C̄,
    resid,     # resid[j] = y[j] - yhat[j] evaluated at μ̄ (fixed!)
    Rdiag,
    ws;
    joseph::Bool = true
)

    n  = length(μ̄)
    ny = length(resid)

    v        = ws.v          # length n
    δμ       = ws.δμ         # length n  (NEW buffer in workspace)
    tmp_n_n  = ws.tmp_n_n
    tmp_n_n2 = ws.tmp_n_n2
    I_n      = ws.I_n

    copyto!(μ, μ̄)
    copyto!(Σ, Ω̄)
    fill!(δμ, zero(eltype(μ)))


    #@show size(ws.C̄)
    #@show length(ws.reg_terms)
    #@show size(ws.Jg)
    #@show length(Cargs[1])
    #@show length(activeLags_ma)

    @inbounds for j in 1:ny #j=1

        rj = Rdiag[j]

        # --------------------------------------------------
        # innovation: ν_j = resid[j] - c_j'*(μ-μ̄)
        # --------------------------------------------------
        cjδ = zero(eltype(μ))
        @simd for k in 1:n
            cjδ += C̄[j,k] * δμ[k]
        end
        
        ν = resid[j] - cjδ

        # --------------------------------------------------
        # v = Σ * c_j
        # --------------------------------------------------
        for i in 1:n
            s = zero(eltype(Σ))
            @simd for k in 1:n
                s += Σ[i,k] * C̄[j,k]
            end
            v[i] = s
        end

        # s = rj + c_j' v
        s = rj
        @simd for k in 1:n
            s += C̄[j,k] * v[k]
        end
        invs = one(s) / s

        # K = v / s  (implicitly)
        α = ν * invs

        # mean update: μ += K*ν, and keep δμ updated too
        @simd for i in 1:n
            Δ = v[i] * α
            μ[i]  += Δ
            δμ[i] += Δ
        end

        # covariance update
        if joseph
            # tmp = I − K c_j'
            for i in 1:n
                ki = v[i] * invs
                @simd for k in 1:n
                    tmp_n_n[i,k] = I_n[i,k] - ki * C̄[j,k]
                end
            end

            mul!(tmp_n_n2, tmp_n_n, Σ)
            mul!(Σ, tmp_n_n2, tmp_n_n')

            # + K r K'  with K = v/s
            β = rj * invs * invs
            for a in 1:n
                va = v[a]
                @simd for b in a:n
                    Σab = Σ[a,b] + β * va * v[b]
                    Σ[a,b] = Σab
                    Σ[b,a] = Σab
                end
            end
        else
            # Σ -= (v v') / s
            β = invs
            for a in 1:n
                va = v[a]
                @simd for b in a:n
                    Σab = Σ[a,b] - β * va * v[b]
                    Σ[a,b] = Σab
                    Σ[b,a] = Σab
                end
            end
        end
    end

    return nothing
end

function BackwardSim!(
    out_x, x_next, μ_filt, Σ_filt,
    μ_pred_next, Σ_pred_next, A,
    J_buf, tmp_vec, tmp_mat, tmp_mat2;
    static_intercept::Bool = false
)

    # Predicted covariance
    Σp = Matrix(Σ_pred_next)

    if !static_intercept
        @inbounds for i in axes(Σp, 1)
            Σp[i, i] += 1e-12
        end
    end

    Fp = cholesky!(Hermitian(Σp))

    # Backward gain
    mul!(tmp_mat2, Σ_filt, A')
    ldiv!(tmp_mat, Fp, tmp_mat2')
    J_buf .= tmp_mat'

    # Backward mean
    @. tmp_vec = x_next - μ_pred_next
    mul!(out_x, J_buf, tmp_vec)
    @. out_x += μ_filt

    # Backward covariance
    mul!(tmp_mat2, J_buf, Σ_pred_next)
    mul!(tmp_mat, tmp_mat2, J_buf')
    @. tmp_mat = Σ_filt - tmp_mat

    if static_intercept

        # Exact deterministic intercept transition
        out_x[1] = x_next[1]

        # Sample only the stochastic coefficient components
        idx = 2:length(out_x)

        if !isempty(idx)
            Psub = Matrix(Symmetric(
                view(tmp_mat, idx, idx)
            ))

            F = eigen(Symmetric(Psub))

            tol = 100 * eps(Float64) *
                  max(opnorm(Σ_filt), opnorm(Σ_pred_next), eps())

            minimum(F.values) >= -tol ||
                error("Invalid backward covariance for static intercept.")

            vals = max.(F.values, 0.0)

            out_x[idx] .+= F.vectors *
                (sqrt.(vals) .* randn(length(idx)))
        end

    else

        # Existing backward sampling
        try
            Fback = cholesky!(Hermitian(tmp_mat))
            randn!(tmp_vec)
            mul!(tmp_vec, Fback.L, tmp_vec)
            @. out_x += tmp_vec

        catch err
            if err isa LinearAlgebra.PosDefException
                copyto!(out_x, x_next)
            else
                rethrow()
            end
        end

    end

    return out_x
end

function BackwardSim_ref!(
    out_x,
    x_next,
    μ_filt, Σ_filt,
    μ_pred_next,
    Σ_pred_next,
    A,                     # non-identity transition
    J_buf, tmp_vec, tmp_mat, tmp_mat2
)
    # --------------------------------------------------
    # Cholesky of predicted covariance Σ_pred_next
    # --------------------------------------------------
    Σp = Matrix(Σ_pred_next)
    @inbounds for i in 1:size(Σp,1)
        Σp[i,i] += 1e-12
    end
    
    Fp = cholesky!(Hermitian(Σp))

    # --------------------------------------------------
    # RTS / simulation smoother gain:
    # J = Σ_filt * A' * inv(Σ_pred_next)
    # --------------------------------------------------
    mul!(tmp_mat2, Σ_filt, A')      # tmp_mat2 = Σ_filt * A'
    ldiv!(tmp_mat, Fp, tmp_mat2')   # tmp_mat  = Σ_pred_next \ (Σ_filt*A')'
    J_buf .= tmp_mat'               # J = Σ_filt * A' / Σ_pred_next

    # --------------------------------------------------
    # Backward mean:
    # μ_back = μ_filt + J*(x_next - μ_pred_next)
    # --------------------------------------------------
    @. tmp_vec = x_next - μ_pred_next
    mul!(out_x, J_buf, tmp_vec)
    @. out_x += μ_filt

    # --------------------------------------------------
    # Backward covariance:
    # Σ_back = Σ_filt - J*Σ_pred_next*J'
    # --------------------------------------------------
    mul!(tmp_mat2, J_buf, Σ_pred_next)
    mul!(tmp_mat, tmp_mat2, J_buf')
    @. tmp_mat = Σ_filt - tmp_mat

    #@inbounds for i in 1:size(tmp_mat,1)
        #tmp_mat[i,i] += 1e-12
    #end

    # --------------------------------------------------
    # Draw sample
    # --------------------------------------------------
    # V1
    #Fback = cholesky!(Hermitian(tmp_mat))
    #randn!(tmp_vec)
    #mul!(tmp_vec, Fback.L, tmp_vec)
    #@. out_x += tmp_vec
    #V2
    try
        Fback = cholesky!(Hermitian(tmp_mat))
        randn!(tmp_vec)
        mul!(tmp_vec, Fback.L, tmp_vec)
        @. out_x += tmp_vec
    catch err
        if err isa LinearAlgebra.PosDefException
        copyto!(out_x, x_next)
    else
        rethrow()
    end
end

    return out_x
end



function FFBSx_sarma(
    U, y_g, A, B, Cargs, Σₑ, Σₙ, μ₀, Σ₀, max_iterations,
    α_ukf, β_ukf, κ_ukf, ws_ar, ws_ma, ws_sarma, kl_ar, kl_ma;
    resid_check::Bool = true,
    mode::Symbol = :iekf,
    startcol::Int,
    INTERCEPT::Bool = true,
    ar_cols::UnitRange{Int},
    ma_cols::UnitRange{Int},
    nar_inter::Int,
    cache_ar::SARMARegCache,
    cache_ma::SARMARegCache,
    ztrans::AbstractString,
    clipped_partials::Bool,
    p_threshold::Float64,
    intercept_dynamics::Union{Symbol,Nothing}
)
   # unpack what you use inside
    #(; cache_ar, l, intercept_dynamics,  ztrans) = modelSettings
    #Σₑ=σₑ .^2
    #Σₑ=Σₑ_g 
    
    T = size(y_g, 1)
    n = length(μ₀)
    ny = length(y_g[1])
    q = size(U, 2)

    #@show typeof(Cargs)
    #@show length(Cargs)
    #@show typeof(Cargs[1])

    staticA      = ndims(A) != 3
    staticΣₙ     = !(ndims(Σₙ) == 3 || eltype(Σₙ) <: PDMat)
    staticCargs  = !(Cargs isa Vector)

    # UT weights (unchanged)
    use_sigma = mode in (:iukf, :iukfl, :iplf, :diplf)
    if use_sigma
        λ  = α_ukf^2 * (n + κ_ukf) - n
        ωₘ = [λ/(n + λ); ones(2*n)/(2*(n + λ))]
        ωₛ = [λ/(n + λ) + (1 - α_ukf^2 + β_ukf); ωₘ[2:end]]
        γ  = sqrt(n + λ)
    else
        ωₘ = ωₛ = nothing
        γ  = 0.0
    end

    μ = copy(μ₀)
    Σ = Matrix(Σ₀)

    μ̄_buf = similar(μ)
    Ω̄_buf = similar(Σ)
    tmp_n_n = similar(Σ)

    μ_upd = similar(μ)
    Σ_upd = similar(Σ)

    #Σₑ_g  = group_vector(Σₑ, l)
    Σₙ_buf = similar(Σ)

    μ_filter = zeros(T, n)
    Σ_filter = zeros(n, n, T)
    μ_pred   = zeros(T, n)
    Σ_pred   = zeros(n, n, T)

    #Σₑt = Diagonal(zeros(ny))
    At   = A

    KG_buf   = zeros(n, n)
    tmp_vec  = zeros(n)
    tmp_mat  = zeros(n,n)
    tmp_mat2 = zeros(n, n)

    #  0.025405 seconds (1.86 k allocations: 1.209 MiB)
     @views @inbounds for t in 1:T #t=1

        #At      = staticA ? A : view(A, :, :, t)
        Cargs_t = staticCargs ? Cargs : Cargs[t]

        if intercept_dynamics === :ll && INTERCEPT
            Σₙ_base = staticΣₙ ? Σₙ : Σₙ[t]
            fill!(Σₙ_buf, 0.0)
            Σₙ_buf[2:end, 2:end] .= Σₙ_base
            Σₙt = Σₙ_buf
        else
            Σₙt = staticΣₙ ? Σₙ : Σₙ[t]
        end

        u = (q == 1) ? U[t] : view(U, t, :)
        y = y_g[t]

        # predict
        mul!(μ̄_buf, At, μ)
        μ̄_buf .+= B * u

        mul!(tmp_n_n, At, Σ)
        mul!(Ω̄_buf, tmp_n_n, At')
        Ω̄_buf .+= Σₙt

        # update (RESTORE THIS)

        kalmanfilter_update_sarma!(
            μ_upd, Σ_upd,
            μ̄_buf, Ω̄_buf,
            u, y, At, B,
            Cargs_t,
            Σₑ[t],
            #Σₑt, 
            γ, ωₘ, ωₛ,
            max_iterations,
            resid_check,
            Val(mode),
            ws_ar, ws_ma, ws_sarma;
            cache_ar    = cache_ar,
            cache_ma    = cache_ma,
            ztrans   = ztrans,
            clipped_partials = clipped_partials,
            INTERCEPT   = INTERCEPT,
            p_threshold = p_threshold,
            startcol    = startcol,
            ar_cols =  ar_cols,
            ma_cols =  ma_cols,
            nar_inter = nar_inter,
            kl_ar = kl_ar,
            kl_ma = kl_ma
        )

        # swap
        μ, μ_upd = μ_upd, μ
        Σ, Σ_upd = Σ_upd, Σ

         #μ =  μ_filter[5, :]
         #Σ =   Σ_filter[:, :, 5] 
        
        μ_filter[t, :]    .= μ
        Σ_filter[:, :, t] .= Σ
        μ_pred[t, :]      .= μ̄_buf
        Σ_pred[:, :, t]   .= Ω̄_buf
    end

    # ---- backward sampling ----
    X = zeros(T, n)

    @views begin
        
        copyto!(tmp_mat, Σ_filter[:, :, T])

        @inbounds for i in 1:n
            tmp_mat[i, i] += 1e-12
        end

        Htmp = Hermitian(tmp_mat)   # create once OUTSIDE
        FT = cholesky!(Htmp)

        randn!(tmp_vec)
        mul!(tmp_vec, FT.L, tmp_vec)

        copyto!(view(X, T, :), view(μ_filter, T, :))
        
        @inbounds for i in 1:n
            X[T, i] += tmp_vec[i]
        end
    end

    #At_next = ndims(A) == 3 ? @view(A[:, :, t+1]) : A
   @inbounds for t = (T-1):-1:1 #t=1

        xt      = @view X[t, :]
        xnext   = @view X[t+1, :]
        μfilt   = @view μ_filter[t, :]
        Σfilt   = @view Σ_filter[:, :, t]
        μpred   = @view μ_pred[t+1, :]
        Σpred   = @view Σ_pred[:, :, t+1]

        BackwardSim!(
            xt,
            xnext,
            μfilt,
            Σfilt,
            μpred,
            Σpred,
            A,
            KG_buf, tmp_vec, tmp_mat, tmp_mat2
        )
    end
   
    x0 = zeros(n)
    BackwardSim!(
        x0,
        view(X, 1, :),
        μ₀,
        Σ₀,
        view(μ_pred, 1, :),
        view(Σ_pred, :, :, 1),
        A, 
        KG_buf, tmp_vec, tmp_mat, tmp_mat2
    )

    return [x0'; X]
end

#μ=μ_upd
#Σ= Σ_upd
#μ̄ =μ̄_buf
#Ω̄=Ω̄_buf
#u, y, At, B,
# Cargs=Cargs_t
#Σₑ=Σₑ_g[t], γ, ωₘ, ωₛ,
#max_iterations=1,resid_check=false,
#Val(mode),        # ← mode here
#ws;
#clipped_partials = clipped_partials,
#INTERCEPT = INTERCEPT,
#p_threshold = p_threshold

function kalmanfilter_update_sarma!(
    μ::V,
    Σ::M,
    μ̄::V,
    Ω̄::M,
    u,
    y::V,
    A,
    B,
    Cargs,
    Σₑ::AbstractVector,
    γ::Real,
    ωₘ::Union{Nothing,AbstractVector},
    ωₛ::Union{Nothing,AbstractVector},
    max_iterations::Int,
    resid_check::Bool,
    ::Val{MODE},
    ws_ar::IEKFWorkspace,
    ws_ma::IEKFWorkspace,
    ws_sarma::IEKFWorkspace,;
    cache_ar::SARMARegCache,
    cache_ma::SARMARegCache,
    ztrans::AbstractString="partials",
    clipped_partials::Bool=false,
    INTERCEPT::Bool=false,
    p_threshold::Float64=Inf,
    startcol::Int,
    ar_cols,
    ma_cols,
    nar_inter,
    kl_ar::Int,
    kl_ma::Int
) where {MODE,V<:StridedVector,M<:StridedMatrix}

    n  = length(μ̄)
    ny = length(y)

    C̄ = zeros(ny, n)

    # -------- AR workspace --------
    C_ar   = ws_ar.C̄
    reg_ar = ws_ar.reg_terms
    Jg_ar  = ws_ar.Jg

    # -------- MA workspace --------
    C_ma   = ws_ma.C̄
    reg_ma = ws_ma.reg_terms
    Jg_ma  = ws_ma.Jg
    # -------- combined buffers --------
        resid = ws_ar.resid
        K     = zeros(eltype(μ), n, ny)
        tmp_ny_n = Matrix{Float64}(undef, ny, n)
        tmp_n_ny = Matrix{Float64}(undef, n, ny)
        tmp_n_n  = Matrix{Float64}(undef, n, n)
        tmp_n_n2 = Matrix{Float64}(undef, n, n)
        S        = Matrix{Float64}(undef, ny, ny)
        Ubuf     = Matrix{Float64}(undef, ny, ny)
        I_n      = Matrix{Float64}(LinearAlgebra.I, n, n)

    @views begin
        # --------------------------------------------------
        # compute regression terms ψ(θ)
        # --------------------------------------------------
        θ₀ = INTERCEPT ? μ̄[1] : zero(eltype(μ̄))
        θ_ar = view(μ̄, ar_cols)
        θ_ma = view(μ̄, ma_cols)
        MultiSARMAtoReg_cached!(reg_ar,θ_ar,cache_ar;ztrans = ztrans,negative_signs = true)
        MultiSARMAtoReg_cached!(reg_ma,θ_ma,cache_ma;ztrans = ztrans,negative_signs = false)
        # --------------------------------------------------
        # Jacobian
        # --------------------------------------------------
        θ_ar_input = INTERCEPT ? [θ₀; θ_ar] : θ_ar
        jacobian_C_fast!(C_ar,reg_ar,Jg_ar,θ_ar_input,[view(cargsj, 1:kl_ar) for cargsj in Cargs],cache_ar,INTERCEPT = INTERCEPT,ztrans = ztrans,startcol=  startcol,negative_signs = true)
        jacobian_C_fast!(C_ma,reg_ma,Jg_ma,θ_ma,[view(cargsj, kl_ar+1:kl_ar+kl_ma) for cargsj in Cargs],cache_ma,INTERCEPT = false,ztrans = ztrans,startcol=  startcol,negative_signs = false)
        fill!(C̄, 0.0)
        @views C̄[:, 1:nar_inter] .= C_ar
        @views C̄[:, ma_cols] .= C_ma
        # --------------------------------------------------
        # residuals: y − h(μ̄)
        # --------------------------------------------------
        compute_resid_sarma!(resid, y, reg_ar, reg_ma, Cargs, θ₀,kl_ar,kl_ma)
        # ==================================================
        # CASE 1: sequential EKF for grouped observations
        # ==================================================
    if ny > 1
        ekf_update_sequential_diagR2!(μ,Σ,μ̄,Ω̄,C̄,resid,Σₑ,ws_sarma;joseph = false)
        clamp_partials!(μ, startcol, p_threshold)
    return nothing
end

# ==================================================
# CASE 2: scalar fallback (ny == 1)
# ==================================================

tmp = similar(μ)
mul!(tmp, Ω̄, view(C̄,1,:))
s = dot(view(C̄,1,:), tmp) + Σₑ[1]

# K = Ω̄ * C̄' / s
@inbounds for i in 1:n
    K[i,1] = zero(eltype(K))
    for k in 1:n
        K[i,1] += Ω̄[i,k] * C̄[1,k]
    end
    K[i,1] /= s
end

# μ = μ̄ + K * resid
@inbounds for i in 1:n
    μ[i] = μ̄[i] + K[i,1] * resid[1]
end

clamp_partials!(μ, startcol, p_threshold)

# Joseph covariance update
@inbounds for i in 1:n, j in 1:n
    tmp_n_n[i,j] = I_n[i,j] - K[i,1] * C̄[1,j]
end

mul!(tmp_n_n2, tmp_n_n, Ω̄)
mul!(Σ, tmp_n_n2, tmp_n_n')

@inbounds for i in 1:n, j in 1:n
    Σ[i,j] += K[i,1] * Σₑ[1] * K[j,1]
end

@inbounds for j in 1:n, i in j+1:n
    Σ[i,j] = Σ[j,i]
end

return nothing
    
end
end

function observation_sarma_scalar(carg, θ₀, reg_ar, reg_ma,kl_ar,kl_ma)
    # pseudo-structure, adapt to your Cargs layout
    # e.g. carg may contain lagged y-part and lagged e-part
    return θ₀ + dot(carg[1:kl_ar], reg_ar) + dot(carg[kl_ar+1:kl_ar+kl_ma], reg_ma)
end

function compute_resid_sarma!(resid, y, reg_ar, reg_ma, Cargs, θ₀,kl_ar, kl_ma)
    @inbounds for j in eachindex(y)
        μhat = observation_sarma_scalar(Cargs[j], θ₀, reg_ar, reg_ma,kl_ar,kl_ma)
        resid[j] = y[j] - μhat
    end
    return nothing
end


##### GIbbs with seas mean 



# ============================================================
# IEKF workspace (UPDATED)
# - Keeps your old (S, K, Joseph) path
# - Adds extra buffers for the "ny-large" exact information-form path
# ============================================================

function GibbsSamplerTVSARMA_seas_mean(y_g, Y, priorSettings, modelSettings, algoSettings;
    save_filtering::Bool = false,ν_student::Float64 = 5.0)
    # ==================================================
    # Dimensions
    # ==================================================
    T = length(y_g)

    #intercept_dynamics = :ll   # or :rw
    #intercept_dynamics = INTERCEPT ? :ll : :none

    # ==================================================
    # Prior settings
    # ==================================================
    ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀, μ₀, Σ₀,
    σₑ, alpha_sigma, beta_sigma, alpha_sigma_hat,
    α_ukf, β_ukf, κ_ukf, x_mean, sd = priorSettings

    # ==================================================
    # Algorithm settings
    # ==================================================
    nBurn, nIter, INTERCEPT, resid_label,method_label, model_type,
    SAR_conditional, obs_var_type , state_var_type, ma_regressor_type,
    clipped_partials,p_threshold, presample_AR,presample_MA,scaling,
    FisherInfo,normalization,fixed_scaling,nCalibScale,freeze_iter,thin_factor  = algoSettings 

    if save_filtering && model_type != :SAR
        error("Filtering storage currently supported only for :SAR.")
    end

    # ==================================================
    # Model settings
    # ==================================================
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


    ############################################################
    # NEW: Optional deterministic mean seasonality
    ############################################################

    seasonal_mean = get(modelSettings, :seasonal_mean, false)
    period_mean   = get(modelSettings, :period_mean, 364)
    K_mean        = seasonal_mean ? get(modelSettings, :K_mean, 2) : 0
    σ₀_mean_fourier = get(modelSettings, :σ₀_mean_fourier, 0.1)

    @assert K_mean >= 0
    @assert period_mean > 0
    @assert σ₀_mean_fourier > 0
    @assert !seasonal_mean || model_type == :SAR

    ############################################################
    # END NEW
    ############################################################


    STATIC_INTERCEPT = INTERCEPT && intercept_dynamics === :static
    NO_LEVEL_INNOV = INTERCEPT && intercept_dynamics in (:ll, :static)
    nInnov = nLags - Int(NO_LEVEL_INNOV)

    if STATIC_INTERCEPT
        @assert scaling == :none "Static intercept with Fisher scaling not yet implemented."
        @assert model_type == :SAR "Static intercept currently supported only for SAR."
    end

    # ==================================================
    # Thinning
    # ==================================================
    #thin_factor = 1
    nPost = nIter - nBurn  # 13000 - 3000 = 10000
    nThin = div(nPost, thin_factor)  # 10000 / 10 = 700  
    thin_idx = 0

    # ==================================================
    # Intercept dynamics switch (NEW)
    # ==================================================
    # :rw -> old random-walk intercept
    # :ll -> new local linear trend (second difference)
    # set to :rw if you want the old behavior

    # Number of state components used by intercept
    nInterceptStates = INTERCEPT ? (intercept_dynamics === :ll ? 2 : 1) : 0

    # ==================================================
    # Derived dimensions
    # ==================================================
    T_all = T * nPerGroup

    # ==================================================
    # Seasonal measurement volatility
    # ==================================================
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

    ############################################################
    # Deterministic mean seasonality
    ############################################################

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

    # ==================================================
    # Initialize latent processes
    # ==================================================
    #δ = fill(0.0, nLags)

    # ==================================================
    # Log-χ² mixture approximation
    # ==================================================
    ω, m, v   = SetUpLogChi2Mixture(nMixComp, 1)
    mixLogχ²₁ = prepare_logchi2_mix10(ω, m, v)

    #mixLogχ²₁, m, v = SetUpLogChi2Mixture(nMixComp, 1) # Only 5 and 10 component supported
    #S = zeros(Int, T, nLags)
    postDist  = zeros(T, nMixComp)
   
    # ==================================================
    # Initial latent state values
    # ==================================================
    σₑ = reshape(σₑ, :, 1)

    # ==================================================
    # Student-t measurement noise initialisation
    # ==================================================
    if obs_var_type == :StudentT

        σ²_student, λ_student, σₑ =
            init_student_t_noise(σₑ, T_all)

        # Neutral initial local precisions
        λ_student .= 1.0

        # Conditional measurement standard deviations
        σₑ .= reshape(
            sqrt.(σ²_student ./ λ_student),
            :, 1
        )

    end

    μ  = fill(m₀, nLags)
    H = fill(m₀, T, nLags)
    H_prev = fill(m₀, T, nLags)

    Hpost  = zeros(T, nLags,  nThin)
    ξ      = ones(T, nLags)
    ϕpost  = zeros(nLags,  nThin)
    μpost  = zeros(nLags,  nThin)
    #intercept_true = zeros(nThin, T_all )
    
    ϕ = fill(ϕ₀, nLags)
    S  = zeros(Int, T, nLags)
    σ²ₙ = fill(updateσₙ ? 1.0 : 1.0, nLags) ## Measurement noise scaling
    
    #scale_post  = zeros(nLags,  nThin)

    if INTERCEPT && intercept_dynamics in (:ll, :static)
        # State ordering: [c_t, d_t, coefficients...]
        # No stochastic volatility on level c_t
        Hpost  = zeros(T, nLags-1,  nThin)
        ϕpost  = zeros(nLags-1,  nThin)
        μpost  = zeros(nLags-1,  nThin)

        μ  = fill(m₀, nLags-1)
        ϕ = fill(ϕ₀, nLags-1)
        H = fill(m₀, T, nLags-1)

        #if INTERCEPT
        #H[:,1] .= -10 + log(l)
        #end

        ξ  = ones(T, nLags-1)
        S  = zeros(Int, T, nLags-1)
        σ²ₙ = fill(updateσₙ ? 1.0 : 1.0, nLags-1)
    end

    H̃     = H .- m₀
    state = zeros(T + 1, nLags)

    # ==================================================
    # State transition matrix A (UPDATED)
    # ==================================================
    A = Matrix{Float64}(LinearAlgebra.I, nLags, nLags)

    if INTERCEPT
        if intercept_dynamics === :ll
            # local linear trend:
            # c_t = c_{t-1} + d_{t-1}
            # d_t = d_{t-1}
            A[1, 2] = 1.0
        end
        # :rw needs no change (identity already does it)
    end

    # ==================================================
    # Control input (unchanged)
    # ==================================================
    B = zeros(nLags)
    U = zeros(T, 1)

    # ==================================================
    # Storage for MCMC draws
    # ==================================================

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

    # ==================================================
    # Remaining code
    # ==================================================

    total_params = size(Z, 2)
    Cargs_raw = [Vector{Float64}(undef, total_params) for _ in 1:T_all] 
    σₑ² = similar(σₑ)
    Dᵩ = BandedMatrix(-1 => repeat([-ϕ[1]], T-1),0 => Ones(T))
  
    # ==================================================
    # Observation equation setup
    # ==================================================

    if model_type == :SMA

        σy = nothing
        σ0 = σₑ[1]

        ψ_mat      = Matrix{Float64}(undef, total_params, T)
        ψ_expanded = Matrix{Float64}(undef, total_params, T_all)

        residuals = fill(0.0, T_all)
        errors    = fill(0.0, T_all + p_max[2])

        #freeze_iter = 1000
        errors_med  = zeros(T_all + p_max[2], freeze_iter)
        errors_mx  = reshape(
            errors_med,
            T_all + p_max[2],
            1,
            freeze_iter
        )

        Z_fixed     = nothing


    elseif model_type == :SARMA

        σ0 = σₑ[1]
        σy = σₑ[1]^2

        ar_zcols = 1:length(activeLags_ar)
        ma_zcols = (length(activeLags_ar)+1):total_params

        Z_ar = copy(@view Z[:, ar_zcols])
        Z_ma = copy(@view Z[:, ma_zcols])

        #Z_ar = Z[:, 1:length(activeLags_ar)]
        #Z_ma = Z[:, length(activeLags_ar)+1:total_params]

        σy = var(@view Y[1:min(end, 30)])

        errors = fill(0.0, T_all + p_max[2])
        y_mx   = zeros(p_max[1], 1, nThin)

        ϕ_mat      = Matrix{Float64}(undef, length(activeLags_ar), T)
        ϕ_expanded = Matrix{Float64}(undef, length(activeLags_ar), T_all)

        ψ_mat      = Matrix{Float64}(undef, length(activeLags_ma), T)
        ψ_expanded = Matrix{Float64}(undef, length(activeLags_ma), T_all)

        nθ_ar = sum(p1)
        nθ_ma = sum(p2)

        ar_cols = startcol : (startcol + nθ_ar - 1)
        ma_cols = (startcol + nθ_ar) : (startcol + nθ_ar + nθ_ma - 1)

        freeze_iter = 1000
        errors_med = zeros(T_all + p_max[2], freeze_iter)
        errors_mx  = reshape(
            errors_med,
            T_all + p_max[2],
            1,
            freeze_iter
        )
        Z_fixed     = nothing


    elseif model_type == :SAR

        σ0 = σₑ[1]
        σy = Statistics.var(@view Y[1:min(end, 30)])
        y_mx      = zeros(p_max[1], 1, nThin)
        residuals = fill(0.0, T_all)
        ϕ_mat      = Matrix{Float64}(undef, total_params, T)
        ϕ_expanded = Matrix{Float64}(undef, total_params, T_all)


    else
        error("model_type must be :SAR, :SMA, or :SARMA")
    end


    ############################################################
    # Stochastic volatility buffers
    ############################################################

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

        ########################################################
        # Posterior storage
        ########################################################

        μ̃post   = zeros(T_sv, nThin)
        ϕ̃post   = zeros(T_sv, nThin)
        σ̄²ₙpost = zeros(T_sv, nThin)
        h̃post = zeros(T_sv, nThin)

        # Seasonal measurement volatility posterior
        γ_sv_post = zeros(Float64, 2*K_SV, nThin)
        h_sv_terminal_post = zeros(Float64, nThin)

        ########################################################
        # Original-scale and grouped standard deviations
        ########################################################

        σₑ_full = Vector{Float64}(undef, T_all)
        σₑ_g    = Vector{Float64}(undef, T_sv)

        ########################################################
        # Grouped SVDSP workspace
        ########################################################

        ws_svdsp = if obs_var_type == :SVDSP && nPerGroup > 1
            GroupedSVDSPWorkspace(T_all, T)
        else
            nothing
        end
    end

    # ==================================================
    # Static state variance
    # ==================================================

    static_var = zeros(nInnov)
    if state_var_type == :static
        static_var .= exp.(H[1, :])
    end

    # ==================================================
    # DSP buffers
    # ==================================================

    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)

    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)

    @show T
    @show length(zprev_buf)
    @show length(zcurr_buf)

    prop_sd_phi = fill(0.05, nInnov)
    acc_phi     = zeros(Int, nInnov)

    # ==================================================
    # AR / MA / ARMA buffers
    # ==================================================

    kl_ar = length(activeLags_ar)
    kl_ma = length(activeLags_ma)

    if model_type == :SAR

        intercept_true = zeros(nThin, T)

        pFit = sum(p1)

        p = p_max[1]

        maxlag = p
        kl     = length(activeLags_ar)

        ws_presample = build_presample_workspace(
            maxlag,
            activeLags_ar
        )

        group_map = build_group_map(p,nPerGroup)

        int_exp = zeros(Float64, p)
        x0_buf  = zeros(Float64, p)
        m0_buf  = zeros(Float64, p)

        ws = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl,
            pFit;
            T = Float64
        )


    elseif model_type == :SMA

        pFit = sum(p2)

        q         = p_max[2]
        maxlag_ma = maximum(activeLags_ma)
        kl        = length(activeLags_ma)

        ws_sma = build_SMA_workspace(q)

        # SMA does not use AR presample buffers
        int_exp = nothing
        x0_buf  = nothing
        m0_buf  = nothing

        ws = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl,
            pFit;
            T = Float64
        )


    elseif model_type == :SARMA

        #pFit = sum(p1)

        maxlag_ma = maximum(activeLags_ma)

        intercept_true = zeros(nThin, T)

        nma = length(ma_cols)

        if INTERCEPT
            nar_inter = length(ar_cols) + 1
            nar       = length(ar_cols)
        else
            nar       = length(ar_cols)
            nar_inter = nar
        end


        # --------------------------------------------------
        # AR buffers
        # --------------------------------------------------

        p     = p_max[1]
        kl_ar = length(activeLags_ar)

        ws_AR_presample = build_presample_workspace(
            p,
            activeLags_ar
        )

        group_map_ar = build_group_map(
            p,
            nPerGroup
        )

        int_exp = zeros(Float64, p)
        x0_buf  = zeros(Float64, p)
        m0_buf  = zeros(Float64, p)

        ws_ar = IEKFWorkspace(
            nar_inter,
            nPerGroup,
            kl_ar,
            nar;
            T = Float64
        )


        # --------------------------------------------------
        # MA buffers
        # --------------------------------------------------

        q     = p_max[2]
        kl_ma = length(activeLags_ma)

        ws_sma = build_SMA_workspace(q)

        ws_ma = IEKFWorkspace(
            nma,
            nPerGroup,
            kl_ma,
            nma;
            T = Float64
        )

        # --------------------------------------------------
        # Full SARMA workspace
        # --------------------------------------------------

        pFit = sum(p1) + sum(p2)
        ws_sarma = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl_ar + kl_ma,
            pFit;
            T = Float64
        )
    end


    # ==================================================
    # Common buffers
    # ==================================================

    cond_mean_post = zeros(Float64, T_all)
    cond_mean      = zeros(Float64, T_all)
    residuals      = zeros(Float64, T_all)

    group_map_T = build_group_map(T_all,nPerGroup)

    # ==================================================
    # Temporary AR transformation buffers
    # ==================================================

    maxp = maximum(p1)

    φtmp = zeros(Float64, maxp)
    Ptmp = zeros(Float64, maxp)
    ϕtmp = zeros(Float64, maxp, maxp)


    # ==================================================
    # Buffers for backward sampling
    # ==================================================

    KG_buf   = zeros(nLags, nLags)
    tmp_vec  = zeros(nLags)
    tmp_mat  = zeros(nLags, nLags)
    tmp_mat2 = zeros(nLags, nLags)

 
    if scaling == :full || scaling == :fulllocal ||scaling == :diag || scaling == :diaglocal || scaling == :full_global 
        
    # ==================================================
    # SCALING - now only for SAR!!!
    # ==================================================
    Svec = zeros(nLags, nLags, T) # Storage for scaling matrices


        println("Calibrating Scaling matrix the Gibbs run with no scaling")

        algoSettingsCalibrate = (;
            algoSettings...,
            scaling = :none,
            nIter = nCalibScale,
            nBurn = round(Int, 0.1 * nCalibScale),
            normalization = false,
            fixed_scaling = false,
            thin_factor = 1
        )

        priorSettings = (; priorSettings..., m₀ = m₀);


        modelSettingsCalibrate = (;
            modelSettings...,
            Cargs = deepcopy(Cargs),
            Z = copy(Z)
        )

        resCalibrate = GibbsSamplerTVSARMA_full(
            y_g, Y,
            priorSettings,
            modelSettingsCalibrate,
            algoSettingsCalibrate;
            save_filtering = false
        )

        θpost0 = resCalibrate[1]
        
        mu_hat = zeros(eltype(θpost0), nLags)

        ### Scaling based on all obs.
        if scaling == :full || scaling == :fulllocal

            for t in 1:T #t=1

                # --------------------------------------------------
                # Reference state at time t
                # --------------------------------------------------
                @views for j in eachindex(mu_hat)
                    mu_hat[j] = median(θpost0[t, j, :])
                end

                # --------------------------------------------------
                # Fisher information
                # --------------------------------------------------
                if scaling == :full

                # Group-adjusted Fisher scaling
                FI = Matrix(nPerGroup *
                 FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true)/T_all)

                else  # scaling == :fulllocal
                    FI = Matrix(
                             FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true))
                        
                end

                # --------------------------------------------------
                # Numerical regularization
                # --------------------------------------------------
                @inbounds for i in axes(FI, 1)
                    FI[i, i] += eps()
                end

                # --------------------------------------------------
                # Full inverse Fisher
                # --------------------------------------------------
                FIinv = try
                    inv(Symmetric(FI))
                catch
                    @warn "Using pseudoinverse for Fisher information at t=$t"
                    pinv(FI)
                end

                # --------------------------------------------------
                # Optional trace normalization
                # --------------------------------------------------
                scale = normalization ? tr(FIinv) / nLags : 1.0

                # --------------------------------------------------
                # Symmetric full Fisher square root
                # --------------------------------------------------
                Svec[:, :, t] .= sqrt(Symmetric(FIinv / scale))
            end

        ### Scaling based on diagonal contributions only based on grouped contribution
        elseif scaling == :diag || scaling == :diaglocal

            for t in 1:T

                @views for j in eachindex(mu_hat)
                    mu_hat[j] = median(θpost0[t, j, :])
                end

                if scaling == :diag
                    FI = Matrix(nPerGroup *
                            FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true) / T_all)
                else
                    FI = Matrix(FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true))
                end

                @inbounds for i in axes(FI, 1)
                    FI[i, i] += eps()
                end

                # Full inverse Fisher
                FIinv = inv(Symmetric(FI))

                # Remove common inverse-Fisher magnitude if requested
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
                error("Invalid scaling option. Choose :full, :diag,     
                    :fulllocal, diaglocal or :none.")
            end

        end

        end


        if model_type in (:SAR, :SMA)
            cache_use =
                model_type == :SAR ? cache_ar :
                model_type == :SMA ? cache_ma :
                error("Invalid model type")
        end


    ######
    #GIBBS LOOP
    ######

    local init_y

   for i in 1:nIter # i=1

    # ==================================================
    # Draw local level using FFBS
    # ==================================================
    
    Σₙ = state_var_type == :DSP ? LogVol2Covs(H) : Vol2Covs(static_var)

    if scaling != :none
        Σₙ = apply_fisher_scaling(Σₙ, Svec)
    end

    # seems pretty fast and small allocation

    # ==================================================
    # Precompute σₑ² in-place (NO allocation)
    # ==================================================
    @inbounds @. σₑ² = σₑ .* σₑ
   
    # ==================================================
    # Update the state
    # ==================================================

    Σₑ_g  = group_vector(σₑ², nPerGroup) #500-element Vector{Vector{Float64}}
    #500-element Vector{Vector{Vector{Float64}}}:

    ############################################################
    # Adjust observations for deterministic mean seasonality
    ############################################################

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

    if model_type == :SARMA

         state = FFBSx_sarma(
            U, y_g, A, B, Cargs, Σₑ_g, Σₙ, μ₀, Σ₀,
            iterations, α_ukf, β_ukf, κ_ukf, ws_ar, ws_ma, ws_sarma, kl_ar,kl_ma;
            resid_check = resid_label,
            mode = method_label,
            startcol = startcol,
            INTERCEPT = INTERCEPT,
            ar_cols = ar_cols,
            ma_cols = ma_cols,
            nar_inter = nar_inter,
            cache_ar = cache_ar,
            cache_ma = cache_ma,
            ztrans = ztrans,
            clipped_partials = clipped_partials,
            p_threshold = p_threshold,
            intercept_dynamics = intercept_dynamics
        )
        
    else

        ffbs_res = FFBSx(
            U, y_g_ffbs, A, B, Cargs, Σₑ_g, Σₙ, μ₀, Σ₀,
            iterations, α_ukf, β_ukf, κ_ukf, ws;
            resid_check = resid_label,
            mode = method_label,
            startcol = startcol,
            INTERCEPT = INTERCEPT,
            negative_signs = model_type == :SAR,
            cache = cache_use,
            ztrans = ztrans,
            clipped_partials = clipped_partials,
            p_threshold = p_threshold,
            intercept_dynamics = intercept_dynamics,
            scaled = false,
            return_filtering = save_filtering
        )

        if save_filtering
            state, μ_T, Σ_T = ffbs_res
        else
            state = ffbs_res
        end

        if STATIC_INTERCEPT
            @assert all(state[:, 1] .== state[end, 1])
        end
    end
        
    ### NEW

    # ==================================================
    # Store aligned posterior draws for EKF forecasting
    # BEFORE updating volatility processes
    # ==================================================

    if save_filtering &&
    i > nBurn &&
    ((i - nBurn) % thin_factor == 0)

        thin_idx += 1

        # Store deterministic mean seasonality
        if seasonal_mean
            α_mean_post[:, thin_idx] .= α_mean
        end

        # --------------------------------------------------
        # Sampled states
        # --------------------------------------------------

        θpost[:, :, thin_idx] .= state[2:end, :]

        # --------------------------------------------------
        # Terminal filtering moments
        # --------------------------------------------------

        μ_T_post[:, thin_idx] .= μ_T
        Σ_T_post[:, :, thin_idx] .= Σ_T

        # --------------------------------------------------
        # State innovation volatility
        # --------------------------------------------------

        Hpost[:, :, thin_idx] .= H

        ϕpost[:, thin_idx] .= ϕ
        μpost[:, thin_idx] .= μ

        if state_var_type == :static
            static_state_var[:, thin_idx] .= static_var
        end

        # --------------------------------------------------
        # Observation variance draws
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Observation-volatility parameters
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Presample observations used by the current FFBS
        # --------------------------------------------------

        if !SAR_conditional
            y_mx[:, :, thin_idx] .= init_y
        end
    end

    ### NEW
    
    # ==================================================
    # Update log-volatility evolution
    # ==================================================
    
    if INTERCEPT && intercept_dynamics in (:ll, :static)
        omega = diff(state[:, 2:end], dims=1)
    else
        omega = diff(state, dims=1)
    end

    @assert size(omega, 2) == nInnov

    # --------------------------------------------------
    # Standardize state innovations by Fisher scaling
    # omega_t <- S_t^{-1} omega_t
    # --------------------------------------------------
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

            update_dsp!(
                omega, S, H, H̃, ξ, ϕ, μ, σ²ₙ,
                ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
                mixLogχ²₁, m, v, postDist, Dᵩ;
                offset = eps(),
                updateσₙ = updateσₙ,
                α = α,
                β = β
            )

        else

            update_dsp_grouped!(
                omega, S, H, H̃, ξ, ϕ, μ, σ²ₙ,
                ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
                mixLogχ²₁, m, v, postDist, Dᵩ;
                g = nPerGroup,
                zprev_buf = zprev_buf,
                zcurr_buf = zcurr_buf,
                prop_sd_phi = prop_sd_phi,
                acc_phi = acc_phi,
                updateσₙ = updateσₙ,
                α = α,
                β = β,
                INTERCEPT = INTERCEPT
            )

        end

    else

        ### Var.
        alpha_state_hat = alpha_sigma + size(omega, 1) / 2
        static_var .= compute_noise_SARMA(
            alpha_state_hat,
            beta_sigma,
            omega
        )

    end

    # ============================================================
    # Infer errors / construct regressors
    # model_type ∈ (:SAR, :SMA, :SARMA)
    # ============================================================

    if model_type == :SARMA

        @inbounds Threads.@threads for t in 1:T
            row    = view(state, t+1, ar_cols)
            out_ar = view(ϕ_mat, :, t)

            MultiSARMAtoReg_cached!(
                out_ar,
                row,
                cache_ar;
                ztrans = ztrans,
                negative_signs = true
            )
        end

        expand_grouped_states_fast!(
            ϕ_expanded,
            ϕ_mat,
            nPerGroup,
            T_all
        )

        ϕ_sum = vec(sum(ϕ_expanded; dims=1))


        # --------------------------------------------------------
        # Expand MA coefficients
        # --------------------------------------------------------

        @inbounds Threads.@threads for t in 1:T
            row    = view(state, t+1, ma_cols)
            out_ma = view(ψ_mat, :, t)

            MultiSARMAtoReg_cached!(
                out_ma,
                row,
                cache_ma;
                ztrans = ztrans,
                negative_signs = false
            )
        end

        expand_grouped_states_fast!(
            ψ_expanded,
            ψ_mat,
            nPerGroup,
            T_all
        )

        # --------------------------------------------------------
        # AR presample stage
        # --------------------------------------------------------

        ma_sums = Vector{Float64}(undef, p_max[1])
        obs_ar  = Vector{Float64}(undef, p_max[1])

        @inbounds for t in 1:p_max[1]

            ma_sums[t] = dot(
                @view(Z_ma[t, :]),
                @view(ψ_expanded[:, t])
            )

            obs_ar[t] = Y[t] - ma_sums[t]
        end

        init_y, Z_ar = build_AR_init_opt_orig!(
            x0_buf,
            int_exp,
            m0_buf,
            group_map_ar,
            ws_AR_presample,
            obs_ar,
            state,
            ϕ_expanded,
            activeLags_ar,
            p1,
            s1,
            p_max,
            σₑ²,
            σy;
            INTERCEPT = INTERCEPT,
            cond_sma  = ma_sums[1],
            Z         = Z_ar,
            l         = nPerGroup
        )


        # --------------------------------------------------------
        # Learn MA regressors, then freeze
        # --------------------------------------------------------
        
        obs_ma = copy(Y)
        @inbounds for t in 1:T_all# t=1
            obs_ma[t] -= dot(@view(Z_ar[t, :]), @view(ϕ_expanded[:, t]))
        end

        if ma_regressor_type == :median_freeze

            # ------------------------------------------------------
            # Phase 1: ordinary/current-error MA reconstruction
            # ------------------------------------------------------
            if i <= freeze_iter

                errors_reg = build_MA_errors_banded(
                    errors,
                    obs_ma,
                    state,
                    ψ_expanded,
                    activeLags_ma,
                    p2,
                    s2,
                    p_max,
                    σₑ²,
                    σ0,
                    T_use,
                    nPerGroup;
                    ws_sma = ws_sma,
                    INTERCEPT = INTERCEPT,
                    ztrans = ztrans,
                    presample_mode = presample_MA,
                    use_σ0_for_presample = true
                )

                # Ordinary MA regressors based on current errors
                _, Z_ma, _ = SetupARReg_active(
                    errors_reg,
                    activeLags_ma
                )

                # Current reconstructed errors
                residuals .= errors_reg[maxlag_ma+1:end]

            # ------------------------------------------------------
            # Phase 2: Z_ma is already frozen at median-error design
            # ------------------------------------------------------
            else

                compute_conditional_mean!(
                    cond_mean,
                    Z_ma,
                    ψ_expanded,
                    state,
                    group_map_T;
                    INTERCEPT = INTERCEPT
                )

                compute_residuals!(
                    residuals,
                    obs_ma,
                    cond_mean
                )
            end


        elseif ma_regressor_type == :current

            # ------------------------------------------------------
            # Always use current reconstructed errors
            # ------------------------------------------------------

            errors_reg = build_MA_errors_banded(
                errors,
                obs_ma,
                state,
                ψ_expanded,
                activeLags_ma,
                p2,
                s2,
                p_max,
                σₑ²,
                σ0,
                T_use,
                nPerGroup;
                ws_sma = ws_sma,
                INTERCEPT = INTERCEPT,
                ztrans = ztrans,
                presample_mode = presample_MA,
                use_σ0_for_presample = true
            )

            _, Z_ma, _ = SetupARReg_active(
                errors_reg,
                activeLags_ma
            )

            residuals .= errors_reg[maxlag_ma+1:end]

        else

            error("ma_regressor_type must be :median_freeze or :current")

        end


        # ------------------------------------------------------
        # Recombine AR and MA design matrices
        # ------------------------------------------------------
        @views begin
            Z[:, ar_zcols] .= Z_ar
            Z[:, ma_zcols] .= Z_ma
        end

   elseif model_type == :SMA

    # ========================================================
    # SMA
    # ========================================================

    # --------------------------------------------------------
    # Expand MA coefficients
    # --------------------------------------------------------

    @inbounds Threads.@threads for t in 1:T
        row = view(state, t+1, startcol:stopcol)
        out = view(ψ_mat, :, t)

        MultiSARMAtoReg_cached!(
            out,
            row,
            cache_ma;
            ztrans = ztrans,
            negative_signs = false
        )
    end

    expand_grouped_states_fast!(
        ψ_expanded,
        ψ_mat,
        nPerGroup,
        T_all
    )


    # ========================================================
    # MA regressor construction
    # ========================================================

    if ma_regressor_type == :median_freeze

        # ----------------------------------------------------
        # Phase 1: ordinary/current-error algorithm
        # ----------------------------------------------------
        if i <= freeze_iter

            errors_reg = build_MA_errors_banded(
                errors,
                Y,
                state,
                ψ_expanded,
                activeLags_ma,
                p2,
                s2,
                p_max,
                σₑ²,
                σ0,
                T_use,
                nPerGroup;
                ws_sma = ws_sma,
                INTERCEPT = INTERCEPT,
                ztrans = ztrans,
                presample_mode = presample_MA,
                use_σ0_for_presample = true
            )

            # Ordinary MA regressors based on current errors
            _, Z, _ = SetupARReg_active(
                errors_reg,
                activeLags_ma
            )

            # Current reconstructed errors for variance update
            residuals .= errors_reg[maxlag_ma+1:end]


        # ----------------------------------------------------
        # Phase 2: Z is already frozen at median-error design
        # ----------------------------------------------------
        else

            compute_conditional_mean!(
                cond_mean,
                Z,
                ψ_expanded,
                state,
                group_map_T;
                INTERCEPT = INTERCEPT
            )

            compute_residuals!(
                residuals,
                Y,
                cond_mean
            )
        end


    elseif ma_regressor_type == :current

        # ----------------------------------------------------
        # Always use current reconstructed errors
        # ----------------------------------------------------

        errors_reg = build_MA_errors_banded(
            errors,
            Y,
            state,
            ψ_expanded,
            activeLags_ma,
            p2,
            s2,
            p_max,
            σₑ²,
            σ0,
            T_use,
            nPerGroup;
            ws_sma = ws_sma,
            INTERCEPT = INTERCEPT,
            ztrans = ztrans,
            presample_mode = presample_MA,
            use_σ0_for_presample = true
        )

        _, Z, _ = SetupARReg_active(
            errors_reg,
            activeLags_ma
        )

        residuals .= errors_reg[maxlag_ma+1:end]


    else

        error(
            "ma_regressor_type must be :median_freeze or :current"
        )

    end

    elseif model_type == :SAR

        # ========================================================
        # SAR
        # ========================================================

        # --------------------------------------------------------
        # Expand AR coefficients
        # --------------------------------------------------------

        @views @inbounds for t in 1:T
            row = state[t+1, startcol:stopcol]
            out = ϕ_mat[:, t]

            MultiSARMAtoReg_cached!(
                out,
                row,
                cache_ar;
                ztrans = ztrans,
                negative_signs = true
            )
        end

        expand_grouped_states_fast!(
            ϕ_expanded,
            ϕ_mat,
            nPerGroup,
            T_all
        )

        ϕ_sum = vec(sum(ϕ_expanded; dims=1))


        # --------------------------------------------------------
        # AR presample
        # --------------------------------------------------------

        if !SAR_conditional

            init_y, Z = build_AR_init_opt_orig!(
                x0_buf,
                int_exp,
                m0_buf,
                group_map,
                ws_presample,
                Y,
                state,
                ϕ_expanded,
                activeLags_ar,
                p1,
                s1,
                p_max,
                σₑ²,
                σy;
                INTERCEPT = INTERCEPT,
                cond_sma = nothing,
                Z = Z,
                l = nPerGroup,
                presample_method = presample_AR,
                fourier_c = seasonal_mean ? f_mean : nothing
            )
        end


        # --------------------------------------------------------
        # Conditional mean and residuals
        # --------------------------------------------------------

        compute_conditional_mean!(
            cond_mean,
            Z,
            ϕ_expanded,
            state,
            group_map_T;
            INTERCEPT = INTERCEPT
        )

        compute_residuals!(
            residuals,
            Y,
            cond_mean
        )

    else

        error("model_type must be :SAR, :SMA, or :SARMA")

    end

    # ============================================================
    # Store MA errors during adaptation and freeze median design
    # ============================================================

    if model_type in (:SMA, :SARMA) &&
        ma_regressor_type == :median_freeze &&
        i <= freeze_iter

            @views errors_med[:, i] .= errors_reg

            if i == freeze_iter

                med_error = vec(
                    median(
                        @view(errors_med[:, 1:freeze_iter]),
                        dims = 2
                    )
                )

                if model_type == :SMA

                    _, Z, _ = SetupARReg_active(
                        med_error,
                        activeLags_ma
                    )

                elseif model_type == :SARMA

                    _, Z_ma, _ = SetupARReg_active(
                        med_error,
                        activeLags_ma
                    )

                    # Put frozen MA design into combined SARMA Z
                    @views Z[:, ma_zcols] .= Z_ma

                end
            end
        end

    # ============================================================
    # Recompute Cargs
    # ============================================================

    if model_type == :SAR

        if !SAR_conditional
            @inbounds copyto!(
                Cargs[1][1],
                view(Z, 1, :)
            )
        end

    elseif model_type == :SMA || model_type == :SARMA
        build_Cargs_fast_threaded!(Cargs_raw,Z,T_all)
        Cargs = group_vector(Cargs_raw,nPerGroup)
    end

    ############################################################
    # Update deterministic mean seasonality
    ############################################################

    if seasonal_mean

        # Sample Fourier coefficients conditional on
        # current SAR states and measurement variance
        update_mean_seasonality!(
            α_mean,
            Y,
            cond_mean,
            F_mean,
            σₑ;
            prior_sd = σ₀_mean_fourier
        )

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

    # ==================================================
    # Update observation noise / SV
    # ==================================================

    if obs_var_type == :SV

        # 1. Update stochastic log-volatility
        h̄, ϕ̄v, μ̄v, σ̄²ₙ =
            UpdateErrorVolatility_Gaussian_grouped!(
                residuals,
                h̄, ϕ̄v, μ̄v, σ̄²ₙ,
                ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                mixLogχ²₁, m, v;
                g = nPerGroup,
                offsetSV = eps(),
                f_sv = seasonal_SV ? f_sv : nothing
            )

        if seasonal_SV

            # 2. Sample seasonal Fourier coefficients
            update_sv_seasonality!(
                γ_sv, residuals, h̄,
                F_sv, mixLogχ²₁, m, v;
                g = nPerGroup,
                prior_sd = σ₀_SV_fourier,
                offsetSV = eps()
            )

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
            expand_seasonal_sv_sd!(
                σₑ, h̄, f_sv, nPerGroup
            )

        else

            # Ordinary Gaussian SV — unchanged
            expand_gaussian_sv_sd!(
                σₑ, h̄, nPerGroup
            )

        end

    elseif obs_var_type == :SVDSP

            if nPerGroup > 1

                ####################################################
                # Grouped SVDSP
                ####################################################

                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v =
                    UpdateErrorVolatility_DSP_grouped(
                        residuals,
                        h̄, hstar, h̃, ξ̄, ϕ̄v, μ̄v,
                        ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                        mixLogχ²₁, postDistsv, m, v, Ssv,
                        σ0^2,
                        ws_svdsp;
                        g = nPerGroup,
                        σ̄²ₙ = 1.0,
                        offsetSV = eps(),
                        f_sv = seasonal_SV ? f_sv : nothing
                    )

                if seasonal_SV

                # Stochastic measurement log-variance, excluding hstar[1]
                h_sv = view(hstar, 2:length(hstar))

                # Sample seasonal Fourier coefficients
                update_sv_seasonality!(
                    γ_sv, residuals, h_sv,
                    F_sv, mixLogχ²₁, m, v;
                    g = nPerGroup,
                    prior_sd = σ₀_SV_fourier,
                    offsetSV = eps()
                )

                # Reconstruct deterministic seasonal log-variance
                compute_sv_seasonality!(f_sv, F_sv, γ_sv)

                # Reconstruct total measurement SD
                expand_seasonal_sv_sd!(
                    σₑ, h_sv, f_sv, nPerGroup
                )

            else

                # Ordinary SVDSP — unchanged
                @inbounds for b in 1:T
                    σₑ_g[b] = exp(hstar[b + 1] / 2)
                end

                expand_sigma_grouped!(
                    σₑ, σₑ_g, nPerGroup, T_all;
                    divide_by_sqrt_group = false
                )

            end
            else

                ####################################################
                # Original ungrouped SVDSP
                ####################################################

                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v =
                    UpdateErrorVolatility_DSP(
                        residuals,
                        h̄, hstar, h̃, ξ̄, ϕ̄v, μ̄v,
                        ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                        mixLogχ²₁, postDistsv, m, v, Ssv,
                        σ0^2;
                        σ̄²ₙ = 1.0,
                        offsetSV = eps()
                    )

                @inbounds for t in 1:T_all

                    σₑ[t] = exp(hstar[t + 1] / 2)

                end

            end

        elseif obs_var_type == :static

            σₑ = compute_noise_SARMA(
                alpha_sigma_hat,
                beta_sigma,
                residuals
            )

            σₑ = fill(σₑ, T_all, 1)

        elseif obs_var_type == :StudentT

        ######################################################
        # Student-t measurement noise
        ######################################################

        @assert length(residuals) == T_all

        σ²_student = update_student_t_noise!(
                σₑ,
                λ_student,
                residuals,
                σ²_student,
                ν_student,
                alpha_sigma,
                beta_sigma)
        else
            error("obs_var_type must be :SV, :SVDSP, " *":static or :StudentT")
        end

        # ==================================================
        # Store draws
        # ==================================================

        if !save_filtering && i > nBurn && ((i - nBurn) % thin_factor == 0)

            thin_idx += 1
            #idx = i - nBurn

            # Store deterministic mean seasonality
            if seasonal_mean
                α_mean_post[:, thin_idx] .= α_mean
            end

            θpost[:, :, thin_idx] .= state[2:end, :]
            Hpost[:, :, thin_idx] .= H
            
            # --------------------------------------------------
            # Observation variance draws
            # --------------------------------------------------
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

            #scale_post[:, thin_idx] .= σ²ₙ
            #cond_mean_post[:, thin_idx] .= cond_mean

            # --------------------------------------------------
            # Static state variance
            # --------------------------------------------------

            if state_var_type == :static
                static_state_var[:, thin_idx] .= static_var
            end

            # --------------------------------------------------
            # Observation-volatility parameters
            # --------------------------------------------------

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


            # --------------------------------------------------
            # Model-specific storage
            # --------------------------------------------------

            if model_type == :SARMA

                #errors_mx[:, :, thin_idx] .= residuals
                y_mx[:, :, thin_idx] .= init_y

            elseif model_type == :SAR

                if !SAR_conditional
                    y_mx[:, :, thin_idx] .= init_y
                end

                #intercept_true[thin_idx,:] = x_mean .* (1 .- ϕ_sum) + state[2:end, 1]
                #intercept_true[thin_idx,:] =x_mean .* (1 .- ϕ_sum) + sd .* state[2:end, 1]

                #elseif model_type == :SMA
                #    errors_mx[:, :, thin_idx] .= errors_reg

            end
        end

        end # end Gibbs

        # ==================================================
        # Return draws
        # ==================================================

        if model_type == :SARMA

            return θpost, Hpost, σₑpost, ϕpost, μpost, errors_mx, y_mx


        elseif model_type == :SMA

            return θpost, Hpost, σₑpost, ϕpost, μpost, errors_mx


    elseif model_type == :SAR

        if !SAR_conditional

            if obs_var_type in (:SV, :SVDSP)

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    μ̃post, ϕ̃post, h̃post, σ̄²ₙpost,
                    y_mx, static_state_var
                )

            else

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    y_mx, static_state_var, cond_mean_post
                )

            end

        else

            if obs_var_type in (:SV, :SVDSP)

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    μ̃post, ϕ̃post, h̃post, σ̄²ₙpost,
                    static_state_var, intercept_true
                )

            else

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost
                )

            end

        end

        # ==================================================
        # NEW: Student-t local precision posterior
        # ==================================================

        if obs_var_type == :StudentT
            res = (res..., λ_student_post)
        end

       # ==================================================
        # Terminal filtering moments
        # ==================================================

        res = save_filtering ? (res..., μ_T_post, Σ_T_post) : res

        ############################################################
        # Optional deterministic mean seasonality posterior
        ############################################################

        if seasonal_mean
            seasonal_mean_post = (
                α_post = α_mean_post,
                period = period_mean,
                K      = K_mean,
                T_all  = T_all
            )
            res = (res..., seasonal_mean_post)
        end

        # ==================================================
        # Optional seasonal volatility posterior
        # ==================================================
        if seasonal_SV
            seasonal_sv_post = (
                γ_post = γ_sv_post,
                h_terminal_post = h_sv_terminal_post,
                period = period_SV,
                K = K_SV,
                T_all = T_all
            )
            res = (res..., seasonal_sv_post)
        end
        return res
    else
        error(
            "No valid model type selected: model_type=$model_type. " *
            "Use :SAR, :SMA, or :SARMA."
        )
    end
    end
    
    

function GibbsSamplerTVSARMA_seas_mean_as_intercept(y_g, Y, priorSettings, modelSettings, algoSettings;
    save_filtering::Bool = false,ν_student::Float64 = 5.0)
    # ==================================================
    # Dimensions
    # ==================================================
    T = length(y_g)

    #intercept_dynamics = :ll   # or :rw
    #intercept_dynamics = INTERCEPT ? :ll : :none

    # ==================================================
    # Prior settings
    # ==================================================
    ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀, μ₀, Σ₀,
    σₑ, alpha_sigma, beta_sigma, alpha_sigma_hat,
    α_ukf, β_ukf, κ_ukf, x_mean, sd = priorSettings

    # ==================================================
    # Algorithm settings
    # ==================================================
    nBurn, nIter, INTERCEPT, resid_label,method_label, model_type,
    SAR_conditional, obs_var_type , state_var_type, ma_regressor_type,
    clipped_partials,p_threshold, presample_AR,presample_MA,scaling,
    FisherInfo,normalization,fixed_scaling,nCalibScale,freeze_iter,thin_factor  = algoSettings 

    if save_filtering && model_type != :SAR
        error("Filtering storage currently supported only for :SAR.")
    end

    # ==================================================
    # Model settings
    # ==================================================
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


    ############################################################
    # NEW: Optional deterministic mean seasonality
    ############################################################

    seasonal_mean = get(modelSettings, :seasonal_mean, false)
    period_mean   = get(modelSettings, :period_mean, 364)
    K_mean        = seasonal_mean ? get(modelSettings, :K_mean, 2) : 0
    σ₀_mean_fourier = get(modelSettings, :σ₀_mean_fourier, 0.1)

    @assert K_mean >= 0
    @assert period_mean > 0
    @assert σ₀_mean_fourier > 0
    @assert !seasonal_mean || model_type == :SAR

    ############################################################
    # END NEW
    ############################################################


    STATIC_INTERCEPT = INTERCEPT && intercept_dynamics === :static
    NO_LEVEL_INNOV = INTERCEPT && intercept_dynamics in (:ll, :static)
    nInnov = nLags - Int(NO_LEVEL_INNOV)

    if STATIC_INTERCEPT
        @assert scaling == :none "Static intercept with Fisher scaling not yet implemented."
        @assert model_type == :SAR "Static intercept currently supported only for SAR."
    end

    # ==================================================
    # Thinning
    # ==================================================
    #thin_factor = 1
    nPost = nIter - nBurn  # 13000 - 3000 = 10000
    nThin = div(nPost, thin_factor)  # 10000 / 10 = 700  
    thin_idx = 0

    # ==================================================
    # Intercept dynamics switch (NEW)
    # ==================================================
    # :rw -> old random-walk intercept
    # :ll -> new local linear trend (second difference)
    # set to :rw if you want the old behavior

    # Number of state components used by intercept
    nInterceptStates = INTERCEPT ? (intercept_dynamics === :ll ? 2 : 1) : 0

    # ==================================================
    # Derived dimensions
    # ==================================================
    T_all = T * nPerGroup

    # ==================================================
    # Seasonal measurement volatility
    # ==================================================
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

    ############################################################
    # Deterministic mean seasonality
    ############################################################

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

    # ==================================================
    # Initialize latent processes
    # ==================================================
    #δ = fill(0.0, nLags)

    # ==================================================
    # Log-χ² mixture approximation
    # ==================================================
    ω, m, v   = SetUpLogChi2Mixture(nMixComp, 1)
    mixLogχ²₁ = prepare_logchi2_mix10(ω, m, v)

    #mixLogχ²₁, m, v = SetUpLogChi2Mixture(nMixComp, 1) # Only 5 and 10 component supported
    #S = zeros(Int, T, nLags)
    postDist  = zeros(T, nMixComp)
   
    # ==================================================
    # Initial latent state values
    # ==================================================
    σₑ = reshape(σₑ, :, 1)

    # ==================================================
    # Student-t measurement noise initialisation
    # ==================================================
    if obs_var_type == :StudentT

        σ²_student, λ_student, σₑ =
            init_student_t_noise(σₑ, T_all)

        # Neutral initial local precisions
        λ_student .= 1.0

        # Conditional measurement standard deviations
        σₑ .= reshape(
            sqrt.(σ²_student ./ λ_student),
            :, 1
        )

    end

    μ  = fill(m₀, nLags)
    H = fill(m₀, T, nLags)
    H_prev = fill(m₀, T, nLags)

    Hpost  = zeros(T, nLags,  nThin)
    ξ      = ones(T, nLags)
    ϕpost  = zeros(nLags,  nThin)
    μpost  = zeros(nLags,  nThin)
    #intercept_true = zeros(nThin, T_all )
    
    ϕ = fill(ϕ₀, nLags)
    S  = zeros(Int, T, nLags)
    σ²ₙ = fill(updateσₙ ? 1.0 : 1.0, nLags) ## Measurement noise scaling
    
    #scale_post  = zeros(nLags,  nThin)

    if INTERCEPT && intercept_dynamics in (:ll, :static)
        # State ordering: [c_t, d_t, coefficients...]
        # No stochastic volatility on level c_t
        Hpost  = zeros(T, nLags-1,  nThin)
        ϕpost  = zeros(nLags-1,  nThin)
        μpost  = zeros(nLags-1,  nThin)

        μ  = fill(m₀, nLags-1)
        ϕ = fill(ϕ₀, nLags-1)
        H = fill(m₀, T, nLags-1)

        #if INTERCEPT
        #H[:,1] .= -10 + log(l)
        #end

        ξ  = ones(T, nLags-1)
        S  = zeros(Int, T, nLags-1)
        σ²ₙ = fill(updateσₙ ? 1.0 : 1.0, nLags-1)
    end

    H̃     = H .- m₀
    state = zeros(T + 1, nLags)

    # ==================================================
    # State transition matrix A (UPDATED)
    # ==================================================
    A = Matrix{Float64}(LinearAlgebra.I, nLags, nLags)

    if INTERCEPT
        if intercept_dynamics === :ll
            # local linear trend:
            # c_t = c_{t-1} + d_{t-1}
            # d_t = d_{t-1}
            A[1, 2] = 1.0
        end
        # :rw needs no change (identity already does it)
    end

    # ==================================================
    # Control input (unchanged)
    # ==================================================
    B = zeros(nLags)
    U = zeros(T, 1)

    # ==================================================
    # Storage for MCMC draws
    # ==================================================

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

    # ==================================================
    # Remaining code
    # ==================================================

    total_params = size(Z, 2)
    Cargs_raw = [Vector{Float64}(undef, total_params) for _ in 1:T_all] 
    σₑ² = similar(σₑ)
    Dᵩ = BandedMatrix(-1 => repeat([-ϕ[1]], T-1),0 => Ones(T))
  
    # ==================================================
    # Observation equation setup
    # ==================================================

    if model_type == :SMA

        σy = nothing
        σ0 = σₑ[1]

        ψ_mat      = Matrix{Float64}(undef, total_params, T)
        ψ_expanded = Matrix{Float64}(undef, total_params, T_all)

        residuals = fill(0.0, T_all)
        errors    = fill(0.0, T_all + p_max[2])

        #freeze_iter = 1000
        errors_med  = zeros(T_all + p_max[2], freeze_iter)
        errors_mx  = reshape(
            errors_med,
            T_all + p_max[2],
            1,
            freeze_iter
        )

        Z_fixed     = nothing


    elseif model_type == :SARMA

        σ0 = σₑ[1]
        σy = σₑ[1]^2

        ar_zcols = 1:length(activeLags_ar)
        ma_zcols = (length(activeLags_ar)+1):total_params

        Z_ar = copy(@view Z[:, ar_zcols])
        Z_ma = copy(@view Z[:, ma_zcols])

        #Z_ar = Z[:, 1:length(activeLags_ar)]
        #Z_ma = Z[:, length(activeLags_ar)+1:total_params]

        σy = var(@view Y[1:min(end, 30)])

        errors = fill(0.0, T_all + p_max[2])
        y_mx   = zeros(p_max[1], 1, nThin)

        ϕ_mat      = Matrix{Float64}(undef, length(activeLags_ar), T)
        ϕ_expanded = Matrix{Float64}(undef, length(activeLags_ar), T_all)

        ψ_mat      = Matrix{Float64}(undef, length(activeLags_ma), T)
        ψ_expanded = Matrix{Float64}(undef, length(activeLags_ma), T_all)

        nθ_ar = sum(p1)
        nθ_ma = sum(p2)

        ar_cols = startcol : (startcol + nθ_ar - 1)
        ma_cols = (startcol + nθ_ar) : (startcol + nθ_ar + nθ_ma - 1)

        freeze_iter = 1000
        errors_med = zeros(T_all + p_max[2], freeze_iter)
        errors_mx  = reshape(
            errors_med,
            T_all + p_max[2],
            1,
            freeze_iter
        )
        Z_fixed     = nothing


    elseif model_type == :SAR

        σ0 = σₑ[1]
        σy = Statistics.var(@view Y[1:min(end, 30)])
        y_mx      = zeros(p_max[1], 1, nThin)
        residuals = fill(0.0, T_all)
        ϕ_mat      = Matrix{Float64}(undef, total_params, T)
        ϕ_expanded = Matrix{Float64}(undef, total_params, T_all)


    else
        error("model_type must be :SAR, :SMA, or :SARMA")
    end


    ############################################################
    # Stochastic volatility buffers
    ############################################################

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

        ########################################################
        # Posterior storage
        ########################################################

        μ̃post   = zeros(T_sv, nThin)
        ϕ̃post   = zeros(T_sv, nThin)
        σ̄²ₙpost = zeros(T_sv, nThin)
        h̃post = zeros(T_sv, nThin)

        # Seasonal measurement volatility posterior
        γ_sv_post = zeros(Float64, 2*K_SV, nThin)
        h_sv_terminal_post = zeros(Float64, nThin)

        ########################################################
        # Original-scale and grouped standard deviations
        ########################################################

        σₑ_full = Vector{Float64}(undef, T_all)
        σₑ_g    = Vector{Float64}(undef, T_sv)

        ########################################################
        # Grouped SVDSP workspace
        ########################################################

        ws_svdsp = if obs_var_type == :SVDSP && nPerGroup > 1
            GroupedSVDSPWorkspace(T_all, T)
        else
            nothing
        end
    end

    # ==================================================
    # Static state variance
    # ==================================================

    static_var = zeros(nInnov)
    if state_var_type == :static
        static_var .= exp.(H[1, :])
    end

    # ==================================================
    # DSP buffers
    # ==================================================

    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)

    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)

    @show T
    @show length(zprev_buf)
    @show length(zcurr_buf)

    prop_sd_phi = fill(0.05, nInnov)
    acc_phi     = zeros(Int, nInnov)

    # ==================================================
    # AR / MA / ARMA buffers
    # ==================================================

    kl_ar = length(activeLags_ar)
    kl_ma = length(activeLags_ma)

    if model_type == :SAR

        intercept_true = zeros(nThin, T)

        pFit = sum(p1)

        p = p_max[1]

        maxlag = p
        kl     = length(activeLags_ar)

        ws_presample = build_presample_workspace(
            maxlag,
            activeLags_ar
        )

        group_map = build_group_map(p,nPerGroup)

        int_exp = zeros(Float64, p)
        x0_buf  = zeros(Float64, p)
        m0_buf  = zeros(Float64, p)

        ws = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl,
            pFit;
            T = Float64
        )


    elseif model_type == :SMA

        pFit = sum(p2)

        q         = p_max[2]
        maxlag_ma = maximum(activeLags_ma)
        kl        = length(activeLags_ma)

        ws_sma = build_SMA_workspace(q)

        # SMA does not use AR presample buffers
        int_exp = nothing
        x0_buf  = nothing
        m0_buf  = nothing

        ws = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl,
            pFit;
            T = Float64
        )


    elseif model_type == :SARMA

        #pFit = sum(p1)

        maxlag_ma = maximum(activeLags_ma)

        intercept_true = zeros(nThin, T)

        nma = length(ma_cols)

        if INTERCEPT
            nar_inter = length(ar_cols) + 1
            nar       = length(ar_cols)
        else
            nar       = length(ar_cols)
            nar_inter = nar
        end


        # --------------------------------------------------
        # AR buffers
        # --------------------------------------------------

        p     = p_max[1]
        kl_ar = length(activeLags_ar)

        ws_AR_presample = build_presample_workspace(
            p,
            activeLags_ar
        )

        group_map_ar = build_group_map(
            p,
            nPerGroup
        )

        int_exp = zeros(Float64, p)
        x0_buf  = zeros(Float64, p)
        m0_buf  = zeros(Float64, p)

        ws_ar = IEKFWorkspace(
            nar_inter,
            nPerGroup,
            kl_ar,
            nar;
            T = Float64
        )


        # --------------------------------------------------
        # MA buffers
        # --------------------------------------------------

        q     = p_max[2]
        kl_ma = length(activeLags_ma)

        ws_sma = build_SMA_workspace(q)

        ws_ma = IEKFWorkspace(
            nma,
            nPerGroup,
            kl_ma,
            nma;
            T = Float64
        )

        # --------------------------------------------------
        # Full SARMA workspace
        # --------------------------------------------------

        pFit = sum(p1) + sum(p2)
        ws_sarma = IEKFWorkspace(
            nLags,
            nPerGroup,
            kl_ar + kl_ma,
            pFit;
            T = Float64
        )
    end


    # ==================================================
    # Common buffers
    # ==================================================

    cond_mean_post = zeros(Float64, T_all)
    cond_mean      = zeros(Float64, T_all)
    residuals      = zeros(Float64, T_all)

    group_map_T = build_group_map(T_all,nPerGroup)

    # ==================================================
    # Temporary AR transformation buffers
    # ==================================================

    maxp = maximum(p1)

    φtmp = zeros(Float64, maxp)
    Ptmp = zeros(Float64, maxp)
    ϕtmp = zeros(Float64, maxp, maxp)


    # ==================================================
    # Buffers for backward sampling
    # ==================================================

    KG_buf   = zeros(nLags, nLags)
    tmp_vec  = zeros(nLags)
    tmp_mat  = zeros(nLags, nLags)
    tmp_mat2 = zeros(nLags, nLags)

 
    if scaling == :full || scaling == :fulllocal ||scaling == :diag || scaling == :diaglocal || scaling == :full_global 
        
    # ==================================================
    # SCALING - now only for SAR!!!
    # ==================================================
    Svec = zeros(nLags, nLags, T) # Storage for scaling matrices


        println("Calibrating Scaling matrix the Gibbs run with no scaling")

        algoSettingsCalibrate = (;
            algoSettings...,
            scaling = :none,
            nIter = nCalibScale,
            nBurn = round(Int, 0.1 * nCalibScale),
            normalization = false,
            fixed_scaling = false,
            thin_factor = 1
        )

        priorSettings = (; priorSettings..., m₀ = m₀);


        modelSettingsCalibrate = (;
            modelSettings...,
            Cargs = deepcopy(Cargs),
            Z = copy(Z)
        )

        resCalibrate = GibbsSamplerTVSARMA_full(
            y_g, Y,
            priorSettings,
            modelSettingsCalibrate,
            algoSettingsCalibrate;
            save_filtering = false
        )

        θpost0 = resCalibrate[1]
        
        mu_hat = zeros(eltype(θpost0), nLags)

        ### Scaling based on all obs.
        if scaling == :full || scaling == :fulllocal

            for t in 1:T #t=1

                # --------------------------------------------------
                # Reference state at time t
                # --------------------------------------------------
                @views for j in eachindex(mu_hat)
                    mu_hat[j] = median(θpost0[t, j, :])
                end

                # --------------------------------------------------
                # Fisher information
                # --------------------------------------------------
                if scaling == :full

                # Group-adjusted Fisher scaling
                FI = Matrix(nPerGroup *
                 FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true)/T_all)

                else  # scaling == :fulllocal
                    FI = Matrix(
                             FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true))
                        
                end

                # --------------------------------------------------
                # Numerical regularization
                # --------------------------------------------------
                @inbounds for i in axes(FI, 1)
                    FI[i, i] += eps()
                end

                # --------------------------------------------------
                # Full inverse Fisher
                # --------------------------------------------------
                FIinv = try
                    inv(Symmetric(FI))
                catch
                    @warn "Using pseudoinverse for Fisher information at t=$t"
                    pinv(FI)
                end

                # --------------------------------------------------
                # Optional trace normalization
                # --------------------------------------------------
                scale = normalization ? tr(FIinv) / nLags : 1.0

                # --------------------------------------------------
                # Symmetric full Fisher square root
                # --------------------------------------------------
                Svec[:, :, t] .= sqrt(Symmetric(FIinv / scale))
            end

        ### Scaling based on diagonal contributions only based on grouped contribution
        elseif scaling == :diag || scaling == :diaglocal

            for t in 1:T

                @views for j in eachindex(mu_hat)
                    mu_hat[j] = median(θpost0[t, j, :])
                end

                if scaling == :diag
                    FI = Matrix(nPerGroup *
                            FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true) / T_all)
                else
                    FI = Matrix(FisherInfo_full_global_gaussian(
                                mu_hat,
                                σₑ[1]^2,
                                Cargs,
                                cache_ar,
                                ws;
                                INTERCEPT = INTERCEPT,
                                startcol = startcol,
                                ztrans = ztrans,
                                negative_signs = true))
                end

                @inbounds for i in axes(FI, 1)
                    FI[i, i] += eps()
                end

                # Full inverse Fisher
                FIinv = inv(Symmetric(FI))

                # Remove common inverse-Fisher magnitude if requested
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
                error("Invalid scaling option. Choose :full, :diag,     
                    :fulllocal, diaglocal or :none.")
            end

        end

        end


        if model_type in (:SAR, :SMA)
            cache_use =
                model_type == :SAR ? cache_ar :
                model_type == :SMA ? cache_ma :
                error("Invalid model type")
        end


    ######
    #GIBBS LOOP
    ######

    local init_y

   for i in 1:nIter # i=1

    # ==================================================
    # Draw local level using FFBS
    # ==================================================
    
    Σₙ = state_var_type == :DSP ? LogVol2Covs(H) : Vol2Covs(static_var)

    if scaling != :none
        Σₙ = apply_fisher_scaling(Σₙ, Svec)
    end

    # seems pretty fast and small allocation

    # ==================================================
    # Precompute σₑ² in-place (NO allocation)
    # ==================================================
    @inbounds @. σₑ² = σₑ .* σₑ
   
    # ==================================================
    # Update the state
    # ==================================================

    Σₑ_g  = group_vector(σₑ², nPerGroup) #500-element Vector{Vector{Float64}}
    #500-element Vector{Vector{Vector{Float64}}}:

    ############################################################
    # Adjust observations for deterministic mean seasonality
    ############################################################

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

    if model_type == :SARMA

         state = FFBSx_sarma(
            U, y_g, A, B, Cargs, Σₑ_g, Σₙ, μ₀, Σ₀,
            iterations, α_ukf, β_ukf, κ_ukf, ws_ar, ws_ma, ws_sarma, kl_ar,kl_ma;
            resid_check = resid_label,
            mode = method_label,
            startcol = startcol,
            INTERCEPT = INTERCEPT,
            ar_cols = ar_cols,
            ma_cols = ma_cols,
            nar_inter = nar_inter,
            cache_ar = cache_ar,
            cache_ma = cache_ma,
            ztrans = ztrans,
            clipped_partials = clipped_partials,
            p_threshold = p_threshold,
            intercept_dynamics = intercept_dynamics
        )
        
    else

        ffbs_res = FFBSx(
            U, y_g_ffbs, A, B, Cargs, Σₑ_g, Σₙ, μ₀, Σ₀,
            iterations, α_ukf, β_ukf, κ_ukf, ws;
            resid_check = resid_label,
            mode = method_label,
            startcol = startcol,
            INTERCEPT = INTERCEPT,
            negative_signs = model_type == :SAR,
            cache = cache_use,
            ztrans = ztrans,
            clipped_partials = clipped_partials,
            p_threshold = p_threshold,
            intercept_dynamics = intercept_dynamics,
            scaled = false,
            return_filtering = save_filtering
        )

        if save_filtering
            state, μ_T, Σ_T = ffbs_res
        else
            state = ffbs_res
        end

        if STATIC_INTERCEPT
            @assert all(state[:, 1] .== state[end, 1])
        end
    end
        
    ### NEW

    # ==================================================
    # Store aligned posterior draws for EKF forecasting
    # BEFORE updating volatility processes
    # ==================================================

    if save_filtering &&
    i > nBurn &&
    ((i - nBurn) % thin_factor == 0)

        thin_idx += 1

        # Store deterministic mean seasonality
        if seasonal_mean
            α_mean_post[:, thin_idx] .= α_mean
        end

        # --------------------------------------------------
        # Sampled states
        # --------------------------------------------------

        θpost[:, :, thin_idx] .= state[2:end, :]

        # --------------------------------------------------
        # Terminal filtering moments
        # --------------------------------------------------

        μ_T_post[:, thin_idx] .= μ_T
        Σ_T_post[:, :, thin_idx] .= Σ_T

        # --------------------------------------------------
        # State innovation volatility
        # --------------------------------------------------

        Hpost[:, :, thin_idx] .= H

        ϕpost[:, thin_idx] .= ϕ
        μpost[:, thin_idx] .= μ

        if state_var_type == :static
            static_state_var[:, thin_idx] .= static_var
        end

        # --------------------------------------------------
        # Observation variance draws
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Observation-volatility parameters
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Presample observations used by the current FFBS
        # --------------------------------------------------

        if !SAR_conditional
            y_mx[:, :, thin_idx] .= init_y
        end
    end

    ### NEW
    
    # ==================================================
    # Update log-volatility evolution
    # ==================================================
    
    if INTERCEPT && intercept_dynamics in (:ll, :static)
        omega = diff(state[:, 2:end], dims=1)
    else
        omega = diff(state, dims=1)
    end

    @assert size(omega, 2) == nInnov

    # --------------------------------------------------
    # Standardize state innovations by Fisher scaling
    # omega_t <- S_t^{-1} omega_t
    # --------------------------------------------------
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

            update_dsp!(
                omega, S, H, H̃, ξ, ϕ, μ, σ²ₙ,
                ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
                mixLogχ²₁, m, v, postDist, Dᵩ;
                offset = eps(),
                updateσₙ = updateσₙ,
                α = α,
                β = β
            )

        else

            update_dsp_grouped!(
                omega, S, H, H̃, ξ, ϕ, μ, σ²ₙ,
                ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
                mixLogχ²₁, m, v, postDist, Dᵩ;
                g = nPerGroup,
                zprev_buf = zprev_buf,
                zcurr_buf = zcurr_buf,
                prop_sd_phi = prop_sd_phi,
                acc_phi = acc_phi,
                updateσₙ = updateσₙ,
                α = α,
                β = β,
                INTERCEPT = INTERCEPT
            )

        end

    else

        ### Var.
        alpha_state_hat = alpha_sigma + size(omega, 1) / 2
        static_var .= compute_noise_SARMA(
            alpha_state_hat,
            beta_sigma,
            omega
        )

    end

    # ============================================================
    # Infer errors / construct regressors
    # model_type ∈ (:SAR, :SMA, :SARMA)
    # ============================================================

    if model_type == :SARMA

        @inbounds Threads.@threads for t in 1:T
            row    = view(state, t+1, ar_cols)
            out_ar = view(ϕ_mat, :, t)

            MultiSARMAtoReg_cached!(
                out_ar,
                row,
                cache_ar;
                ztrans = ztrans,
                negative_signs = true
            )
        end

        expand_grouped_states_fast!(
            ϕ_expanded,
            ϕ_mat,
            nPerGroup,
            T_all
        )

        ϕ_sum = vec(sum(ϕ_expanded; dims=1))


        # --------------------------------------------------------
        # Expand MA coefficients
        # --------------------------------------------------------

        @inbounds Threads.@threads for t in 1:T
            row    = view(state, t+1, ma_cols)
            out_ma = view(ψ_mat, :, t)

            MultiSARMAtoReg_cached!(
                out_ma,
                row,
                cache_ma;
                ztrans = ztrans,
                negative_signs = false
            )
        end

        expand_grouped_states_fast!(
            ψ_expanded,
            ψ_mat,
            nPerGroup,
            T_all
        )

        # --------------------------------------------------------
        # AR presample stage
        # --------------------------------------------------------

        ma_sums = Vector{Float64}(undef, p_max[1])
        obs_ar  = Vector{Float64}(undef, p_max[1])

        @inbounds for t in 1:p_max[1]

            ma_sums[t] = dot(
                @view(Z_ma[t, :]),
                @view(ψ_expanded[:, t])
            )

            obs_ar[t] = Y[t] - ma_sums[t]
        end

        init_y, Z_ar = build_AR_init_opt_orig!(
            x0_buf,
            int_exp,
            m0_buf,
            group_map_ar,
            ws_AR_presample,
            obs_ar,
            state,
            ϕ_expanded,
            activeLags_ar,
            p1,
            s1,
            p_max,
            σₑ²,
            σy;
            INTERCEPT = INTERCEPT,
            cond_sma  = ma_sums[1],
            Z         = Z_ar,
            l         = nPerGroup
        )


        # --------------------------------------------------------
        # Learn MA regressors, then freeze
        # --------------------------------------------------------
        
        obs_ma = copy(Y)
        @inbounds for t in 1:T_all# t=1
            obs_ma[t] -= dot(@view(Z_ar[t, :]), @view(ϕ_expanded[:, t]))
        end

        if ma_regressor_type == :median_freeze

            # ------------------------------------------------------
            # Phase 1: ordinary/current-error MA reconstruction
            # ------------------------------------------------------
            if i <= freeze_iter

                errors_reg = build_MA_errors_banded(
                    errors,
                    obs_ma,
                    state,
                    ψ_expanded,
                    activeLags_ma,
                    p2,
                    s2,
                    p_max,
                    σₑ²,
                    σ0,
                    T_use,
                    nPerGroup;
                    ws_sma = ws_sma,
                    INTERCEPT = INTERCEPT,
                    ztrans = ztrans,
                    presample_mode = presample_MA,
                    use_σ0_for_presample = true
                )

                # Ordinary MA regressors based on current errors
                _, Z_ma, _ = SetupARReg_active(
                    errors_reg,
                    activeLags_ma
                )

                # Current reconstructed errors
                residuals .= errors_reg[maxlag_ma+1:end]

            # ------------------------------------------------------
            # Phase 2: Z_ma is already frozen at median-error design
            # ------------------------------------------------------
            else

                compute_conditional_mean!(
                    cond_mean,
                    Z_ma,
                    ψ_expanded,
                    state,
                    group_map_T;
                    INTERCEPT = INTERCEPT
                )

                compute_residuals!(
                    residuals,
                    obs_ma,
                    cond_mean
                )
            end


        elseif ma_regressor_type == :current

            # ------------------------------------------------------
            # Always use current reconstructed errors
            # ------------------------------------------------------

            errors_reg = build_MA_errors_banded(
                errors,
                obs_ma,
                state,
                ψ_expanded,
                activeLags_ma,
                p2,
                s2,
                p_max,
                σₑ²,
                σ0,
                T_use,
                nPerGroup;
                ws_sma = ws_sma,
                INTERCEPT = INTERCEPT,
                ztrans = ztrans,
                presample_mode = presample_MA,
                use_σ0_for_presample = true
            )

            _, Z_ma, _ = SetupARReg_active(
                errors_reg,
                activeLags_ma
            )

            residuals .= errors_reg[maxlag_ma+1:end]

        else

            error("ma_regressor_type must be :median_freeze or :current")

        end


        # ------------------------------------------------------
        # Recombine AR and MA design matrices
        # ------------------------------------------------------
        @views begin
            Z[:, ar_zcols] .= Z_ar
            Z[:, ma_zcols] .= Z_ma
        end

   elseif model_type == :SMA

    # ========================================================
    # SMA
    # ========================================================

    # --------------------------------------------------------
    # Expand MA coefficients
    # --------------------------------------------------------

    @inbounds Threads.@threads for t in 1:T
        row = view(state, t+1, startcol:stopcol)
        out = view(ψ_mat, :, t)

        MultiSARMAtoReg_cached!(
            out,
            row,
            cache_ma;
            ztrans = ztrans,
            negative_signs = false
        )
    end

    expand_grouped_states_fast!(
        ψ_expanded,
        ψ_mat,
        nPerGroup,
        T_all
    )


    # ========================================================
    # MA regressor construction
    # ========================================================

    if ma_regressor_type == :median_freeze

        # ----------------------------------------------------
        # Phase 1: ordinary/current-error algorithm
        # ----------------------------------------------------
        if i <= freeze_iter

            errors_reg = build_MA_errors_banded(
                errors,
                Y,
                state,
                ψ_expanded,
                activeLags_ma,
                p2,
                s2,
                p_max,
                σₑ²,
                σ0,
                T_use,
                nPerGroup;
                ws_sma = ws_sma,
                INTERCEPT = INTERCEPT,
                ztrans = ztrans,
                presample_mode = presample_MA,
                use_σ0_for_presample = true
            )

            # Ordinary MA regressors based on current errors
            _, Z, _ = SetupARReg_active(
                errors_reg,
                activeLags_ma
            )

            # Current reconstructed errors for variance update
            residuals .= errors_reg[maxlag_ma+1:end]


        # ----------------------------------------------------
        # Phase 2: Z is already frozen at median-error design
        # ----------------------------------------------------
        else

            compute_conditional_mean!(
                cond_mean,
                Z,
                ψ_expanded,
                state,
                group_map_T;
                INTERCEPT = INTERCEPT
            )

            compute_residuals!(
                residuals,
                Y,
                cond_mean
            )
        end


    elseif ma_regressor_type == :current

        # ----------------------------------------------------
        # Always use current reconstructed errors
        # ----------------------------------------------------

        errors_reg = build_MA_errors_banded(
            errors,
            Y,
            state,
            ψ_expanded,
            activeLags_ma,
            p2,
            s2,
            p_max,
            σₑ²,
            σ0,
            T_use,
            nPerGroup;
            ws_sma = ws_sma,
            INTERCEPT = INTERCEPT,
            ztrans = ztrans,
            presample_mode = presample_MA,
            use_σ0_for_presample = true
        )

        _, Z, _ = SetupARReg_active(
            errors_reg,
            activeLags_ma
        )

        residuals .= errors_reg[maxlag_ma+1:end]


    else

        error(
            "ma_regressor_type must be :median_freeze or :current"
        )

    end

    elseif model_type == :SAR

        # ========================================================
        # SAR
        # ========================================================

        # --------------------------------------------------------
        # Expand AR coefficients
        # --------------------------------------------------------

        @views @inbounds for t in 1:T
            row = state[t+1, startcol:stopcol]
            out = ϕ_mat[:, t]

            MultiSARMAtoReg_cached!(
                out,
                row,
                cache_ar;
                ztrans = ztrans,
                negative_signs = true
            )
        end

        expand_grouped_states_fast!(
            ϕ_expanded,
            ϕ_mat,
            nPerGroup,
            T_all
        )

        ϕ_sum = vec(sum(ϕ_expanded; dims=1))


        # --------------------------------------------------------
        # AR presample
        # --------------------------------------------------------

        if !SAR_conditional

            init_y, Z = build_AR_init_opt_orig!(
                x0_buf,
                int_exp,
                m0_buf,
                group_map,
                ws_presample,
                Y,
                state,
                ϕ_expanded,
                activeLags_ar,
                p1,
                s1,
                p_max,
                σₑ²,
                σy;
                INTERCEPT = INTERCEPT,
                cond_sma = nothing,
                Z = Z,
                l = nPerGroup,
                presample_method = presample_AR,
                fourier_c = seasonal_mean ? f_mean : nothing
            )
        end


        # --------------------------------------------------------
        # Conditional mean and residuals
        # --------------------------------------------------------

        compute_conditional_mean!(
            cond_mean,
            Z,
            ϕ_expanded,
            state,
            group_map_T;
            INTERCEPT = INTERCEPT
        )

        compute_residuals!(
            residuals,
            Y,
            cond_mean
        )

    else

        error("model_type must be :SAR, :SMA, or :SARMA")

    end

    # ============================================================
    # Store MA errors during adaptation and freeze median design
    # ============================================================

    if model_type in (:SMA, :SARMA) &&
        ma_regressor_type == :median_freeze &&
        i <= freeze_iter

            @views errors_med[:, i] .= errors_reg

            if i == freeze_iter

                med_error = vec(
                    median(
                        @view(errors_med[:, 1:freeze_iter]),
                        dims = 2
                    )
                )

                if model_type == :SMA

                    _, Z, _ = SetupARReg_active(
                        med_error,
                        activeLags_ma
                    )

                elseif model_type == :SARMA

                    _, Z_ma, _ = SetupARReg_active(
                        med_error,
                        activeLags_ma
                    )

                    # Put frozen MA design into combined SARMA Z
                    @views Z[:, ma_zcols] .= Z_ma

                end
            end
        end

    # ============================================================
    # Recompute Cargs
    # ============================================================

    if model_type == :SAR

        if !SAR_conditional
            @inbounds copyto!(
                Cargs[1][1],
                view(Z, 1, :)
            )
        end

    elseif model_type == :SMA || model_type == :SARMA
        build_Cargs_fast_threaded!(Cargs_raw,Z,T_all)
        Cargs = group_vector(Cargs_raw,nPerGroup)
    end

    ############################################################
    # Update deterministic mean seasonality
    ############################################################

    if seasonal_mean

        # Sample Fourier coefficients conditional on
        # current SAR states and measurement variance
        update_mean_seasonality!(
            α_mean,
            Y,
            cond_mean,
            F_mean,
            σₑ;
            prior_sd = σ₀_mean_fourier
        )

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

    # ==================================================
    # Update observation noise / SV
    # ==================================================

    if obs_var_type == :SV

        # 1. Update stochastic log-volatility
        h̄, ϕ̄v, μ̄v, σ̄²ₙ =
            UpdateErrorVolatility_Gaussian_grouped!(
                residuals,
                h̄, ϕ̄v, μ̄v, σ̄²ₙ,
                ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                mixLogχ²₁, m, v;
                g = nPerGroup,
                offsetSV = eps(),
                f_sv = seasonal_SV ? f_sv : nothing
            )

        if seasonal_SV

            # 2. Sample seasonal Fourier coefficients
            update_sv_seasonality!(
                γ_sv, residuals, h̄,
                F_sv, mixLogχ²₁, m, v;
                g = nPerGroup,
                prior_sd = σ₀_SV_fourier,
                offsetSV = eps()
            )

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
            expand_seasonal_sv_sd!(
                σₑ, h̄, f_sv, nPerGroup
            )

        else

            # Ordinary Gaussian SV — unchanged
            expand_gaussian_sv_sd!(
                σₑ, h̄, nPerGroup
            )

        end

    elseif obs_var_type == :SVDSP

            if nPerGroup > 1

                ####################################################
                # Grouped SVDSP
                ####################################################

                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v =
                    UpdateErrorVolatility_DSP_grouped(
                        residuals,
                        h̄, hstar, h̃, ξ̄, ϕ̄v, μ̄v,
                        ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                        mixLogχ²₁, postDistsv, m, v, Ssv,
                        σ0^2,
                        ws_svdsp;
                        g = nPerGroup,
                        σ̄²ₙ = 1.0,
                        offsetSV = eps(),
                        f_sv = seasonal_SV ? f_sv : nothing
                    )

                if seasonal_SV

                # Stochastic measurement log-variance, excluding hstar[1]
                h_sv = view(hstar, 2:length(hstar))

                # Sample seasonal Fourier coefficients
                update_sv_seasonality!(
                    γ_sv, residuals, h_sv,
                    F_sv, mixLogχ²₁, m, v;
                    g = nPerGroup,
                    prior_sd = σ₀_SV_fourier,
                    offsetSV = eps()
                )

                # Reconstruct deterministic seasonal log-variance
                compute_sv_seasonality!(f_sv, F_sv, γ_sv)

                # Reconstruct total measurement SD
                expand_seasonal_sv_sd!(
                    σₑ, h_sv, f_sv, nPerGroup
                )

            else

                # Ordinary SVDSP — unchanged
                @inbounds for b in 1:T
                    σₑ_g[b] = exp(hstar[b + 1] / 2)
                end

                expand_sigma_grouped!(
                    σₑ, σₑ_g, nPerGroup, T_all;
                    divide_by_sqrt_group = false
                )

            end
            else

                ####################################################
                # Original ungrouped SVDSP
                ####################################################

                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v =
                    UpdateErrorVolatility_DSP(
                        residuals,
                        h̄, hstar, h̃, ξ̄, ϕ̄v, μ̄v,
                        ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
                        mixLogχ²₁, postDistsv, m, v, Ssv,
                        σ0^2;
                        σ̄²ₙ = 1.0,
                        offsetSV = eps()
                    )

                @inbounds for t in 1:T_all

                    σₑ[t] = exp(hstar[t + 1] / 2)

                end

            end

        elseif obs_var_type == :static

            σₑ = compute_noise_SARMA(
                alpha_sigma_hat,
                beta_sigma,
                residuals
            )

            σₑ = fill(σₑ, T_all, 1)

        elseif obs_var_type == :StudentT

        ######################################################
        # Student-t measurement noise
        ######################################################

        @assert length(residuals) == T_all

        σ²_student = update_student_t_noise!(
                σₑ,
                λ_student,
                residuals,
                σ²_student,
                ν_student,
                alpha_sigma,
                beta_sigma)
        else
            error("obs_var_type must be :SV, :SVDSP, " *":static or :StudentT")
        end

        # ==================================================
        # Store draws
        # ==================================================

        if !save_filtering && i > nBurn && ((i - nBurn) % thin_factor == 0)

            thin_idx += 1
            #idx = i - nBurn

            # Store deterministic mean seasonality
            if seasonal_mean
                α_mean_post[:, thin_idx] .= α_mean
            end

            θpost[:, :, thin_idx] .= state[2:end, :]
            Hpost[:, :, thin_idx] .= H
            
            # --------------------------------------------------
            # Observation variance draws
            # --------------------------------------------------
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

            #scale_post[:, thin_idx] .= σ²ₙ
            #cond_mean_post[:, thin_idx] .= cond_mean

            # --------------------------------------------------
            # Static state variance
            # --------------------------------------------------

            if state_var_type == :static
                static_state_var[:, thin_idx] .= static_var
            end

            # --------------------------------------------------
            # Observation-volatility parameters
            # --------------------------------------------------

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


            # --------------------------------------------------
            # Model-specific storage
            # --------------------------------------------------

            if model_type == :SARMA

                #errors_mx[:, :, thin_idx] .= residuals
                y_mx[:, :, thin_idx] .= init_y

            elseif model_type == :SAR

                if !SAR_conditional
                    y_mx[:, :, thin_idx] .= init_y
                end

                #intercept_true[thin_idx,:] = x_mean .* (1 .- ϕ_sum) + state[2:end, 1]
                #intercept_true[thin_idx,:] =x_mean .* (1 .- ϕ_sum) + sd .* state[2:end, 1]

                #elseif model_type == :SMA
                #    errors_mx[:, :, thin_idx] .= errors_reg

            end
        end

        end # end Gibbs

        # ==================================================
        # Return draws
        # ==================================================

        if model_type == :SARMA

            return θpost, Hpost, σₑpost, ϕpost, μpost, errors_mx, y_mx


        elseif model_type == :SMA

            return θpost, Hpost, σₑpost, ϕpost, μpost, errors_mx


    elseif model_type == :SAR

        if !SAR_conditional

            if obs_var_type in (:SV, :SVDSP)

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    μ̃post, ϕ̃post, h̃post, σ̄²ₙpost,
                    y_mx, static_state_var
                )

            else

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    y_mx, static_state_var, cond_mean_post
                )

            end

        else

            if obs_var_type in (:SV, :SVDSP)

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost,
                    μ̃post, ϕ̃post, h̃post, σ̄²ₙpost,
                    static_state_var, intercept_true
                )

            else

                res = (
                    θpost, Hpost, σₑpost,
                    ϕpost, μpost
                )

            end

        end

        # ==================================================
        # NEW: Student-t local precision posterior
        # ==================================================

        if obs_var_type == :StudentT
            res = (res..., λ_student_post)
        end

       # ==================================================
        # Terminal filtering moments
        # ==================================================

        res = save_filtering ? (res..., μ_T_post, Σ_T_post) : res

        ############################################################
        # Optional deterministic mean seasonality posterior
        ############################################################

        if seasonal_mean
            seasonal_mean_post = (
                α_post = α_mean_post,
                period = period_mean,
                K      = K_mean,
                T_all  = T_all
            )
            res = (res..., seasonal_mean_post)
        end

        # ==================================================
        # Optional seasonal volatility posterior
        # ==================================================
        if seasonal_SV
            seasonal_sv_post = (
                γ_post = γ_sv_post,
                h_terminal_post = h_sv_terminal_post,
                period = period_SV,
                K = K_SV,
                T_all = T_all
            )
            res = (res..., seasonal_sv_post)
        end
        return res
    else
        error(
            "No valid model type selected: model_type=$model_type. " *
            "Use :SAR, :SMA, or :SARMA."
        )
    end
    end
    
### FFBS
function FFBSx(
    U, y_g, A, B,  Cargs, Σₑ, Σₙ, μ₀, Σ₀, max_iterations,
    α_ukf, β_ukf, κ_ukf, ws;
    resid_check::Bool = true,
    mode::Symbol=:iekf,
    startcol =    startcol,
    INTERCEPT::Bool=true,
    negative_signs::Bool = true,
    cache::SARMARegCache,
    ztrans::AbstractString = "partials",
    clipped_partials::Bool = false,
    p_threshold::Float64 = Inf,
    intercept_dynamics::Union{Symbol,Nothing} = nothing,
    scaled::Bool = false,
    Sdiag = nothing,
    filter_only::Bool = false,
    return_filtering::Bool = false
)

   # unpack what you use inside
    #(; cache_ar, l, intercept_dynamics,  ztrans) = modelSettings
    #Σₑ=σₑ .^2
    #Σₑ=Σₑ_g 
    
    T = size(y_g, 1)
    n = length(μ₀)
    ny = length(y_g[1])
    q = size(U, 2)

    staticA      = ndims(A) != 3
    staticΣₙ     = !(ndims(Σₙ) == 3 || eltype(Σₙ) <: PDMat)
    staticCargs  = !(Cargs isa Vector)

    # UT weights (unchanged)
    use_sigma = mode in (:iukf, :iukfl, :iplf, :diplf)
    if use_sigma
        λ  = α_ukf^2 * (n + κ_ukf) - n
        ωₘ = [λ/(n + λ); ones(2*n)/(2*(n + λ))]
        ωₛ = [λ/(n + λ) + (1 - α_ukf^2 + β_ukf); ωₘ[2:end]]
        γ  = sqrt(n + λ)
    else
        ωₘ = ωₛ = nothing
        γ  = 0.0
    end

    μ = copy(μ₀)
    Σ = Matrix(Σ₀)

    μ̄_buf = similar(μ)
    Ω̄_buf = similar(Σ)
    tmp_n_n = similar(Σ)

    μ_upd = similar(μ)
    Σ_upd = similar(Σ)

    nreg = length(cache.activeLags)
    
    Σₙ_buf = similar(Σ)

    μ_filter = zeros(T, n)
    Σ_filter = zeros(n, n, T)
    μ_pred   = zeros(T, n)
    Σ_pred   = zeros(n, n, T)

    #Σₑt = Diagonal(zeros(ny))
    At   = A

    KG_buf   = zeros(n, n)
    tmp_vec  = zeros(n)
    tmp_mat  = zeros(n,n)
    tmp_mat2 = zeros(n, n)

    #  0.025405 seconds (1.86 k allocations: 1.209 MiB)
     @views @inbounds for t in 1:T #t=1

        #At      = staticA ? A : view(A, :, :, t)
        Cargs_t = staticCargs ? Cargs : Cargs[t]

        #Σₑt = Diagonal(Σₑ_g[t])
        #copyto!(Σₑt.diag, Σₑ_g[t])

        if INTERCEPT && intercept_dynamics in (:ll, :static)
            Σₙ_base = staticΣₙ ? Σₙ : Σₙ[t]
            fill!(Σₙ_buf, 0.0)
            Σₙ_buf[2:end, 2:end] .= Σₙ_base
            Σₙt = Σₙ_buf
        else
            Σₙt = staticΣₙ ? Σₙ : Σₙ[t]
        end

        u = (q == 1) ? U[t] : view(U, t, :)
        y = y_g[t]

        # predict
        mul!(μ̄_buf, At, μ)
        μ̄_buf .+= B * u

        mul!(tmp_n_n, At, Σ)
        mul!(Ω̄_buf, tmp_n_n, At')
        #Ω̄_buf .+= Σₙt

        if scaled==true
            Σₙt_scaled  = copy(Σₙt)
            Σₙt_scaled[diagind(Σₙt_scaled)] .*= Sdiag
            Ω̄_buf .+= Σₙt_scaled
        else
            Ω̄_buf .+= Σₙt
        end
     
        kalmanfilter_update_IEKF_seq!(
            μ_upd, Σ_upd,
            μ̄_buf, Ω̄_buf,
            u, y, At, B,
            Cargs_t,
            Σₑ[t],
            #Σₑt, 
            γ, ωₘ, ωₛ,
            max_iterations,
            resid_check,
            Val(mode),
            ws;
            cache    = cache,
            ztrans   = ztrans,
            clipped_partials = clipped_partials,
            INTERCEPT   = INTERCEPT,
            p_threshold = p_threshold,
            startcol    = startcol,
            negative_signs = negative_signs
        )

        # swap
        μ, μ_upd = μ_upd, μ
        Σ, Σ_upd = Σ_upd, Σ
        μ_filter[t, :]    .= μ
        Σ_filter[:, :, t] .= Σ
        μ_pred[t, :]      .= μ̄_buf
        Σ_pred[:, :, t]   .= Ω̄_buf
    end

    # ==================================================
    # Return terminal filtering moments for forecasting
    # ==================================================

    static_intercept = INTERCEPT && intercept_dynamics === :static

    if filter_only
        return copy(μ), copy(Σ)
    end

    # ---- backward sampling ----
    X = zeros(T, n)

    @views begin
        copyto!(tmp_mat, Σ_filter[:, :, T])
        @inbounds for i in 1:n
            tmp_mat[i, i] += 1e-12
        end
        Htmp = Hermitian(tmp_mat)   # create once OUTSIDE
        FT = cholesky!(Htmp)
        randn!(tmp_vec)
        mul!(tmp_vec, FT.L, tmp_vec)
        copyto!(view(X, T, :), view(μ_filter, T, :))
        @inbounds for i in 1:n
            X[T, i] += tmp_vec[i]
        end
    end

    #At_next = ndims(A) == 3 ? @view(A[:, :, t+1]) : A
   @inbounds for t = (T-1):-1:1 #t=1
        xt      = @view X[t, :]
        xnext   = @view X[t+1, :]
        μfilt   = @view μ_filter[t, :]
        Σfilt   = @view Σ_filter[:, :, t]
        μpred   = @view μ_pred[t+1, :]
        Σpred   = @view Σ_pred[:, :, t+1]
        BackwardSim!(xt,xnext, μfilt,Σfilt,μpred,Σpred,A,KG_buf, tmp_vec, tmp_mat, tmp_mat2;
        static_intercept = static_intercept)
    end
   
    x0 = zeros(n)
    BackwardSim!(x0,view(X, 1, :),μ₀,Σ₀,view(μ_pred, 1, :), view(Σ_pred, :, :, 1),A, KG_buf, tmp_vec, tmp_mat, tmp_mat2;
    static_intercept = static_intercept)

    if return_filtering
        return [x0'; X],
            copy(μ_filter[T, :]),
            copy(Σ_filter[:, :, T])
    else
        return [x0'; X]
    end
end

###


function FFBSx_sarma(
    U, y_g, A, B, Cargs, Σₑ, Σₙ, μ₀, Σ₀, max_iterations,
    α_ukf, β_ukf, κ_ukf, ws_ar, ws_ma, ws_sarma, kl_ar, kl_ma;
    resid_check::Bool = true,
    mode::Symbol = :iekf,
    startcol::Int,
    INTERCEPT::Bool = true,
    ar_cols::UnitRange{Int},
    ma_cols::UnitRange{Int},
    nar_inter::Int,
    cache_ar::SARMARegCache,
    cache_ma::SARMARegCache,
    ztrans::AbstractString,
    clipped_partials::Bool,
    p_threshold::Float64,
    intercept_dynamics::Union{Symbol,Nothing}
)
   # unpack what you use inside
    #(; cache_ar, l, intercept_dynamics,  ztrans) = modelSettings
    #Σₑ=σₑ .^2
    #Σₑ=Σₑ_g 
    
    T = size(y_g, 1)
    n = length(μ₀)
    ny = length(y_g[1])
    q = size(U, 2)

    #@show typeof(Cargs)
    #@show length(Cargs)
    #@show typeof(Cargs[1])

    staticA      = ndims(A) != 3
    staticΣₙ     = !(ndims(Σₙ) == 3 || eltype(Σₙ) <: PDMat)
    staticCargs  = !(Cargs isa Vector)

    # UT weights (unchanged)
    use_sigma = mode in (:iukf, :iukfl, :iplf, :diplf)
    if use_sigma
        λ  = α_ukf^2 * (n + κ_ukf) - n
        ωₘ = [λ/(n + λ); ones(2*n)/(2*(n + λ))]
        ωₛ = [λ/(n + λ) + (1 - α_ukf^2 + β_ukf); ωₘ[2:end]]
        γ  = sqrt(n + λ)
    else
        ωₘ = ωₛ = nothing
        γ  = 0.0
    end

    μ = copy(μ₀)
    Σ = Matrix(Σ₀)

    μ̄_buf = similar(μ)
    Ω̄_buf = similar(Σ)
    tmp_n_n = similar(Σ)

    μ_upd = similar(μ)
    Σ_upd = similar(Σ)

    #Σₑ_g  = group_vector(Σₑ, l)
    Σₙ_buf = similar(Σ)

    μ_filter = zeros(T, n)
    Σ_filter = zeros(n, n, T)
    μ_pred   = zeros(T, n)
    Σ_pred   = zeros(n, n, T)

    #Σₑt = Diagonal(zeros(ny))
    At   = A

    KG_buf   = zeros(n, n)
    tmp_vec  = zeros(n)
    tmp_mat  = zeros(n,n)
    tmp_mat2 = zeros(n, n)

    #  0.025405 seconds (1.86 k allocations: 1.209 MiB)
     @views @inbounds for t in 1:T #t=1

        #At      = staticA ? A : view(A, :, :, t)
        Cargs_t = staticCargs ? Cargs : Cargs[t]

        if intercept_dynamics === :ll && INTERCEPT
            Σₙ_base = staticΣₙ ? Σₙ : Σₙ[t]
            fill!(Σₙ_buf, 0.0)
            Σₙ_buf[2:end, 2:end] .= Σₙ_base
            Σₙt = Σₙ_buf
        else
            Σₙt = staticΣₙ ? Σₙ : Σₙ[t]
        end

        u = (q == 1) ? U[t] : view(U, t, :)
        y = y_g[t]

        # predict
        mul!(μ̄_buf, At, μ)
        μ̄_buf .+= B * u

        mul!(tmp_n_n, At, Σ)
        mul!(Ω̄_buf, tmp_n_n, At')
        Ω̄_buf .+= Σₙt

        # update (RESTORE THIS)

        kalmanfilter_update_sarma!(
            μ_upd, Σ_upd,
            μ̄_buf, Ω̄_buf,
            u, y, At, B,
            Cargs_t,
            Σₑ[t],
            #Σₑt, 
            γ, ωₘ, ωₛ,
            max_iterations,
            resid_check,
            Val(mode),
            ws_ar, ws_ma, ws_sarma;
            cache_ar    = cache_ar,
            cache_ma    = cache_ma,
            ztrans   = ztrans,
            clipped_partials = clipped_partials,
            INTERCEPT   = INTERCEPT,
            p_threshold = p_threshold,
            startcol    = startcol,
            ar_cols =  ar_cols,
            ma_cols =  ma_cols,
            nar_inter = nar_inter,
            kl_ar = kl_ar,
            kl_ma = kl_ma
        )

        # swap
        μ, μ_upd = μ_upd, μ
        Σ, Σ_upd = Σ_upd, Σ

         #μ =  μ_filter[5, :]
         #Σ =   Σ_filter[:, :, 5] 
        
        μ_filter[t, :]    .= μ
        Σ_filter[:, :, t] .= Σ
        μ_pred[t, :]      .= μ̄_buf
        Σ_pred[:, :, t]   .= Ω̄_buf
    end

    # ---- backward sampling ----
    X = zeros(T, n)

    @views begin
        
        copyto!(tmp_mat, Σ_filter[:, :, T])

        @inbounds for i in 1:n
            tmp_mat[i, i] += 1e-12
        end

        Htmp = Hermitian(tmp_mat)   # create once OUTSIDE
        FT = cholesky!(Htmp)

        randn!(tmp_vec)
        mul!(tmp_vec, FT.L, tmp_vec)

        copyto!(view(X, T, :), view(μ_filter, T, :))
        
        @inbounds for i in 1:n
            X[T, i] += tmp_vec[i]
        end
    end

    #At_next = ndims(A) == 3 ? @view(A[:, :, t+1]) : A
   @inbounds for t = (T-1):-1:1 #t=1

        xt      = @view X[t, :]
        xnext   = @view X[t+1, :]
        μfilt   = @view μ_filter[t, :]
        Σfilt   = @view Σ_filter[:, :, t]
        μpred   = @view μ_pred[t+1, :]
        Σpred   = @view Σ_pred[:, :, t+1]

        BackwardSim!(
            xt,
            xnext,
            μfilt,
            Σfilt,
            μpred,
            Σpred,
            A,
            KG_buf, tmp_vec, tmp_mat, tmp_mat2
        )
    end
   
    x0 = zeros(n)
    BackwardSim!(
        x0,
        view(X, 1, :),
        μ₀,
        Σ₀,
        view(μ_pred, 1, :),
        view(Σ_pred, :, :, 1),
        A, 
        KG_buf, tmp_vec, tmp_mat, tmp_mat2
    )

    return [x0'; X]
end

#μ=μ_upd
#Σ= Σ_upd
#μ̄ =μ̄_buf
#Ω̄=Ω̄_buf
#u, y, At, B,
# Cargs=Cargs_t
#Σₑ=Σₑ_g[t], γ, ωₘ, ωₛ,
#max_iterations=1,resid_check=false,
#Val(mode),        # ← mode here
#ws;
#clipped_partials = clipped_partials,
#INTERCEPT = INTERCEPT,
#p_threshold = p_threshold



function kalmanfilter_update_IEKF_seq!(
    μ::V,
    Σ::M,
    μ̄::V,
    Ω̄::M,
    u,
    y::V,
    A,
    B,
    Cargs,
    Σₑ::AbstractVector,
    γ::Real,
    ωₘ::Union{Nothing,AbstractVector},
    ωₛ::Union{Nothing,AbstractVector},
    max_iterations::Int,
    resid_check::Bool,
    ::Val{MODE},
    ws::IEKFWorkspace;
    cache::SARMARegCache,
    #jcache, 
    ztrans::AbstractString="partials",
    clipped_partials::Bool=false,
    INTERCEPT::Bool=false,
    p_threshold::Float64=Inf,
    startcol::Int,
    negative_signs::Bool = true
) where {
    MODE,
    V<:StridedVector,
    M<:StridedMatrix
}

    n  = length(μ̄)
    ny = length(y)

    # workspace views
    C̄        = ws.C̄
    resid     = ws.resid
    K         = ws.K
    tmp_ny_n  = ws.tmp_ny_n
    tmp_n_ny  = ws.tmp_n_ny
    tmp_n_n   = ws.tmp_n_n
    tmp_n_n2  = ws.tmp_n_n2
    S         = ws.S
    Ubuf      = ws.U
    I_n       = ws.I_n
    reg_terms = ws.reg_terms
    Jg        = ws.Jg

  
    @views begin
        # --------------------------------------------------
        # compute regression terms ψ(θ)
        # --------------------------------------------------
        θ₀ = INTERCEPT ? μ̄[1] : zero(eltype(μ̄))
        θ_work = INTERCEPT ? μ̄[startcol:end] : μ̄

        MultiSARMAtoReg_cached!(reg_terms,θ_work,cache;ztrans=ztrans,negative_signs=negative_signs)
        # --------------------------------------------------
        # Jacobian
        # -------------------------------------------------
        jacobian_C_fast!(C̄,reg_terms,Jg,μ̄,Cargs,cache,INTERCEPT=INTERCEPT,ztrans=ztrans,startcol=startcol,negative_signs=negative_signs)
        if INTERCEPT
            @assert all(C̄[:, 1] .== 1.0)
        end

        # --------------------------------------------------
        # residuals: y − h(μ̄)
        # --------------------------------------------------
        compute_resid!(resid, y, reg_terms, Cargs, θ₀)
        # ==================================================
        # CASE 1: sequential EKF for grouped observations
        # ==================================================
    
        if ny > 1
        ekf_update_sequential_diagR2!(μ,Σ,μ̄, Ω̄, C̄,resid,Σₑ,ws;joseph = false)
        clamp_partials!(μ, startcol, p_threshold)
        return nothing
    end

    # ==================================================
    # CASE 2: scalar fallback (ny == 1)
    # ==================================================

    tmp = similar(μ)
    mul!(tmp, Ω̄, view(C̄,1,:))
    s = dot(view(C̄,1,:), tmp) + Σₑ[1]

    # K = Ω̄ * C̄' / s
    @inbounds for i in 1:n
        K[i,1] = zero(eltype(K))
        for k in 1:n
            K[i,1] += Ω̄[i,k] * C̄[1,k]
        end
        K[i,1] /= s
    end

    # μ = μ̄ + K * resid
    @inbounds for i in 1:n
        μ[i] = μ̄[i] + K[i,1] * resid[1]
    end

    clamp_partials!(μ, startcol, p_threshold)

    # Joseph covariance update
    @inbounds for i in 1:n, j in 1:n
        tmp_n_n[i,j] = I_n[i,j] - K[i,1] * C̄[1,j]
    end

    mul!(tmp_n_n2, tmp_n_n, Ω̄)
    mul!(Σ, tmp_n_n2, tmp_n_n')

    @inbounds for i in 1:n, j in 1:n
        Σ[i,j] += K[i,1] * Σₑ[1] * K[j,1]
    end

    @inbounds for j in 1:n, i in j+1:n
        Σ[i,j] = Σ[j,i]
    end

    return nothing
    
    end
end



"""
Sequential EKF update for diagonal measurement noise R = Diagonal(r).

This is *exactly equivalent* (up to floating point order) to the batch EKF update
when:
- you use the same fixed Jacobian C̄ computed at μ̄
- measurement noises are independent (R diagonal)
- you update using the same linearized model

Arguments:
- μ, Σ     : updated mean/cov (written in-place)
- μ̄, Ω̄    : predicted mean/cov
- C̄        : ny × n Jacobian at μ̄
- resid     : ny residuals y - h(μ̄) (computed with same μ̄)
- Rdiag     : vector length ny with diagonal entries of R
- ws        : workspace with buffers (see below)
"""

function ekf_update_sequential_diagR2!(
    μ,
    Σ,
    μ̄,
    Ω̄,
    C̄,
    resid,     # resid[j] = y[j] - yhat[j] evaluated at μ̄ (fixed!)
    Rdiag,
    ws;
    joseph::Bool = true
)

    n  = length(μ̄)
    ny = length(resid)

    v        = ws.v          # length n
    δμ       = ws.δμ         # length n  (NEW buffer in workspace)
    tmp_n_n  = ws.tmp_n_n
    tmp_n_n2 = ws.tmp_n_n2
    I_n      = ws.I_n

    copyto!(μ, μ̄)
    copyto!(Σ, Ω̄)
    fill!(δμ, zero(eltype(μ)))


    #@show size(ws.C̄)
    #@show length(ws.reg_terms)
    #@show size(ws.Jg)
    #@show length(Cargs[1])
    #@show length(activeLags_ma)

    @inbounds for j in 1:ny #j=1

        rj = Rdiag[j]

        # --------------------------------------------------
        # innovation: ν_j = resid[j] - c_j'*(μ-μ̄)
        # --------------------------------------------------
        cjδ = zero(eltype(μ))
        @simd for k in 1:n
            cjδ += C̄[j,k] * δμ[k]
        end
        
        ν = resid[j] - cjδ

        # --------------------------------------------------
        # v = Σ * c_j
        # --------------------------------------------------
        for i in 1:n
            s = zero(eltype(Σ))
            @simd for k in 1:n
                s += Σ[i,k] * C̄[j,k]
            end
            v[i] = s
        end

        # s = rj + c_j' v
        s = rj
        @simd for k in 1:n
            s += C̄[j,k] * v[k]
        end
        invs = one(s) / s

        # K = v / s  (implicitly)
        α = ν * invs

        # mean update: μ += K*ν, and keep δμ updated too
        @simd for i in 1:n
            Δ = v[i] * α
            μ[i]  += Δ
            δμ[i] += Δ
        end

        # covariance update
        if joseph
            # tmp = I − K c_j'
            for i in 1:n
                ki = v[i] * invs
                @simd for k in 1:n
                    tmp_n_n[i,k] = I_n[i,k] - ki * C̄[j,k]
                end
            end

            mul!(tmp_n_n2, tmp_n_n, Σ)
            mul!(Σ, tmp_n_n2, tmp_n_n')

            # + K r K'  with K = v/s
            β = rj * invs * invs
            for a in 1:n
                va = v[a]
                @simd for b in a:n
                    Σab = Σ[a,b] + β * va * v[b]
                    Σ[a,b] = Σab
                    Σ[b,a] = Σab
                end
            end
        else
            # Σ -= (v v') / s
            β = invs
            for a in 1:n
                va = v[a]
                @simd for b in a:n
                    Σab = Σ[a,b] - β * va * v[b]
                    Σ[a,b] = Σab
                    Σ[b,a] = Σab
                end
            end
        end
    end

    return nothing
end

function BackwardSim!(
    out_x, x_next, μ_filt, Σ_filt,
    μ_pred_next, Σ_pred_next, A,
    J_buf, tmp_vec, tmp_mat, tmp_mat2;
    static_intercept::Bool = false
)

    # Predicted covariance
    Σp = Matrix(Σ_pred_next)

    if !static_intercept
        @inbounds for i in axes(Σp, 1)
            Σp[i, i] += 1e-12
        end
    end

    Fp = cholesky!(Hermitian(Σp))

    # Backward gain
    mul!(tmp_mat2, Σ_filt, A')
    ldiv!(tmp_mat, Fp, tmp_mat2')
    J_buf .= tmp_mat'

    # Backward mean
    @. tmp_vec = x_next - μ_pred_next
    mul!(out_x, J_buf, tmp_vec)
    @. out_x += μ_filt

    # Backward covariance
    mul!(tmp_mat2, J_buf, Σ_pred_next)
    mul!(tmp_mat, tmp_mat2, J_buf')
    @. tmp_mat = Σ_filt - tmp_mat

    if static_intercept

        # Exact deterministic intercept transition
        out_x[1] = x_next[1]

        # Sample only the stochastic coefficient components
        idx = 2:length(out_x)

        if !isempty(idx)
            Psub = Matrix(Symmetric(
                view(tmp_mat, idx, idx)
            ))

            F = eigen(Symmetric(Psub))

            tol = 100 * eps(Float64) *
                  max(opnorm(Σ_filt), opnorm(Σ_pred_next), eps())

            minimum(F.values) >= -tol ||
                error("Invalid backward covariance for static intercept.")

            vals = max.(F.values, 0.0)

            out_x[idx] .+= F.vectors *
                (sqrt.(vals) .* randn(length(idx)))
        end

    else

        # Existing backward sampling
        try
            Fback = cholesky!(Hermitian(tmp_mat))
            randn!(tmp_vec)
            mul!(tmp_vec, Fback.L, tmp_vec)
            @. out_x += tmp_vec

        catch err
            if err isa LinearAlgebra.PosDefException
                copyto!(out_x, x_next)
            else
                rethrow()
            end
        end

    end

    return out_x
end

function BackwardSim_ref!(
    out_x,
    x_next,
    μ_filt, Σ_filt,
    μ_pred_next,
    Σ_pred_next,
    A,                     # non-identity transition
    J_buf, tmp_vec, tmp_mat, tmp_mat2
)
    # --------------------------------------------------
    # Cholesky of predicted covariance Σ_pred_next
    # --------------------------------------------------
    Σp = Matrix(Σ_pred_next)
    @inbounds for i in 1:size(Σp,1)
        Σp[i,i] += 1e-12
    end
    
    Fp = cholesky!(Hermitian(Σp))

    # --------------------------------------------------
    # RTS / simulation smoother gain:
    # J = Σ_filt * A' * inv(Σ_pred_next)
    # --------------------------------------------------
    mul!(tmp_mat2, Σ_filt, A')      # tmp_mat2 = Σ_filt * A'
    ldiv!(tmp_mat, Fp, tmp_mat2')   # tmp_mat  = Σ_pred_next \ (Σ_filt*A')'
    J_buf .= tmp_mat'               # J = Σ_filt * A' / Σ_pred_next

    # --------------------------------------------------
    # Backward mean:
    # μ_back = μ_filt + J*(x_next - μ_pred_next)
    # --------------------------------------------------
    @. tmp_vec = x_next - μ_pred_next
    mul!(out_x, J_buf, tmp_vec)
    @. out_x += μ_filt

    # --------------------------------------------------
    # Backward covariance:
    # Σ_back = Σ_filt - J*Σ_pred_next*J'
    # --------------------------------------------------
    mul!(tmp_mat2, J_buf, Σ_pred_next)
    mul!(tmp_mat, tmp_mat2, J_buf')
    @. tmp_mat = Σ_filt - tmp_mat

    #@inbounds for i in 1:size(tmp_mat,1)
        #tmp_mat[i,i] += 1e-12
    #end

    # --------------------------------------------------
    # Draw sample
    # --------------------------------------------------
    # V1
    #Fback = cholesky!(Hermitian(tmp_mat))
    #randn!(tmp_vec)
    #mul!(tmp_vec, Fback.L, tmp_vec)
    #@. out_x += tmp_vec
    #V2
    try
        Fback = cholesky!(Hermitian(tmp_mat))
        randn!(tmp_vec)
        mul!(tmp_vec, Fback.L, tmp_vec)
        @. out_x += tmp_vec
    catch err
        if err isa LinearAlgebra.PosDefException
        copyto!(out_x, x_next)
    else
        rethrow()
    end
end

    return out_x
end


function kalmanfilter_update_sarma!(
    μ::V,
    Σ::M,
    μ̄::V,
    Ω̄::M,
    u,
    y::V,
    A,
    B,
    Cargs,
    Σₑ::AbstractVector,
    γ::Real,
    ωₘ::Union{Nothing,AbstractVector},
    ωₛ::Union{Nothing,AbstractVector},
    max_iterations::Int,
    resid_check::Bool,
    ::Val{MODE},
    ws_ar::IEKFWorkspace,
    ws_ma::IEKFWorkspace,
    ws_sarma::IEKFWorkspace,;
    cache_ar::SARMARegCache,
    cache_ma::SARMARegCache,
    ztrans::AbstractString="partials",
    clipped_partials::Bool=false,
    INTERCEPT::Bool=false,
    p_threshold::Float64=Inf,
    startcol::Int,
    ar_cols,
    ma_cols,
    nar_inter,
    kl_ar::Int,
    kl_ma::Int
) where {MODE,V<:StridedVector,M<:StridedMatrix}

    n  = length(μ̄)
    ny = length(y)

    C̄ = zeros(ny, n)

    # -------- AR workspace --------
    C_ar   = ws_ar.C̄
    reg_ar = ws_ar.reg_terms
    Jg_ar  = ws_ar.Jg

    # -------- MA workspace --------
    C_ma   = ws_ma.C̄
    reg_ma = ws_ma.reg_terms
    Jg_ma  = ws_ma.Jg
    # -------- combined buffers --------
        resid = ws_ar.resid
        K     = zeros(eltype(μ), n, ny)
        tmp_ny_n = Matrix{Float64}(undef, ny, n)
        tmp_n_ny = Matrix{Float64}(undef, n, ny)
        tmp_n_n  = Matrix{Float64}(undef, n, n)
        tmp_n_n2 = Matrix{Float64}(undef, n, n)
        S        = Matrix{Float64}(undef, ny, ny)
        Ubuf     = Matrix{Float64}(undef, ny, ny)
        I_n      = Matrix{Float64}(LinearAlgebra.I, n, n)

    @views begin
        # --------------------------------------------------
        # compute regression terms ψ(θ)
        # --------------------------------------------------
        θ₀ = INTERCEPT ? μ̄[1] : zero(eltype(μ̄))
        θ_ar = view(μ̄, ar_cols)
        θ_ma = view(μ̄, ma_cols)
        MultiSARMAtoReg_cached!(reg_ar,θ_ar,cache_ar;ztrans = ztrans,negative_signs = true)
        MultiSARMAtoReg_cached!(reg_ma,θ_ma,cache_ma;ztrans = ztrans,negative_signs = false)
        # --------------------------------------------------
        # Jacobian
        # --------------------------------------------------
        θ_ar_input = INTERCEPT ? [θ₀; θ_ar] : θ_ar
        jacobian_C_fast!(C_ar,reg_ar,Jg_ar,θ_ar_input,[view(cargsj, 1:kl_ar) for cargsj in Cargs],cache_ar,INTERCEPT = INTERCEPT,ztrans = ztrans,startcol=  startcol,negative_signs = true)
        jacobian_C_fast!(C_ma,reg_ma,Jg_ma,θ_ma,[view(cargsj, kl_ar+1:kl_ar+kl_ma) for cargsj in Cargs],cache_ma,INTERCEPT = false,ztrans = ztrans,startcol=  startcol,negative_signs = false)
        fill!(C̄, 0.0)
        @views C̄[:, 1:nar_inter] .= C_ar
        @views C̄[:, ma_cols] .= C_ma
        # --------------------------------------------------
        # residuals: y − h(μ̄)
        # --------------------------------------------------
        compute_resid_sarma!(resid, y, reg_ar, reg_ma, Cargs, θ₀,kl_ar,kl_ma)
        # ==================================================
        # CASE 1: sequential EKF for grouped observations
        # ==================================================
    if ny > 1
        ekf_update_sequential_diagR2!(μ,Σ,μ̄,Ω̄,C̄,resid,Σₑ,ws_sarma;joseph = false)
        clamp_partials!(μ, startcol, p_threshold)
    return nothing
end

# ==================================================
# CASE 2: scalar fallback (ny == 1)
# ==================================================

tmp = similar(μ)
mul!(tmp, Ω̄, view(C̄,1,:))
s = dot(view(C̄,1,:), tmp) + Σₑ[1]

# K = Ω̄ * C̄' / s
@inbounds for i in 1:n
    K[i,1] = zero(eltype(K))
    for k in 1:n
        K[i,1] += Ω̄[i,k] * C̄[1,k]
    end
    K[i,1] /= s
end

# μ = μ̄ + K * resid
@inbounds for i in 1:n
    μ[i] = μ̄[i] + K[i,1] * resid[1]
end

clamp_partials!(μ, startcol, p_threshold)

# Joseph covariance update
@inbounds for i in 1:n, j in 1:n
    tmp_n_n[i,j] = I_n[i,j] - K[i,1] * C̄[1,j]
end

mul!(tmp_n_n2, tmp_n_n, Ω̄)
mul!(Σ, tmp_n_n2, tmp_n_n')

@inbounds for i in 1:n, j in 1:n
    Σ[i,j] += K[i,1] * Σₑ[1] * K[j,1]
end

@inbounds for j in 1:n, i in j+1:n
    Σ[i,j] = Σ[j,i]
end

return nothing
    
end
end

function observation_sarma_scalar(carg, θ₀, reg_ar, reg_ma,kl_ar,kl_ma)
    # pseudo-structure, adapt to your Cargs layout
    # e.g. carg may contain lagged y-part and lagged e-part
    return θ₀ + dot(carg[1:kl_ar], reg_ar) + dot(carg[kl_ar+1:kl_ar+kl_ma], reg_ma)
end

function compute_resid_sarma!(resid, y, reg_ar, reg_ma, Cargs, θ₀,kl_ar, kl_ma)
    @inbounds for j in eachindex(y)
        μhat = observation_sarma_scalar(Cargs[j], θ₀, reg_ar, reg_ma,kl_ar,kl_ma)
        resid[j] = y[j] - μhat
    end
    return nothing
end