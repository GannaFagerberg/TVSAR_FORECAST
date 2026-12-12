

function FFBSx(U, y_g, A, B, Cargs, Σₑ, Σₙ, μ₀, Σ₀, max_iterations, α_ukf, β_ukf, κ_ukf, ws;
    resid_check::Bool = true, mode::Symbol = :iekf, startcol = startcol,
    INTERCEPT::Bool = true, negative_signs::Bool = true,
    cache::SARMARegCache, ztrans::AbstractString = "partials",
    clipped_partials::Bool = false, p_threshold::Float64 = Inf,
    intercept_dynamics::Union{Symbol,Nothing} = nothing,
    scaled::Bool = false, Sdiag = nothing,
    filter_only::Bool = false, return_filtering::Bool = false)

    # Dimensions
    T = size(y_g, 1)
    n = length(μ₀)
    ny = length(y_g[1])
    q = size(U, 2)

    staticA     = ndims(A) != 3
    staticΣₙ    = !(ndims(Σₙ) == 3 || eltype(Σₙ) <: PDMat)
    staticCargs = !(Cargs isa Vector)

    # UT weights
    use_sigma = mode in (:iukf, :iukfl, :iplf, :diplf)
    if use_sigma
        λ = α_ukf^2 * (n + κ_ukf) - n
        ωₘ = [λ/(n + λ); ones(2*n)/(2*(n + λ))]
        ωₛ = [λ/(n + λ) + (1 - α_ukf^2 + β_ukf); ωₘ[2:end]]
        γ = sqrt(n + λ)
    else
        ωₘ = ωₛ = nothing
        γ = 0.0
    end

    # Initialization and buffers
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

    At = A
    KG_buf   = zeros(n, n)
    tmp_vec  = zeros(n)
    tmp_mat  = zeros(n, n)
    tmp_mat2 = zeros(n, n)

    # Forward filtering
    @views @inbounds for t in 1:T

        Cargs_t = staticCargs ? Cargs : Cargs[t]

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

        # Prediction
        mul!(μ̄_buf, At, μ)
        μ̄_buf .+= B * u
        mul!(tmp_n_n, At, Σ)
        mul!(Ω̄_buf, tmp_n_n, At')

        if scaled == true
            Σₙt_scaled = copy(Σₙt)
            Σₙt_scaled[diagind(Σₙt_scaled)] .*= Sdiag
            Ω̄_buf .+= Σₙt_scaled
        else
            Ω̄_buf .+= Σₙt
        end

        # Filtering update
        kalmanfilter_update_IEKF_seq!(μ_upd, Σ_upd, μ̄_buf, Ω̄_buf, u, y, At, B, Cargs_t, Σₑ[t], γ, ωₘ, ωₛ, max_iterations, resid_check, Val(mode), ws; cache = cache, ztrans = ztrans, clipped_partials = clipped_partials, INTERCEPT = INTERCEPT, p_threshold = p_threshold, startcol = startcol, negative_signs = negative_signs)

        # Swap and store
        μ, μ_upd = μ_upd, μ
        Σ, Σ_upd = Σ_upd, Σ

        μ_filter[t, :]    .= μ
        Σ_filter[:, :, t] .= Σ
        μ_pred[t, :]      .= μ̄_buf
        Σ_pred[:, :, t]   .= Ω̄_buf
    end

    # Terminal filtering moments
    static_intercept = INTERCEPT && intercept_dynamics === :static

    if filter_only
        return copy(μ), copy(Σ)
    end

    # Backward sampling
    X = zeros(T, n)

    @views begin
        copyto!(tmp_mat, Σ_filter[:, :, T])
        @inbounds for i in 1:n
            tmp_mat[i, i] += 1e-12
        end
        Htmp = Hermitian(tmp_mat)
        FT = cholesky!(Htmp)
        randn!(tmp_vec)
        mul!(tmp_vec, FT.L, tmp_vec)
        copyto!(view(X, T, :), view(μ_filter, T, :))

        @inbounds for i in 1:n
            X[T, i] += tmp_vec[i]
        end
    end

    @inbounds for t = (T-1):-1:1
        xt    = @view X[t, :]
        xnext = @view X[t+1, :]
        μfilt = @view μ_filter[t, :]
        Σfilt = @view Σ_filter[:, :, t]
        μpred = @view μ_pred[t+1, :]
        Σpred = @view Σ_pred[:, :, t+1]

        BackwardSim!(xt, xnext, μfilt, Σfilt, μpred, Σpred, A, KG_buf, tmp_vec, tmp_mat, tmp_mat2; static_intercept = static_intercept)
    end

    # Initial state
    x0 = zeros(n)
    BackwardSim!(x0, view(X, 1, :), μ₀, Σ₀, view(μ_pred, 1, :), view(Σ_pred, :, :, 1), A, KG_buf, tmp_vec, tmp_mat, tmp_mat2; static_intercept = static_intercept)

    # Return
    if return_filtering
        return [x0'; X], copy(μ_filter[T, :]), copy(Σ_filter[:, :, T])
    else
        return [x0'; X]
    end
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

function BackwardSim!(out_x, x_next, μ_filt, Σ_filt, μ_pred_next, Σ_pred_next, A, J_buf, tmp_vec, tmp_mat, tmp_mat2; static_intercept::Bool = false )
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
            Psub = Matrix(Symmetric(view(tmp_mat, idx, idx)))
            F = eigen(Symmetric(Psub))
            tol = 100 * eps(Float64) * max(opnorm(Σ_filt), opnorm(Σ_pred_next), eps())
            minimum(F.values) >= -tol || error("Invalid backward covariance for static intercept.")
            vals = max.(F.values, 0.0)
            out_x[idx] .+= F.vectors * (sqrt.(vals) .* randn(length(idx)))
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

function BackwardSim_ref!(out_x, x_next, μ_filt, Σ_filt, μ_pred_next, Σ_pred_next, A, J_buf, tmp_vec, tmp_mat, tmp_mat2 )
    # Cholesky of predicted covariance Σ_pred_next
    Σp = Matrix(Σ_pred_next)
    @inbounds for i in 1:size(Σp,1)
        Σp[i,i] += 1e-12
    end
    Fp = cholesky!(Hermitian(Σp))
    # RTS / simulation smoother gain:
    # J = Σ_filt * A' * inv(Σ_pred_next)
    mul!(tmp_mat2, Σ_filt, A')
    ldiv!(tmp_mat, Fp, tmp_mat2')
    J_buf .= tmp_mat'
    # Backward mean:
    # μ_back = μ_filt + J*(x_next - μ_pred_next)
    @. tmp_vec = x_next - μ_pred_next
    mul!(out_x, J_buf, tmp_vec)
    @. out_x += μ_filt
    # Backward covariance:
    # Σ_back = Σ_filt - J*Σ_pred_next*J'
    mul!(tmp_mat2, J_buf, Σ_pred_next)
    mul!(tmp_mat, tmp_mat2, J_buf')
    @. tmp_mat = Σ_filt - tmp_mat
    #end
    # Draw sample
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

