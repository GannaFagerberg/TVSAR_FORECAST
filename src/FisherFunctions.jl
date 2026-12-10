function FisherInfo_full_global_gaussian(
    μ,
    σ²,
    Cargs,
    cache,
    ws;
    INTERCEPT::Bool = true,
    startcol::Int = INTERCEPT ? 2 : 1,
    ztrans::AbstractString = "partials",
    negative_signs::Bool = true
)

    Tμ = eltype(μ)
    p  = length(μ)

    FI = zeros(Tμ, p, p)

    # ----------------------------------------------------------
    # Reuse exactly the same buffers as in the IEKF
    # ----------------------------------------------------------
    C̄        = ws.C̄
    reg_terms = ws.reg_terms
    Jg        = ws.Jg

    # ----------------------------------------------------------
    # State components entering the SAR transformation
    #
    # RW intercept:
    #   μ = [c, θ_AR...],       startcol = 2
    #
    # no intercept:
    #   μ = [θ_AR...],          startcol = 1
    #
    # local-linear intercept:
    #   μ = [c, d, θ_AR...],    startcol = 3
    # ----------------------------------------------------------
    θ_work = INTERCEPT ? @view(μ[startcol:end]) : μ

    # ----------------------------------------------------------
    # Transform latent SAR states to expanded AR coefficients
    #
    # This is exactly the same transformation used in FFBSx.
    # ----------------------------------------------------------
    MultiSARMAtoReg_cached!(
        reg_terms,
        θ_work,
        cache;
        ztrans = ztrans,
        negative_signs = negative_signs
    )

    invσ² = one(Tμ) / Tμ(σ²)

    # ----------------------------------------------------------
    # Sum Fisher contributions over ALL groups / observations
    # ----------------------------------------------------------
    for t in eachindex(Cargs)

        Cargs_t = Cargs[t]

        # ------------------------------------------------------
        # Construct
        #
        #       C̄[i,:] = ∂η_{t,i} / ∂μ
        #
        # using exactly the same Jacobian routine as the IEKF.
        # ------------------------------------------------------
        jacobian_C_fast!(
            C̄,
            reg_terms,
            Jg,
            μ,
            Cargs_t,
            cache;
            INTERCEPT = INTERCEPT,
            ztrans = ztrans,
            startcol = startcol,
            negative_signs = negative_signs
        )

        ng = length(Cargs_t)

        # Only rows corresponding to observations in this group
        Cg = @view C̄[1:ng, :]

        # ------------------------------------------------------
        # Gaussian Fisher:
        #
        #    FI_t = (1/σ²) Cg' Cg
        #
        # Accumulate without constructing Cg' * Cg explicitly.
        # ------------------------------------------------------
        mul!(
            FI,
            transpose(Cg),
            Cg,
            invσ²,
            one(Tμ)
        )
    end

    return Symmetric(FI)
end

### Full local Fisher information: Gaussian TVSAR
function FisherInfo_full_local_gaussian(
    μ,
    σ²,
    t,
    Cargs,
    cache,
    ws;
    INTERCEPT::Bool = true,
    startcol::Int = INTERCEPT ? 2 : 1,
    ztrans::AbstractString = "partials",
    negative_signs::Bool = true
)

    Tμ = eltype(μ)
    p  = length(μ)

    FI = zeros(Tμ, p, p)

    # ----------------------------------------------------------
    # Reuse exactly the same buffers as in the IEKF
    # ----------------------------------------------------------
    C̄        = ws.C̄
    reg_terms = ws.reg_terms
    Jg        = ws.Jg

    # ----------------------------------------------------------
    # State components entering the SAR transformation
    #
    # RW intercept:
    #   μ = [c, θ_AR...],       startcol = 2
    #
    # no intercept:
    #   μ = [θ_AR...],          startcol = 1
    #
    # local-linear intercept:
    #   μ = [c, d, θ_AR...],    startcol = 3
    # ----------------------------------------------------------
    θ_work = INTERCEPT ? @view(μ[startcol:end]) : μ

    # ----------------------------------------------------------
    # Transform latent SAR states to expanded AR coefficients
    #
    # Exactly the same transformation as in FFBSx.
    # ----------------------------------------------------------
    MultiSARMAtoReg_cached!(
        reg_terms,
        θ_work,
        cache;
        ztrans = ztrans,
        negative_signs = negative_signs
    )

    # ----------------------------------------------------------
    # Current group only
    # ----------------------------------------------------------
    Cargs_t = Cargs[t]

    # ----------------------------------------------------------
    # Construct
    #
    #       C̄[i,:] = ∂η_{t,i} / ∂μ
    #
    # for observations belonging to group t.
    # ----------------------------------------------------------
    jacobian_C_fast!(
        C̄,
        reg_terms,
        Jg,
        μ,
        Cargs_t,
        cache;
        INTERCEPT = INTERCEPT,
        ztrans = ztrans,
        startcol = startcol,
        negative_signs = negative_signs
    )

    ng = length(Cargs_t)

    # Only rows corresponding to observations in this group
    Cg = @view C̄[1:ng, :]

    # ----------------------------------------------------------
    # Gaussian LOCAL Fisher:
    #
    #       FI_t = (1/σ²) Cg' Cg
    #
    # This is the TOTAL information in group t.
    # ----------------------------------------------------------
    invσ² = one(Tμ) / Tμ(σ²)

    mul!(
        FI,
        transpose(Cg),
        Cg,
        invσ²,
        zero(Tμ)
    )

    return Symmetric(FI)
end


### Full initial Fisher information: Gaussian TVSAR
using LinearAlgebra

### Full initial Fisher information: Gaussian TVSAR
function FisherInfo_full_initial_gaussian(
    μ,
    X,
    σ²,
    cache;
    INTERCEPT::Bool = true,
    startcol::Int = INTERCEPT ? 2 : 1,
    ztrans::AbstractString = "partials",
    negative_signs::Bool = true
)

    # ----------------------------------------------------------
    # Validate inputs
    # ----------------------------------------------------------

    @assert isfinite(σ²) && σ² > 0 "σ² must be finite and positive."
    @assert size(X, 1) > 0 "X must contain observations."

    Tμ = eltype(μ)
    p  = length(μ)

    nobs      = size(X, 1)
    nregterms = size(X, 2)

    @assert 1 <= startcol <= p + 1 "Invalid startcol."

    if INTERCEPT
        @assert startcol >= 2 "Invalid startcol with intercept."
    else
        @assert startcol == 1 "startcol must be 1 without intercept."
    end

    # ----------------------------------------------------------
    # State components entering SAR transformation
    #
    # RW intercept:
    #   μ = [c, θ_AR...]       startcol = 2
    #
    # LL intercept:
    #   μ = [c, d, θ_AR...]    startcol = 3
    #
    # No intercept:
    #   μ = [θ_AR...]          startcol = 1
    # ----------------------------------------------------------

    θ_work = INTERCEPT ?
             @view(μ[startcol:end]) :
             μ

    nsar_state = length(θ_work)

    # ----------------------------------------------------------
    # Allocate buffers
    # ----------------------------------------------------------

    # Expanded SAR coefficients
    reg_terms = zeros(Tμ, nregterms)

    # Jacobian of expanded SAR coefficients wrt latent SAR states
    #
    # Jg = ∂ reg_terms / ∂ θ_work'
    #
    Jg = zeros(Tμ, nregterms, nsar_state)

    # Jacobian of observation means wrt complete state μ
    #
    # C̄[i,:] = ∂η_i / ∂μ
    #
    C̄ = zeros(Tμ, nobs, p)

    # ----------------------------------------------------------
    # Transform latent SAR states to expanded AR coefficients
    # ----------------------------------------------------------

    MultiSARMAtoReg_cached!(
        reg_terms,
        θ_work,
        cache;
        ztrans = ztrans,
        negative_signs = negative_signs
    )

    # ----------------------------------------------------------
    # Observation-specific regressors
    # ----------------------------------------------------------

    Cargs_initial = [
        @view(X[i, :]) for i in axes(X, 1)
    ]

    # ----------------------------------------------------------
    # Construct observation Jacobian
    # ----------------------------------------------------------

    jacobian_C_fast!(
        C̄,
        reg_terms,
        Jg,
        μ,
        Cargs_initial,
        cache;
        INTERCEPT = INTERCEPT,
        ztrans = ztrans,
        startcol = startcol,
        negative_signs = negative_signs
    )

    @assert all(isfinite, C̄) "Non-finite observation Jacobian."

    # ----------------------------------------------------------
    # Total Gaussian Fisher information
    #
    # FI = (1/σ²) C̄' C̄
    # ----------------------------------------------------------

    FI = zeros(Tμ, p, p)

    invσ² = one(Tμ) / Tμ(σ²)

    mul!(
        FI,
        transpose(C̄),
        C̄,
        invσ²,
        zero(Tμ)
    )

    @assert all(isfinite, FI) "Non-finite Fisher information."

    return Symmetric(FI)
end

### Fisher-information-informed Gaussian initial state prior
function prior_t0_gaussian(
    priorparam_μ,
    κ₀,
    nparams,
    X,
    σ²,
    cache;
    INTERCEPT::Bool = true,
    startcol::Int = INTERCEPT ? 2 : 1,
    ztrans::AbstractString = "partials",
    negative_signs::Bool = true,
    ridge::Float64 = 1e-8,
    FisherInfo_initial = FisherInfo_full_initial_gaussian,
    diagnostics::Bool = false
)

    # ----------------------------------------------------------
    # Validate inputs
    # ----------------------------------------------------------

    @assert isfinite(κ₀) && κ₀ > 0 "κ₀ must be finite and positive."
    @assert isfinite(σ²) && σ² > 0 "σ² must be finite and positive."
    @assert isfinite(ridge) && ridge >= 0 "Invalid ridge."
    @assert nparams > 0 "nparams must be positive."
    @assert size(X, 1) > 0 "X must contain observations."
    @assert 1 <= startcol <= nparams + 1 "Invalid startcol."

    if INTERCEPT
        @assert isfinite(priorparam_μ) "Invalid prior intercept mean."
        @assert startcol >= 2 "Invalid startcol with intercept."
    else
        @assert startcol == 1 "startcol must be 1 without intercept."
    end

    nobs = size(X, 1)

    # ----------------------------------------------------------
    # Prior mean
    #
    # RW intercept:
    #   μ₀ = [priorparam_μ, 0, ..., 0]
    #
    # LL intercept:
    #   μ₀ = [priorparam_μ, 0, 0, ..., 0]
    #
    # No intercept:
    #   μ₀ = [0, ..., 0]
    # ----------------------------------------------------------

    μ₀ = zeros(Float64, nparams)

    if INTERCEPT
        μ₀[1] = priorparam_μ
    end

    # ----------------------------------------------------------
    # Total initial Fisher information
    #
    # FI = (1/σ²) Σ_i C_i' C_i
    # ----------------------------------------------------------

    FI = FisherInfo_initial(
        μ₀,
        X,
        σ²,
        cache;
        INTERCEPT = INTERCEPT,
        startcol = startcol,
        ztrans = ztrans,
        negative_signs = negative_signs
    )

    # ----------------------------------------------------------
    # Average Fisher information per observation
    #
    # FI_bar = FI / nobs
    # ----------------------------------------------------------

    FI_bar = if FI isa AbstractVector
        Matrix(Diagonal(FI ./ nobs))
    else
        Matrix(FI) ./ nobs
    end

    @assert size(FI_bar) == (nparams, nparams) (
        "Fisher information dimension does not match state dimension."
    )

    @assert all(isfinite, FI_bar) (
        "Non-finite average Fisher information."
    )

    # ----------------------------------------------------------
    # Diagnostics before regularization
    # ----------------------------------------------------------

    if diagnostics

        println("\nInitial Fisher information diagnostics")
        println("--------------------------------------")

        @show nobs
        @show κ₀
        @show nparams
        @show μ₀
        @show ridge

        @show diag(FI_bar)
        @show eigvals(Symmetric(FI_bar))
        @show rank(FI_bar)
        @show cond(FI_bar)

    end

    # ----------------------------------------------------------
    # Numerical regularization
    #
    # FI_bar_reg = FI_bar + ridge * I
    # ----------------------------------------------------------

    if ridge > 0.0

        @inbounds for k in axes(FI_bar, 1)
            FI_bar[k, k] += ridge
        end

    end

    # ----------------------------------------------------------
    # Fisher-informed prior precision
    #
    # Q₀ = κ₀ * FI_bar_reg
    # ----------------------------------------------------------

    Q₀ = Symmetric(κ₀ .* FI_bar)

    # ----------------------------------------------------------
    # Cholesky factorization
    #
    # Q₀ = L₀ * L₀'
    #
    # Also verifies positive definiteness.
    # ----------------------------------------------------------

    F₀ = cholesky(Q₀; check = true)

    # ----------------------------------------------------------
    # Fisher-informed prior covariance
    #
    # Σ₀ = Q₀⁻¹
    #
    #    = (1/κ₀) * FI_bar_reg⁻¹
    # ----------------------------------------------------------

    Σ₀ = Hermitian(inv(F₀))

    # ----------------------------------------------------------
    # Prior covariance diagnostics
    # ----------------------------------------------------------

    if diagnostics

        println("\nInitial prior covariance diagnostics")
        println("------------------------------------")

        @show eigvals(Q₀)
        @show cond(Q₀)

        @show diag(Σ₀)
        @show sqrt.(diag(Σ₀))
        @show eigvals(Σ₀)

    end

    return μ₀, Σ₀
end