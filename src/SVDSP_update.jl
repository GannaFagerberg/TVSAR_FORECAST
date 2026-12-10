#UpdateErrorVolatility_DSP
#update_dsp_sv_h

### SV DSP (refactored, faster, same API/outputs)
#using LinearAlgebra
#using SparseArrays
#using BandedMatrices

# assumes you already have:
# - PDSparseMat
# - MvNormalCanon
# - UpdateMixAlloc!
# - Updateξ, Updateϕ, Updateμ
# - mixLogχ²₁, postDist etc.

# ---------------------------
# Workspace cache for RW1
# ---------------------------
# -------------------------------------------------------
# Preallocated SV workspace
# Key: (T, differencing order)
# -------------------------------------------------------

const _SV_CACHE_VEC_H0 = Dict{Tuple{Int, Int}, NamedTuple}()

@inline function _get_ws_h0(T::Int, diff_order::Int = 1)

    @assert T > 0
    @assert diff_order in (1, 2)

    get!(_SV_CACHE_VEC_H0, (T, diff_order)) do

        T̃ = T + diff_order

        (
            diagQ = zeros(Float64, T̃),
            offQ  = zeros(Float64, T̃ - 1),

            offQ2 = zeros(
                Float64,
                diff_order == 2 ? T̃ - 2 : 0
            ),

            ℓ     = zeros(Float64, T̃),
            invx  = zeros(Float64, T),
            invv  = zeros(Float64, T)
        )

    end
end

# -------------------------------------------------------
# Preallocated workspace for DSP log-variance update
# Keyed by T
# -------------------------------------------------------

const _SV_CACHE_VEC_H = Dict{Int, NamedTuple}()

@inline function _get_ws_h(T::Int)

    @assert T > 0

    get!(_SV_CACHE_VEC_H, T) do
        (
            main = zeros(Float64, T),
            sub  = zeros(Float64, T - 1),
            x    = zeros(Float64, T),
            lh̃   = zeros(Float64, T)
        )
    end
end

# -------------------------------------------------------
# Preallocated workspace for DSP-SV Gibbs update
# -------------------------------------------------------

const _SV_CACHE_DSP = Dict{Int, NamedTuple}()

@inline function _get_ws_dsp(T::Int)

    @assert T > 0

    get!(_SV_CACHE_DSP, T) do
        (
            Ỹ = zeros(Float64, T),
            mS = zeros(Float64, T),
            vS = zeros(Float64, T)
        )
    end

end


function Update_h_RW1_FFBS(
    ỹ, m, v, ξ;
    σ²ₙ = 1.0,
    m̄₀ = -15.0,
    σ̄₀ = 3.0
)

    T = length(ỹ)

    @assert T > 0
    @assert length(m) == T
    @assert length(v) == T
    @assert length(ξ) == T

    @assert isfinite(σ²ₙ) && σ²ₙ > 0
    @assert isfinite(σ̄₀) && σ̄₀ > 0
    @assert isfinite(m̄₀)

    # Filtered moments, including hstar_0
    a = Vector{Float64}(undef, T + 1)
    C = Vector{Float64}(undef, T + 1)

    q = Vector{Float64}(undef, T)

    a[1] = m̄₀
    C[1] = σ̄₀^2

    ####################################################
    # Forward filtering
    ####################################################

    @inbounds for t in 1:T

        @assert isfinite(ξ[t]) && ξ[t] > 0
        @assert isfinite(v[t]) && v[t] > 0
        @assert isfinite(ỹ[t])
        @assert isfinite(m[t])

        q[t] = σ²ₙ / ξ[t]

        @assert isfinite(q[t]) && q[t] > 0

        # Predicted variance
        R = C[t] + q[t]

        # Observation forecast variance
        F = R + v[t]

        @assert isfinite(F) && F > 0

        # Kalman gain
        K = R / F

        # Adjusted observation
        z = ỹ[t] - m[t]

        # Filtered mean
        a[t+1] = a[t] + K * (z - a[t])

        # Stable filtered variance
        C[t+1] = (R / F) * v[t]

        @assert isfinite(a[t+1])
        @assert isfinite(C[t+1]) && C[t+1] >= 0
    end

    ####################################################
    # Backward sampling
    ####################################################

    hstar = Vector{Float64}(undef, T + 1)

    hstar[end] =
        a[end] + sqrt(C[end]) * randn()

    @inbounds for t in T:-1:1

        R = C[t] + q[t]

        J = C[t] / R

        # Stable backward conditional mean
        μ = a[t] + J * (hstar[t+1] - a[t])

        # Stable backward conditional variance
        V = J * q[t]

        @assert isfinite(μ)
        @assert isfinite(V) && V >= 0

        hstar[t] = μ + sqrt(V) * randn()
    end

    return hstar
end

# -------------------------------------------------------
# Main function (same signature/returns)
# -------------------------------------------------------
function UpdateErrorVolatility_DSP(
    errors, h̄, hstar, h̃, ξ̄, ϕ̄, μ̄,
    ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
    mixLogχ²₁, postDist, m, v, Ssv, σ02;
    σ̄²ₙ = 1.0,
    d_order = 1,
    offsetSV = eps()
)

    # -------------------------------------------------------
    # Dimensions and input checks
    # -------------------------------------------------------
    T = length(errors)

    @assert d_order in (1, 2)
    @assert length(hstar) == T + d_order
    @assert length(h̄) == T
    @assert σ02 > 0
    @assert σ̄²ₙ > 0
    @assert offsetSV > 0

    # -------------------------------------------------------
    # 1. Log-squared measurement errors
    # -------------------------------------------------------
    ȳstar = similar(errors, Float64)

    #@inbounds @simd for i in eachindex(errors)
       # ȳstar[i] = log(errors[i]^2 + offsetSV)
    #end

    sqrt_offset = sqrt(offsetSV)
    @inbounds for i in eachindex(errors)
        e = errors[i]
        @assert isfinite(e) "Nonfinite measurement residual at t=$i: $e"
        ȳstar[i] = 2.0 * log(hypot(e, sqrt_offset))
        @assert isfinite(ȳstar[i]) "Nonfinite log-squared residual at t=$i"
    end

    # -------------------------------------------------------
    # 2. Mixture allocation for log χ²₁
    # -------------------------------------------------------
    @views h_prev = hstar[(d_order + 1):end]

    s̄ = UpdateMixAlloc(
        ȳstar,
        h_prev,
        mixLogχ²₁
    )

    # -------------------------------------------------------
    # 3. Update log measurement variance
    #
    # Δᵈ hstar_t ~ N(0, exp(h̄_t))
    # -------------------------------------------------------
    #precision = exp.(clamp.(-h̄, -700.0, 700.0))
    @assert all(isfinite, h̄) "Nonfinite DSP log-variance"
    precision = exp.(-h̄)

    @assert all(isfinite, precision) "Nonfinite SV precision"
    @assert all(>(0), precision) "Nonpositive SV precision"
    #- σ̄₀^2 / 2
    hstar = try

    Update_h_with_h0(
            ȳstar,
            m[s̄],
            v[s̄],
            precision;
            σ²ₙ = 1.0,
            m̄₀ = log(σ02),
            σ̄₀ = 0.5,
            diff_order = d_order
        )

    catch err

        @error "SVDSP update failed" exception=err

        @show extrema(errors)
        @show extrema(ȳstar)
        @show extrema(h̄)
        @show extrema(precision)
        @show extrema(v[s̄])
        @show extrema(hstar)
        @show ϕ̄
        @show μ̄
        @show σ02

        rethrow()
    end

    # -------------------------------------------------------
    # 4. Compute volatility innovations
    # -------------------------------------------------------
    if d_order == 1
        omega = diff(hstar)
    else
        omega = diff(diff(hstar))
    end

    # -------------------------------------------------------
    # 5. Update DSP governing volatility innovations
    # -------------------------------------------------------
    h̄, h̃, Ssv, ξ̄, ϕ̄, μ̄ = update_dsp_sv_h(
        omega, Ssv, h̄, h̃, ξ̄, ϕ̄, μ̄,
        ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀,
        mixLogχ²₁, vec(m), vec(v), postDist;
        offset = eps(),
        α = 1/2,
        β = 1/2,
        σ²ₙ = σ̄²ₙ,
        
    )

    # -------------------------------------------------------
    # Return updated states and parameters
    # -------------------------------------------------------
    return hstar, h̄, h̃, Ssv, ξ̄, ϕ̄, μ̄
end

# -------------------------------------------------------
# Update log measurement variance, including initial states
#
# RW1: hstar = (h*_0, h*_1, ..., h*_T)
# RW2: hstar = (h*_{-1}, h*_0, h*_1, ..., h*_T)
#
# Preallocated workspace for both RW1 and RW2
# -------------------------------------------------------

function Update_h_with_h0(
    ỹ, m, v, ξ;
    σ²ₙ = 1.0,
    m̄₀ = -15.0,
    σ̄₀ = 3.0,
    diff_order::Int = 1
)

    # -------------------------------------------------------
    # 1. Dimensions and input validation
    # -------------------------------------------------------

    T = length(ỹ)

    @assert T > 0
    @assert diff_order in (1, 2)
    @assert length(m) == T
    @assert length(v) == T
    @assert length(ξ) == T

    @assert isfinite(σ²ₙ) && σ²ₙ > 0
    @assert isfinite(σ̄₀) && σ̄₀ > 0
    @assert isfinite(m̄₀)

    # =======================================================
    # NEW: Numerically stable FFBS sampler for RW1
    # =======================================================

    if diff_order == 1

        return Update_h_RW1_FFBS(
            ỹ, m, v, ξ;
            σ²ₙ = σ²ₙ,
            m̄₀ = m̄₀,
            σ̄₀ = σ̄₀
        )

    end

    # =======================================================
    # END OF NEW BLOCK
    # =======================================================

    T̃ = T + diff_order

    # -------------------------------------------------------
    # 2. Retrieve preallocated workspace
    # -------------------------------------------------------

    ws = _get_ws_h0(T, diff_order)

    main = ws.diagQ
    sub1 = ws.offQ
    sub2 = ws.offQ2

    ℓ    = ws.ℓ
    invx = ws.invx
    invv = ws.invv
    # -------------------------------------------------------
    # 3. Innovation and observation precisions
    #
    # Innovation variance: σ²ₙ / ξ_t
    # Observation variance: v_t
    # -------------------------------------------------------

    @inbounds for t in 1:T

        @assert isfinite(ξ[t]) && ξ[t] > 0
        @assert isfinite(v[t]) && v[t] > 0
        @assert isfinite(ỹ[t])
        @assert isfinite(m[t])

        invx[t] = ξ[t] / σ²ₙ
        invv[t] = 1.0 / v[t]

        @assert isfinite(invx[t]) && invx[t] > 0
        @assert isfinite(invv[t])

    end

    # -------------------------------------------------------
    # 4. Initial state prior
    # -------------------------------------------------------

    prior_precision = 1.0 / σ̄₀^2
    prior_linear = m̄₀ * prior_precision

    # -------------------------------------------------------
    # 5. Construct posterior precision matrix
    # -------------------------------------------------------

    if diff_order == 1

        # ===================================================
        # RW1: Tridiagonal precision matrix
        #
        # h*_t - h*_{t-1} ~ N(0, σ²ₙ / ξ_t)
        # ===================================================

        # ---------------------------------------------------
        # Random walk contribution
        #
        # Every element is overwritten:
        # no fill! operations required
        # ---------------------------------------------------

        main[1] = invx[1] + prior_precision

        @inbounds for i in 2:T
            main[i] = invx[i-1] + invx[i]
        end

        main[T̃] = invx[T]

        @inbounds @simd for i in 1:T
            sub1[i] = -invx[i]
        end

        # ---------------------------------------------------
        # Initial state prior
        # ---------------------------------------------------

        ℓ[1] = prior_linear

        # ---------------------------------------------------
        # Observation contribution
        # ---------------------------------------------------

        @inbounds for t in 1:T

            main[t+1] += invv[t]

            ℓ[t+1] = invv[t] * (ỹ[t] - m[t])

        end

        # ---------------------------------------------------
        # Sparse symmetric tridiagonal precision
        # ---------------------------------------------------

        Q = spdiagm(
            -1 => sub1,
             0 => main,
             1 => sub1
        )

    else

        # ===================================================
        # RW2: Pentadiagonal precision matrix
        #
        # h*_t - 2h*_{t-1} + h*_{t-2}
        #     ~ N(0, σ²ₙ / ξ_t)
        # ===================================================

        # ---------------------------------------------------
        # Reset buffers because contributions accumulate
        # ---------------------------------------------------

        fill!(main, 0.0)
        fill!(sub1, 0.0)
        fill!(sub2, 0.0)

        # ---------------------------------------------------
        # Random walk contribution
        #
        # Each innovation contributes:
        #
        #         [  1  -2   1 ]
        # w_t  ×  [ -2   4  -2 ]
        #         [  1  -2   1 ]
        # ---------------------------------------------------

        @inbounds for t in 1:T

            w = invx[t]

            main[t]   += w
            main[t+1] += 4.0 * w
            main[t+2] += w

            sub1[t]   += -2.0 * w
            sub1[t+1] += -2.0 * w

            sub2[t]   += w

        end

        # ---------------------------------------------------
        # Independent priors on h*_{-1} and h*_0
        # ---------------------------------------------------

        main[1] += prior_precision
        main[2] += prior_precision

        ℓ[1] = prior_linear
        ℓ[2] = prior_linear

        # ---------------------------------------------------
        # Observation contribution
        # ---------------------------------------------------

        @inbounds for t in 1:T
            main[t+2] += invv[t]
            ℓ[t+2] = invv[t] * (ỹ[t] - m[t])
        end

        # ---------------------------------------------------
        # Sparse symmetric pentadiagonal precision
        # ---------------------------------------------------

        Q = spdiagm(
            -2 => sub2,
            -1 => sub1,
             0 => main,
             1 => sub1,
             2 => sub2
        )

    end

    # -------------------------------------------------------
    # 6. Joint Gaussian draw
    #
    # hstar | ⋅ ~ N(Q⁻¹ℓ, Q⁻¹)
    # -------------------------------------------------------

    return rand(MvNormalCanon(ℓ, PDSparseMat(Q)))

end

# -------------------------------------------------------
# Backward-compatible RW1 update
# -------------------------------------------------------

function Update_h_with_h0_ref(
    ỹ, m, v, ξ;
    σ²ₙ = 1.0,
    m̄₀ = -15.0,
    σ̄₀ = 3.0
)

    return Update_h_with_h0(
        ỹ, m, v, ξ;
        σ²ₙ = σ²ₙ,
        m̄₀ = m̄₀,
        σ̄₀ = σ̄₀,
        diff_order = 1
    )

end

# -------------------------------------------------------
# Update h in SV block
#
# Centered representation:
#
# h̃_t = h_t - μ
# h̃_t = ϕ h̃_{t-1} + η_t
# η_t ~ N(0, σ²ₙ / ξ_t)
#
# Preallocated workspace
# -------------------------------------------------------

function UpdateH_sv(
    ỹ, m, v, ξ, ϕ, μ;
    σ²ₙ = 1.0
)

    # -------------------------------------------------------
    # 1. Dimensions and input validation
    # -------------------------------------------------------

    T = length(ỹ)

    @assert T > 0
    @assert length(m) == T
    @assert length(v) == T
    @assert length(ξ) == T

    @assert isfinite(σ²ₙ) && σ²ₙ > 0
    @assert isfinite(ϕ) && abs(ϕ) < 1
    @assert isfinite(μ)

    # -------------------------------------------------------
    # 2. Retrieve preallocated workspace
    # -------------------------------------------------------

    ws = _get_ws_h(T)

    main = ws.main
    sub  = ws.sub
    x    = ws.x
    lh̃   = ws.lh̃

    # -------------------------------------------------------
    # 3. Innovation precisions and canonical linear term
    #
    # Innovation precision:
    # x_t = ξ_t / σ²ₙ
    #
    # Observation equation:
    # ỹ_t - m_t - μ = h̃_t + ε_t
    # ε_t ~ N(0, v_t)
    # -------------------------------------------------------

    invσ²ₙ = 1.0 / σ²ₙ

    @inbounds for t in 1:T

        @assert isfinite(ξ[t]) && ξ[t] > 0
        @assert isfinite(v[t]) && v[t] > 0
        @assert isfinite(ỹ[t])
        @assert isfinite(m[t])

        x[t] = ξ[t] * invσ²ₙ

        r = 1.0 / v[t]

        @assert isfinite(x[t]) && x[t] > 0
        @assert isfinite(r) && r > 0

        main[t] = r + x[t]

        lh̃[t] = r * (ỹ[t] - m[t] - μ)

    end

    # -------------------------------------------------------
    # 4. AR(1) precision contributions
    #
    # Every element of main and lh̃ has already
    # been overwritten.
    #
    # No fill! operations required.
    # -------------------------------------------------------

    ϕ² = ϕ * ϕ

    @inbounds @simd for t in 1:T-1

        main[t] += ϕ² * x[t+1]

        sub[t] = -ϕ * x[t+1]

    end

    # -------------------------------------------------------
    # 5. Sparse symmetric tridiagonal precision
    # -------------------------------------------------------

    Qh̃ = PDSparseMat(
        spdiagm(
            -1 => sub,
             0 => main,
             1 => sub
        )
    )

    # -------------------------------------------------------
    # 6. Sample centered states
    #
    # h̃ | ⋅ ~ N(Qh̃⁻¹ lh̃, Qh̃⁻¹)
    # -------------------------------------------------------

    H = rand(MvNormalCanon(lh̃, Qh̃))

    # -------------------------------------------------------
    # 7. Transform back to original parameterization
    #
    # h_t = h̃_t + μ
    # -------------------------------------------------------

    H .+= μ

    return H

end

# -------------------------------------------------------
# SV DSP update step
#
# Same signature and return values
# Preallocated intermediate workspace
# -------------------------------------------------------

function update_dsp_sv_h(
    ν, S, H, H̃, ξ, ϕ, μ,
    ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
    mixLogχ²₁, m, v, postDist;
    offset = eps(),
    α = 1/2,
    β = 1/2,
    σ²ₙ = 1.0,
    δ = 0.00
)

    # -------------------------------------------------------
    # 1. Dimensions and input validation
    # -------------------------------------------------------

    T = length(ν)

    @assert T > 0
    @assert length(H) == T
    @assert length(H̃) == T
    @assert length(ξ) == T

    @assert length(m) == length(v)

    @assert isfinite(offset) && offset > 0
    @assert isfinite(σ²ₙ) && σ²ₙ > 0

    @assert isfinite(ϕ) && abs(ϕ) < 1
    @assert isfinite(μ)

    @assert α > 0
    @assert β > 0

    # -------------------------------------------------------
    # 2. Retrieve preallocated workspace
    # -------------------------------------------------------
    ws = _get_ws_dsp(T)
    Ỹ = ws.Ỹ
    mS = ws.mS
    vS = ws.vS
    # -------------------------------------------------------
    # 3. Log-squared volatility innovations
    # log(ν_t²) = h_t + log(χ²₁)
    # -------------------------------------------------------
    @inbounds for t in 1:T
        @assert isfinite(ν[t])
        Ỹ[t] = log(ν[t]^2 + offset)
    end
    # -------------------------------------------------------
    # 4. Mixture allocation
    # Condition directly on the current log-variance H
    # -------------------------------------------------------
    S = UpdateMixAlloc(Ỹ,H, mixLogχ²₁)
    @assert length(S) == T
    # -------------------------------------------------------
    # 5. Mixture-specific means and variances
    # Populate preallocated vectors rather than
    # allocating m[S] and v[S]
    # -------------------------------------------------------
    for t in 1:T
        s = S[t]
        mS[t] = m[s]
        vS[t] = v[s]
    end
    # -------------------------------------------------------
    # 6. Update latent log-variance path
    #
    # Ỹ_t - mS_t = h_t + ε_t
    # ε_t ~ N(0, vS_t)
    #
    # h_t = μ + ϕ(h_{t-1} - μ) + η_t
    # η_t ~ N(0, σ²ₙ / ξ_t)
    # -------------------------------------------------------
    H = UpdateH_sv( Ỹ,mS,vS,ξ,ϕ, μ; σ²ₙ = σ²ₙ)
    ξ = Updateξ_sv(H,ϕ,σ²ₙ,μ,α,β;δ = δ)#Update Pólya–Gamma auxiliary variables
    ϕ = Updateϕ(H,ξ,μ,σ²ₙ,ϕ₀,κ₀)#Update AR(1) persistence parameter ϕ
    μ = Updateμ(H,ξ,ϕ,σ²ₙ,m₀,σ₀) #Update long-run mean μ
    H̃ = H .- μ #H̃_t = H_t - μ
    return H, H̃, S, ξ, ϕ, μ
end

# -------------------------------------------------------
# Pólya–Gamma update with Gaussian shoulders
#
# Symmetric Z-distributed standardized innovations:
#
# η₁ = (y₁ - μ) / σₙ
# ηₜ = (yₜ - μ - ϕ(yₜ₋₁ - μ)) / σₙ
#
# λₜ | ηₜ ~ PG(α + β, ηₜ)
# ξₜ = λₜ + δ
# -------------------------------------------------------

function Updateξ_sv(
    y, ϕ, σ²ₙ, μ, α, β;
    δ = 0.00
)

    # -------------------------------------------------------
    # 1. Dimensions and input validation
    # -------------------------------------------------------

    T = length(y)

    @assert T > 0
    @assert isfinite(σ²ₙ) && σ²ₙ > 0
    @assert isfinite(ϕ) && abs(ϕ) < 1
    @assert isfinite(μ)
    @assert isfinite(δ) && δ >= 0

    @assert isfinite(α) && α > 0
    @assert isfinite(β) && β > 0

    # Current Gaussian conditional updates assume symmetry
    @assert α == β
    # Integer shape required by the current sampler interface
    @assert isinteger(α + β)
    b = Int(α + β)
    # -------------------------------------------------------
    # 2. Precompute inverse innovation standard deviation
    # -------------------------------------------------------
    invσₙ = 1.0 / sqrt(σ²ₙ)
    # Allocate only the returned vector
    ξ = Vector{Float64}(undef, T)
    # -------------------------------------------------------
    # 3. Initial state innovation
    # -------------------------------------------------------
    η = (y[1] - μ) * invσₙ
    @assert isfinite(η)
    ξ[1] = rand(PolyaGammaPSWSampler(b, η)) + δ
    # -------------------------------------------------------
    # 4. Remaining AR(1) innovations
    # -------------------------------------------------------
    @inbounds for t in 2:T
        η = (y[t] - μ - ϕ * (y[t-1] - μ)) * invσₙ
        @assert isfinite(η)
        ξ[t] = rand(PolyaGammaPSWSampler(b, η)) + δ
    end
    return ξ

end