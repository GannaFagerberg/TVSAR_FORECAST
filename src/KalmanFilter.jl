function kalmanfilter_update_IEKF_seq!(μ::V, Σ::M, μ̄::V, Ω̄::M, u, y::V, A, B, Cargs, Σₑ::AbstractVector, γ::Real, ωₘ::Union{Nothing,AbstractVector}, ωₛ::Union{Nothing,AbstractVector}, max_iterations::Int, resid_check::Bool, ::Val{MODE}, ws::IEKFWorkspace; cache::SARMARegCache, ztrans::AbstractString="partials", clipped_partials::Bool=false, INTERCEPT::Bool=false, p_threshold::Float64=Inf, startcol::Int, negative_signs::Bool = true ) where { MODE, V<:StridedVector, M<:StridedMatrix }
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
        # compute regression terms ψ(θ)
        θ₀ = INTERCEPT ? μ̄[1] : zero(eltype(μ̄))
        θ_work = INTERCEPT ? μ̄[startcol:end] : μ̄
        MultiSARMAtoReg_cached!(reg_terms,θ_work,cache;ztrans=ztrans,negative_signs=negative_signs)
        # Jacobian
        jacobian_C_fast!(C̄,reg_terms,Jg,μ̄,Cargs,cache,INTERCEPT=INTERCEPT,ztrans=ztrans,startcol=startcol,negative_signs=negative_signs)
        if INTERCEPT
            @assert all(C̄[:, 1] .== 1.0)
        end
        # residuals: y − h(μ̄)
        compute_resid!(resid, y, reg_terms, Cargs, θ₀)
        # CASE 1: sequential EKF for grouped observations
        if ny > 1
        ekf_update_sequential_diagR2!(μ,Σ,μ̄, Ω̄, C̄,resid,Σₑ,ws;joseph = false)
        clamp_partials!(μ, startcol, p_threshold)
        return nothing
    end
    # CASE 2: scalar fallback (ny == 1)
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


function ekf_update_sequential_diagR2!(μ, Σ, μ̄, Ω̄, C̄, resid, Rdiag, ws; joseph::Bool = true )
    n  = length(μ̄)
    ny = length(resid)
    v        = ws.v
    δμ       = ws.δμ
    tmp_n_n  = ws.tmp_n_n
    tmp_n_n2 = ws.tmp_n_n2
    I_n      = ws.I_n
    copyto!(μ, μ̄)
    copyto!(Σ, Ω̄)
    fill!(δμ, zero(eltype(μ)))
    @inbounds for j in 1:ny
        rj = Rdiag[j]
        # innovation: ν_j = resid[j] - c_j'*(μ-μ̄)
        cjδ = zero(eltype(μ))
        @simd for k in 1:n
            cjδ += C̄[j,k] * δμ[k]
        end
        ν = resid[j] - cjδ
        # v = Σ * c_j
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


function kalmanfilter_update_sarma!(μ::V, Σ::M, μ̄::V, Ω̄::M, u, y::V, A, B, Cargs, Σₑ::AbstractVector, γ::Real, ωₘ::Union{Nothing,AbstractVector}, ωₛ::Union{Nothing,AbstractVector}, max_iterations::Int, resid_check::Bool, ::Val{MODE}, ws_ar::IEKFWorkspace, ws_ma::IEKFWorkspace, ws_sarma::IEKFWorkspace,; cache_ar::SARMARegCache, cache_ma::SARMARegCache, ztrans::AbstractString="partials", clipped_partials::Bool=false, INTERCEPT::Bool=false, p_threshold::Float64=Inf, startcol::Int, ar_cols, ma_cols, nar_inter, kl_ar::Int, kl_ma::Int ) where {MODE,V<:StridedVector,M<:StridedMatrix}
    n  = length(μ̄)
    ny = length(y)
    C̄ = zeros(ny, n)
    C_ar   = ws_ar.C̄
    reg_ar = ws_ar.reg_terms
    Jg_ar  = ws_ar.Jg
    C_ma   = ws_ma.C̄
    reg_ma = ws_ma.reg_terms
    Jg_ma  = ws_ma.Jg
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
        # compute regression terms ψ(θ)
        θ₀ = INTERCEPT ? μ̄[1] : zero(eltype(μ̄))
        θ_ar = view(μ̄, ar_cols)
        θ_ma = view(μ̄, ma_cols)
        MultiSARMAtoReg_cached!(reg_ar,θ_ar,cache_ar;ztrans = ztrans,negative_signs = true)
        MultiSARMAtoReg_cached!(reg_ma,θ_ma,cache_ma;ztrans = ztrans,negative_signs = false)
        # Jacobian
        θ_ar_input = INTERCEPT ? [θ₀; θ_ar] : θ_ar
        jacobian_C_fast!(C_ar,reg_ar,Jg_ar,θ_ar_input,[view(cargsj, 1:kl_ar) for cargsj in Cargs],cache_ar,INTERCEPT = INTERCEPT,ztrans = ztrans,startcol=  startcol,negative_signs = true)
        jacobian_C_fast!(C_ma,reg_ma,Jg_ma,θ_ma,[view(cargsj, kl_ar+1:kl_ar+kl_ma) for cargsj in Cargs],cache_ma,INTERCEPT = false,ztrans = ztrans,startcol=  startcol,negative_signs = false)
        fill!(C̄, 0.0)
        @views C̄[:, 1:nar_inter] .= C_ar
        @views C̄[:, ma_cols] .= C_ma
        # residuals: y − h(μ̄)
        compute_resid_sarma!(resid, y, reg_ar, reg_ma, Cargs, θ₀,kl_ar,kl_ma)
        # CASE 1: sequential EKF for grouped observations
    if ny > 1
        ekf_update_sequential_diagR2!(μ,Σ,μ̄,Ω̄,C̄,resid,Σₑ,ws_sarma;joseph = false)
        clamp_partials!(μ, startcol, p_threshold)
    return nothing
end
# CASE 2: scalar fallback (ny == 1)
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
