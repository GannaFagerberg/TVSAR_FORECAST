# SeasonalSV.jl
# Include inside TVSAR_FORECAST after DSPSampler.jl.
# log measurement variance at observation t = h[cld(t,g)] + F[t,:]'*gamma.
# h is the stochastic measurement log-variance, NOT its innovation log-variance.
using LinearAlgebra
using Random

"""Fourier design at original observation frequency, without an intercept.
first_t must use the same time origin for estimation and future observations.
K=0 returns an N-by-0 design (seasonality disabled).
"""
function build_sv_fourier(N::Integer, period::Real, K::Integer; first_t::Integer=1)
    N >= 0 || throw(ArgumentError("N must be nonnegative"))
    isfinite(period) && period > 0 || throw(ArgumentError("period must be positive"))
    K >= 0 || throw(ArgumentError("K must be nonnegative"))
    2*K < period || throw(ArgumentError("harmonics must be below Nyquist frequency"))
    F = Matrix{Float64}(undef, N, 2*K)
    for k in 1:K, t in 1:N
        phase = 2*k*mod(first_t+t-1, period)/period
        F[t,2*k-1] = cospi(phase)
        F[t,2*k] = sinpi(phase)
    end
    return F
end

"""Compute deterministic seasonal log-variance f = F*gamma in place."""
function compute_sv_seasonality!(f::AbstractVector, F::AbstractMatrix, gamma::AbstractVector)
    @assert size(F) == (length(f), length(gamma))
    if isempty(gamma)
        fill!(f, 0.0)
    else
        mul!(f, F, gamma)
    end
    return f
end

"""One conditional seasonal-coefficient update under the existing log-chi-square mixture.
Draw fresh observation-level allocations given current h and gamma, then draw
 gamma ~ N(Q^{-1}b,Q^{-1}) with independent N(0,prior_sd^2) priors.
 h contains one stochastic measurement log-variance per block (g=1 allowed).
No intercept in F: the volatility level belongs to h.
"""
function update_sv_seasonality!(gamma::AbstractVector, residuals, h::AbstractVector,
                               F::AbstractMatrix, mixLogχ²₁, m, v;
                               g::Int=1, prior_sd::Real=1.0,
                               offsetSV::Real=eps(Float64))
    N = length(residuals)
    p = length(gamma)
    @assert N > 0 && g > 0 && length(h) == cld(N,g)
    @assert size(F) == (N,p)
    isempty(gamma) && return gamma
    @assert isfinite(prior_sd) && prior_sd > 0
    @assert isfinite(offsetSV) && offsetSV > 0
    @assert all(isfinite,residuals) && all(isfinite,h) && all(isfinite,gamma)
    @assert length(m) == length(v) && all(isfinite,v) && all(>(0),v)

    y = Vector{Float64}(undef,N)
    hfull = F*gamma
    for t in 1:N
        y[t] = 2*log(hypot(residuals[t],sqrt(offsetSV)))
        hfull[t] += h[cld(t,g)]
    end
    S = UpdateMixAlloc(y,hfull,mixLogχ²₁)

    Q = Matrix{Float64}(LinearAlgebra.I,p,p) ./ prior_sd^2
    b = zeros(p)
    for t in 1:N
        w = inv(v[S[t]])
        r = y[t] - m[S[t]] - h[cld(t,g)]
        for j in 1:p
            b[j] += w*F[t,j]*r
            for k in 1:j
                Q[k,j] += w*F[t,k]*F[t,j]
            end
        end
    end
    C = cholesky(Symmetric(Q,:U))
    gamma .= (C \ b) + (C.U \ randn(p))
    return gamma
end

"""Reconstruct individual-observation SD, without a group-size scaling."""
function expand_seasonal_sv_sd!(sigma_e, h::AbstractVector, f::AbstractVector, g::Int)
    @assert g > 0 && length(h) == cld(length(f),g)
    @assert length(sigma_e) == length(f)
    for t in 1:length(f)
        sigma_e[t] = exp((h[cld(t,g)] + f[t])/2)
    end
    return sigma_e
end
