# GroupedGaussianSV.jl
# Include inside TVSAR_FORECAST, after DSPSampler.jl.
# Measurement model: e[b,j] | h[b] ~ N(0, exp(h[b])).
# Original-frequency SV: h_t = mu + phi*(h_{t-1}-mu) + N(0,q).
# Grouped transition uses phi^g and q*sum(phi^(2j), j=0:g-1).
# Stationary initial state; mu, phi and q remain on original-frequency scale.
# Uses the package's existing log-chi-square mixture and UpdateMixAlloc.
# No Polya-Gamma variables and no DSP in measurement volatility.

using Random
using Distributions
using LinearAlgebra

@inline function gaussian_sv_group_factor(phi::Real, g::Integer)
    g >= 1 || throw(ArgumentError("g must be positive"))
    abs(phi) < 1 || throw(DomainError(phi, "stationary phi required"))
    p2 = float(phi)^2
    a = 1.0
    term = 1.0
    for j in 2:g
        term *= p2
        a += term
    end
    return a
end

# Conditional log-posterior of ORIGINAL-frequency phi, including stationary h[1].
function gaussian_sv_logpost_phi(phi, h, mu, q, phi0, kappa0, g)
    abs(phi) < 1 || return -Inf
    q > 0 || return -Inf
    a = gaussian_sv_group_factor(phi, g)
    r = phi^g
    qg = q*a
    p0 = (1-phi^2)/q
    ll = 0.5*log(p0) - 0.5*p0*(h[1]-mu)^2
    for b in 2:length(h)
        u = h[b]-mu-r*(h[b-1]-mu)
        ll -= 0.5*(log(qg)+u^2/qg)
    end
    return ll + logpdf(Normal(phi0,kappa0),phi)
end

# Bounded slice sampler, kept independent of the coefficient DSP sampler.
function gaussian_sv_slice(logp, current; lower=-1.0, upper=1.0)
    lower < current < upper || throw(ArgumentError("phi outside slice bounds"))
    lc = logp(current)
    isfinite(lc) || error("Non-finite current SV log posterior")
    level = lc - randexp()
    L, R = lower, upper
    for attempt in 1:10000
        proposal = L + rand()*(R-L)
        logp(proposal) >= level && return proposal
        if proposal < current
            L = proposal
        else
            R = proposal
        end
    end
    error("Gaussian SV slice sampler failed to find a point")
end

# Sample x ~ N(Q^{-1}b,Q^{-1}) for tridiagonal positive definite Q.
# Explicit bidiagonal Cholesky, O(B), including B=1.
function gaussian_sv_precision_draw(d, off, b)
    B = length(d)
    l = Vector{Float64}(undef,B)
    c = Vector{Float64}(undef,B-1)
    l[1] = sqrt(d[1])
    for i in 2:B
        c[i-1] = off[i-1]/l[i-1]
        l[i] = sqrt(d[i]-c[i-1]^2)
    end
    z = Vector{Float64}(undef,B)
    z[1] = b[1]/l[1]
    for i in 2:B
        z[i] = (b[i]-c[i-1]*z[i-1])/l[i]
    end
    z .+= randn(B)
    x = similar(z)
    x[B] = z[B]/l[B]
    for i in (B-1):-1:1
        x[i] = (z[i]-c[i]*x[i+1])/l[i]
    end
    return x
end

# One Gibbs sweep under the existing log-chi-square mixture approximation.
# A short final block is allowed: observation counts affect the likelihood;
# state transition intervals remain g between consecutive block starts.
function UpdateErrorVolatility_Gaussian_grouped!(
    residuals, h, phi, mu, q,
    phi0, kappa0, m0, s0, nu0, psi0,
    mixLogχ²₁, m, v;
    g::Int,
    offsetSV = eps(Float64),
    f_sv = nothing
)
    N = length(residuals)
    @assert N > 0 && g > 0
    B = cld(N,g)
    @assert length(h) == B
    @assert all(isfinite,residuals) && all(isfinite,h)
    @assert isfinite(mu) && isfinite(q) && q > 0
    @assert abs(phi) < 1 && kappa0 > 0 && s0 > 0 && nu0 > 0 && psi0 > 0
    @assert offsetSV > 0 && all(>(0),v)

    # 1. Individual log squared residuals and mixture allocations.
    y = Vector{Float64}(undef, N)
    hfull = similar(y)

    @assert isnothing(f_sv) || length(f_sv) == N

    for t in 1:N
        y[t] = 2*log(hypot(residuals[t], sqrt(offsetSV)))

        if !isnothing(f_sv)
            y[t] -= f_sv[t]
        end

        hfull[t] = h[cld(t,g)]
    end

    S = UpdateMixAlloc(y, hfull, mixLogχ²₁)

    # Exact Gaussian aggregation conditional on mixture allocations.
    W = zeros(B)
    b = zeros(B)
    for t in 1:N
        j = cld(t,g)
        w = inv(v[S[t]])
        W[j] += w
        b[j] += w*(y[t]-m[S[t]]-mu)
    end

    # 2. Draw centered log-volatility under stationary Gaussian AR(1).
    a = gaussian_sv_group_factor(phi,g)
    r = phi^g
    qg = q*a
    d = copy(W)
    off = zeros(B-1)
    d[1] += (1-phi^2)/q
    for j in 2:B
        d[j-1] += r^2/qg
        d[j] += 1/qg
        off[j-1] = -r/qg
    end
    h .= gaussian_sv_precision_draw(d,off,b) .+ mu

    # 3. Draw original-frequency persistence, with stationary initial density.
    phi = gaussian_sv_slice(
        p -> gaussian_sv_logpost_phi(p,h,mu,q,phi0,kappa0,g),
        float(phi))
    a = gaussian_sv_group_factor(phi,g)
    r = phi^g

    # 4. Draw original-frequency Gaussian innovation variance.
    # Prior: q ~ InverseGamma(nu0/2, nu0*psi0^2/2), no truncation.
    ss = (1-phi^2)*(h[1]-mu)^2
    for j in 2:B
        u = h[j]-mu-r*(h[j-1]-mu)
        ss += u^2/a
    end
    q = rand(InverseGamma((nu0+B)/2,(nu0*psi0^2+ss)/2))

    # 5. Draw long-run log-variance mu ~ N(m0,s0^2).
    qg = q*a
    p0 = (1-phi^2)/q
    prec = inv(s0^2)+p0
    info = m0/s0^2+p0*h[1]
    c = 1-r
    for j in 2:B
        prec += c^2/qg
        info += c*(h[j]-r*h[j-1])/qg
    end
    mu = rand(Normal(info/prec,sqrt(inv(prec))))
    return h, phi, mu, q
end

# Write individual-observation SD, NOT SD / sqrt(g).
function expand_gaussian_sv_sd!(sigma_e, h, g::Int)
    @assert g > 0 && length(h) == cld(length(sigma_e),g)
    for t in eachindex(sigma_e)
        sigma_e[t] = exp(h[cld(t,g)]/2)
    end
    return sigma_e
end

# Forecast transition from ORIGINAL-frequency phi and q.
# Call once at a forecasting group boundary, not once per observation.
@inline function gaussian_sv_forecast_step(h,mu,phi,q,g::Int)
    return mu + phi^g*(h-mu) + sqrt(q*gaussian_sv_group_factor(phi,g))*randn()
end
