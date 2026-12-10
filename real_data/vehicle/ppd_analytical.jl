# ==========================================================
# GAUSSIAN MIXTURE QUANTILE
# ==========================================================

function gaussian_mixture_quantile(
    μ,
    σ,
    q;
    tol = 1e-8,
    maxiter = 100
)

    @assert 0 < q < 1
    @assert length(μ) == length(σ)
    @assert !isempty(μ)
    @assert all(isfinite, μ)
    @assert all(isfinite, σ)
    @assert all(>(0), σ)

    zq = quantile(Normal(), q)

    lo = minimum(μ .+ zq .* σ)
    hi = maximum(μ .+ zq .* σ)

    for iter in 1:maxiter

        mid = (lo + hi) / 2

        F = mean(
            cdf(Normal(), (mid - μ[k]) / σ[k])
            for k in eachindex(μ)
        )

        if hi - lo < tol
            return mid
        end

        if F < q
            lo = mid
        else
            hi = mid
        end

    end

    return (lo + hi) / 2

end


# ==========================================================
# POSTERIOR PREDICTIVE QUANTILES
# ==========================================================

# ==========================================================
# POOL POSTERIOR DRAWS ACROSS SEEDS
# ==========================================================

fitted_pooled = hcat(
    [fitted_draws[seed] for seed in available_seeds]...
)

sigma_pooled = hcat(
    [sigma_predictive[seed] for seed in available_seeds]...
)

@assert size(fitted_pooled) == size(sigma_pooled)

@show size(fitted_pooled)
@show size(sigma_pooled)

T_ppd = size(fitted_pooled, 1)

T_ppd = size(fitted_pooled, 1)

level = 0.95
α = (1 - level) / 2

lower = [
    gaussian_mixture_quantile(
        view(fitted_pooled, t, :),
        view(sigma_pooled, t, :),
        α
    )
    for t in 1:T_ppd
]

upper = [
    gaussian_mixture_quantile(
        view(fitted_pooled, t, :),
        view(sigma_pooled, t, :),
        1 - α
    )
    for t in 1:T_ppd
]

ppd_mean = vec(mean(fitted_pooled; dims = 2))

ppd_median = [
    gaussian_mixture_quantile(
        view(fitted_pooled, t, :),
        view(sigma_pooled, t, :),
        0.5
    )
    for t in 1:T_ppd
]


# ==========================================================
# OBSERVED DATA AND TIME INDEX
# ==========================================================

y_obs = log.(y_train[time_idx])
dateVec_ppd = timestamp_train[time_idx]

@assert length(y_obs) == T_ppd
@assert length(dateVec_ppd) == T_ppd


# ==========================================================
# CONSTRUCT PREDICTIVE DENSITY GRID
# ==========================================================
# Use predictive quantiles rather than extreme posterior
# draws to determine the plotting region.
# ==========================================================

padding = 0.1

ygrid_min = min(
    minimum(y_obs),
    minimum(lower)
) - padding

ygrid_max = max(
    maximum(y_obs),
    maximum(upper)
) + padding

ygrid = range(
    ygrid_min,
    ygrid_max;
    length = 500
)

@show ygrid_min
@show ygrid_max


# ==========================================================
# EVALUATE POSTERIOR PREDICTIVE DENSITY
# ==========================================================

using Distributions

# ==========================================================
# GAUSSIAN MIXTURE POSTERIOR PREDICTIVE DENSITY
# ==========================================================

function gaussian_ppd_density(
    fitted,
    sigma,
    ygrid
)

    T, nDraws = size(fitted)

    @assert size(sigma) == size(fitted)
    @assert nDraws > 0
    @assert all(isfinite, fitted)
    @assert all(isfinite, sigma)
    @assert all(>(0), sigma)

    pdfvals = zeros(Float64, T, length(ygrid))

    for t in 1:T

        for iter in 1:nDraws

            μ = fitted[t, iter]
            σ = sigma[t, iter]

            distr = Normal(μ, σ)

            @inbounds for j in eachindex(ygrid)

                pdfvals[t, j] += pdf(distr, ygrid[j])

            end

        end

    end

    pdfvals ./= nDraws

    return pdfvals

end

pdfvals_full = gaussian_ppd_density(
    fitted_pooled,
    sigma_pooled,
    ygrid
)


# ==========================================================
# POSTERIOR PREDICTIVE DENSITY HEATMAP
# ==========================================================

# Relative predictive density at each time point
pdfvals_relative = pdfvals_full ./
    maximum(pdfvals_full; dims = 2)

p_full = heatmap(
    dateVec_ppd,
    collect(ygrid),
    permutedims(pdfvals_relative);
    color = cgrad([:white, :lightblue, :steelblue, :navy]),
    clims = (0, 1),
    xlabel = "Time",
    ylabel = "Log observations",
    colorbar_title = "Relative predictive density",
    framestyle = :axes,
    grid = false,
    xticks = xticks_custom,
    ylim = (ygrid_min, ygrid_max),
    size = (1200, 600),
    legend = :topleft,
    left_margin = 8Plots.mm,
    bottom_margin = 6Plots.mm
)

plot!(
    p_full,
    dateVec_ppd,
    y_obs;
    color = :black,
    linewidth = 1.2,
    label = "Observed data"
)

plot!(
    p_full,
    dateVec_ppd,
    lower;
    color = :darkred,
    linestyle = :solid,
    linewidth = 0.8,
    label = "95% predictive interval"
)

plot!(
    p_full,
    dateVec_ppd,
    upper;
    color = :darkred,
    linestyle = :solid,
    linewidth = 0.8,
    label = false
)

display(p_full)

maybe_save_plot_seed(
    p_full,
    "posterior_predictive_density_full.pdf"
)


# ==========================================================
# POSTERIOR PREDICTIVE COVERAGE
# ==========================================================

inside = (y_obs .>= lower) .&
         (y_obs .<= upper)

coverage = mean(inside)
mean_width = mean(upper .- lower)

below = mean(y_obs .< lower)
above = mean(y_obs .> upper)

@show coverage
@show mean_width
@show below
@show above


# ==========================================================
# PREDICTIVE PROBABILITY MASS OUTSIDE PLOTTING GRID
# ==========================================================

missing_mass = [
    mean(
        cdf(
            Normal(),
            (ygrid_min - fitted_pooled[t, k]) /
            sigma_pooled[t, k]
        ) +
        ccdf(
            Normal(),
            (ygrid_max - fitted_pooled[t, k]) /
            sigma_pooled[t, k]
        )
        for k in axes(fitted_pooled, 2)
    )
    for t in 1:T_ppd
]

@show mean(missing_mass)
@show maximum(missing_mass)