using Statistics
using Distributions
using Random
using Plots
using Dates

# ==========================================================
# CONDITIONAL FITTED MEANS
# ==========================================================

x_mean = train_mean
stopcol = startcol + sum(p1) - 1

function compute_fitted_means(
    θ,
    x,
    cache_ar,
    startcol,
    stopcol,
    activeLags_ar;
    ztrans = "partials"
)

    T, nstates, nDraws = size(θ)

    @assert length(x) == T

    maxlag = maximum(activeLags_ar)

    time_idx = (maxlag + 1):T

    fitted = zeros(length(time_idx), nDraws)

    out = zeros(length(activeLags_ar))

    for iter in 1:nDraws

        for (i, t) in enumerate(time_idx)

            row = @view θ[t, startcol:stopcol, iter]

            TVSAR_FORECAST.MultiSARMAtoReg_cached!(
                out,
                row,
                cache_ar;
                ztrans = ztrans,
                negative_signs = true
            )

            η = θ[t, 1, iter]

            for j in eachindex(activeLags_ar)

                lag = activeLags_ar[j]

                η += out[j] * x[t-lag]

            end

            fitted[i, iter] = η

        end

    end

    return fitted, time_idx

end

# ==========================================================
# POSTERIOR PREDICTIVE DRAWS
# ==========================================================

fitted_draws = Dict{Int, Matrix{Float64}}()
predictive_draws = Dict{Int, Matrix{Float64}}()
sigma_predictive = Dict{Int, Matrix{Float64}}()

x = (log.(y_train) .- x_mean) ./ sd

maxlag = maximum(activeLags_ar)
time_idx = (maxlag + 1):length(x)

for seed in available_seeds

    println("Posterior predictive check: seed ", seed)

    @assert results[seed].arma_threshold ==
            TVSAR_FORECAST.ARMA_THRESHOLD[]

    θ = posterior[seed][1]

    fitted, idx = compute_fitted_means(
        θ,
        x,
        cache_ar,
        startcol,
        stopcol,
        activeLags_ar;
        ztrans = ztrans
    )

    @assert idx == time_idx

    # Observation standard deviation
    if obs_var_type in (:SV, :SVDSP)

        σ = posterior[seed][3][time_idx, :]

    elseif obs_var_type == :static

        σ = repeat(
            reshape(vec(posterior[seed][3]), 1, :),
            length(time_idx),
            1
        )

    else

        error("Unknown observation variance specification")

    end

    @assert size(σ) == size(fitted)
    @assert all(isfinite, σ)
    @assert all(σ .> 0)

    # Recover uncentered log scale
    fitted_draws[seed] =
        x_mean .+ sd .* fitted

    sigma_predictive[seed] =
        sd .* σ

    # Independent RNG for reproducible predictive simulation
    rng = MersenneTwister(seed + 10000)

    predictive_draws[seed] =
        fitted_draws[seed] .+
        sigma_predictive[seed] .*
        randn(rng, size(fitted)...)

end

# ==========================================================
# POSTERIOR PREDICTIVE CHECK — OVERLAY
# ==========================================================

p_ppd = plot_seed_overlay(
    predictive_draws;
    prefix = "Posterior predictive distribution",
    ylim = :auto,
    xindex = timestamp_train[time_idx],
    xticks = xticks_custom,
    show_intervals = true,
    level = 0.95
)

plot!(
    p_ppd,
    timestamp_train[time_idx],
    log.(y_train[time_idx]);
    color = :black,
    linewidth = 1.5,
    label = "Observed log data"
)

display(p_ppd)

maybe_save_plot_seed(
    p_ppd,
    "posterior_predictive_overlay.pdf"
)


# ==========================================================
# EMPIRICAL POSTERIOR PREDICTIVE COVERAGE
# ==========================================================


y_obs = log.(y_train[time_idx])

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


rolling_window = 50

rolling_coverage = [
    mean(
        inside[max(1, t-rolling_window+1):t]
    )
    for t in eachindex(inside)
]

p_cov = plot(
    timestamp_train[time_idx],
    rolling_coverage;
    color = "#6C8EBF",
    linewidth = 2,
    label = "Rolling empirical coverage",
    ylabel = "Coverage",
    ylim = (0, 1),
    framestyle = :axes,
    grid = false
)

hline!(
    p_cov,
    [0.95];
    color = :black,
    linestyle = :dash,
    label = "Nominal coverage"
)

display(p_cov)