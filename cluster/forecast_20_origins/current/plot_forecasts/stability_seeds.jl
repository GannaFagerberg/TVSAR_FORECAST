using Statistics
using Serialization
using Plots
using Dates
using LaTeXStrings

# ==========================================================
# LOAD RESULTS
# ==========================================================

seeds = [100, 200, 300, 400, 500]

results = Dict(
    seed => deserialize(
        joinpath(save_dir, "SAR_res_seed_$(seed).jls")
    )
    for seed in seeds
    if isfile(
        joinpath(save_dir, "SAR_res_seed_$(seed).jls")
    )
)

available_seeds = sort(collect(keys(results)))

@assert !isempty(available_seeds)

# Extract posterior results
posterior = Dict(
    seed => results[seed].SAR_res
    for seed in available_seeds
)

# ==========================================================
# PLOT SETTINGS
# ==========================================================

save_label = true
show_intervals = true
level = 0.95

plot_dir = joinpath(save_dir, "stability_plots")
mkpath(plot_dir)

seed_colors = [
    :blue,
    :red,
    :darkgreen,
    :purple,
    :darkorange
]

seed_styles = [
    :solid,
    :dash,
    :dot,
    :dashdot,
    :dashdotdot
]

default(
    background_color = :white,
    background_color_subplot = :white,
    framestyle = :axes,
    grid = false,
    linewidth = 1.5,
    legend = :best
)

function maybe_save_plot_seed(p, filename)
    if save_label
        savefig(p, joinpath(plot_dir, filename))
    end
end

# ==========================================================
# TIME INDEX
# ==========================================================

T_group = size(
    posterior[first(available_seeds)][1], 1
)

nPerGroup_fit = modelSettings.nPerGroup

idx_group = [
    (g - 1) * nPerGroup_fit + cld(nPerGroup_fit, 2)
    for g in 1:T_group
]

time_ind = timestamp_train[idx_group]

first_year = year(first(time_ind))
last_year  = year(last(time_ind))

tick_years = collect(
    ceil(Int, first_year / 5) * 5 : 5 : last_year
)

xticks_custom = (
    Date.(tick_years, 1, 1),
    string.(tick_years)
)

# As in your current monthly-data plotting script
nPerGroup = 1
T = T_group

# ==========================================================
# OVERLAY POSTERIOR TRAJECTORIES
# ==========================================================

function plot_seed_overlay(
    draws;
    prefix = "",
    ylim = :auto,
    xindex = time_ind,
    xticks = xticks_custom,
    show_intervals = true,
    level = 0.95
)

    p = plot(
        ylabel = prefix,
        ylim = ylim,
        xticks = xticks,
        legend = :best,
        framestyle = :axes,
        grid = false
    )

    α = (1 - level) / 2

    for seed in available_seeds

        i = findfirst(==(seed), seeds)

        x = draws[seed]

        @assert size(x, 1) == length(xindex)

        post_mean = vec(mean(x; dims = 2))

        # --------------------------------------------------
        # Posterior credible interval: solid lines
        # --------------------------------------------------

        if show_intervals

            lower = [
                quantile(view(x, t, :), α)
                for t in axes(x, 1)
            ]

            upper = [
                quantile(view(x, t, :), 1 - α)
                for t in axes(x, 1)
            ]

            plot!(
                p,
                xindex,
                lower;
                color = seed_colors[i],
                linestyle = :solid,
                linewidth = 0.8,
                linealpha = 0.7,
                label = false
            )

            plot!(
                p,
                xindex,
                upper;
                color = seed_colors[i],
                linestyle = :solid,
                linewidth = 0.8,
                linealpha = 0.7,
                label = false
            )

        end

        # --------------------------------------------------
        # Posterior mean
        # --------------------------------------------------

        plot!(
            p,
            xindex,
            post_mean;
            color = seed_colors[i],
            linestyle = :solid,
            linewidth = 2.0,
            label = "Seed $seed"
        )

    end

    display(p)

    return p
end
# ==========================================================
# INTERCEPT
# ==========================================================

if INTERCEPT

    intercept_index =
        obs_var_type in (:SV, :SVDSP) ? 12 : 9

    intercept_draws = Dict(
        seed => permutedims(
            posterior[seed][intercept_index]
        )
        for seed in available_seeds
    )

    
    #intercept_draws_latent = Dict(seed => posterior[seed][1][:, 1, :]for seed in available_seeds)


    p_intercept = plot_seed_overlay(
        intercept_draws_latent;
        prefix = "Intercept",
        ylim = :auto,
        show_intervals = show_intervals,
        level = level
    )

    maybe_save_plot_seed(
        p_intercept,
        "intercept_recovered_seeds.pdf"
    )

end

if INTERCEPT

    intercept_index = obs_var_type in (:SV, :SVDSP) ? 12 : 9

    intercept_draws = Dict(
        seed => reshape(
            posterior[seed][intercept_index],
            size(posterior[seed][intercept_index], 2),
            :
        )
        for seed in available_seeds
    )

     intercept_draws_latent = Dict(
        seed => posterior[seed][1][:, 1, :]
        for seed in available_seeds
    )

    p_intercept = plot_seed_overlay(
        intercept_draws_latent;
        #intercept_draws;
        prefix = "Intercept",
        ylim = (-0.5, 0.5),
        show_intervals = show_intervals,
        level = level
    )

    maybe_save_plot_seed(
        p_intercept,
        "intercept_seeds.pdf"
    )

end

# ==========================================================
# AR COEFFICIENTS
# ==========================================================

if model_type in (:SAR, :SARMA)

    ar_startcol = startcol

    for k in eachindex(p1)

        p_ar = p1[k]
        s = s1[k]

        if p_ar == 0
            continue
        end

        cols = ar_startcol:(ar_startcol + p_ar - 1)

        # Transform posterior draws separately for each seed
        trans_AR = Dict(
            seed => transform_theta(
                posterior[seed][1][:, cols, :];
                ztrans = ztrans,
                negative_signs = true
            )
            for seed in available_seeds
        )

        for j in 1:p_ar

            ar_draws = Dict(
                seed => trans_AR[seed][:, j, :]
                for seed in available_seeds
            )

            if k == 1

                prefix = latexstring("\\phi_{$j,t}")
                filename = "phi_$(j)_seeds.pdf"

            else

                prefix = latexstring(
                    "\\Phi_{$j,t}^{($s)}"
                )

                filename = "Phi_$(j)_s$(s)_seeds.pdf"

            end

            p_ar_overlay = plot_seed_overlay(
                ar_draws;
                prefix = prefix,
                ylim = (-2, 2),
                show_intervals = show_intervals,
                level = level
            )

            maybe_save_plot_seed(
                p_ar_overlay,
                filename
            )

        end

        ar_startcol += p_ar

    end

end

# ==========================================================
# MEASUREMENT VOLATILITY
# ==========================================================

if obs_var_type in (:SV, :SVDSP)

    sigma_draws = Dict(
        seed => posterior[seed][3] .* sd ./ sqrt(nPerGroup)
        for seed in available_seeds
    )

    T_sigma = size(
        sigma_draws[first(available_seeds)], 1
    )

    # Determine correct time index
    if T_sigma == length(timestamp_train)

        time_sigma = timestamp_train

    elseif T_sigma == length(time_ind)

        time_sigma = time_ind

    else

        error("Observation volatility time dimension mismatch.")

    end

    p_sigma = plot_seed_overlay(
        sigma_draws;
        prefix = L"\sigma_{e,t}",
        ylim = (0, 0.8),
        xindex = time_sigma,
        show_intervals = show_intervals,
        level = level
    )

    maybe_save_plot_seed(
        p_sigma,
        "sigma_obs_seeds.pdf"
    )

elseif obs_var_type == :static

    p_sigma = plot(
        xlabel = L"\sigma_e",
        ylabel = "Posterior density",
        framestyle = :axes,
        grid = false
    )

    for seed in available_seeds

        i = findfirst(==(seed), seeds)

        histogram!(
            p_sigma,
            vec(posterior[seed][3]);
            normalize = :pdf,
            alpha = 0.15,
            color = seed_colors[i],
            label = "Seed $seed"
        )

    end

    display(p_sigma)

    maybe_save_plot_seed(
        p_sigma,
        "sigma_obs_static_seeds.pdf"
    )

end

function between_seed_sd(draws)

    posterior_means = hcat(
        [
            vec(mean(draws[seed]; dims = 2))
            for seed in available_seeds
        ]...
    )

    return vec(std(posterior_means; dims = 2))

end

sd_intercept = between_seed_sd(intercept_draws)

@show mean(sd_intercept)
@show maximum(sd_intercept)

plot(
    time_ind,
    sd_intercept;
    ylabel = "Between-chain SD",
    title = "Intercept: between-chain variability",
    xticks = xticks_custom,
    legend = false,
    color = :black
)

@show TVSAR_FORECAST.ARMA_THRESHOLD[]

@assert all(
    results[seed].arma_threshold ==
    TVSAR_FORECAST.ARMA_THRESHOLD[]
    for seed in available_seeds
)