# Contribution from the latent intercept

x_mean = train_mean

intercept_component = Dict(
    seed => sd .* posterior[seed][1][:, 1, :]
    for seed in available_seeds
)

# Contribution from centering and AR dynamics
ar_component = Dict(
    seed => intercept_draws[seed] .-
            intercept_component[seed]
    for seed in available_seeds
)

p_ar_component = plot_seed_overlay(
    ar_component;
    prefix = L"\bar{x}(1-\sum_j\phi_{j,t})",
    ylim = :auto,
    show_intervals = true,
    level = 0.95
)

phi_sum_draws = Dict(
    seed => 1 .- ar_component[seed] ./ x_mean
    for seed in available_seeds
)

p_phi_sum = plot_seed_overlay(
    phi_sum_draws;
    prefix = L"\sum_j\phi_{j,t}",
    ylim = :auto,
    show_intervals = true,
    level = 0.95
)

sd_intercept = between_seed_sd(intercept_draws)

sd_upper = between_seed_quantile_sd(
    intercept_draws, 0.975
)

@show mean(sd_intercept)
@show maximum(sd_intercept)

@show mean(sd_upper)
@show maximum(sd_upper)