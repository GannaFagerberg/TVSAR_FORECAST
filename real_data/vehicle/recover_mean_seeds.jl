# ==========================================================
# LOCAL EQUILIBRIUM MEAN — CENTERED LOG SCALE
# ==========================================================

mean_latent_draws = Dict(
    seed => posterior[seed][1][:, 1, :] ./
            (1 .- phi_sum_recomputed[seed])
    for seed in available_seeds
)

# ==========================================================
# LOCAL EQUILIBRIUM MEAN — UNCENTERED LOG SCALE
# ==========================================================

mean_log_draws = Dict(
    seed => x_mean .+ sd .* mean_latent_draws[seed]
    for seed in available_seeds
)

p_mean_latent = plot_seed_overlay(
    mean_latent_draws;
    prefix = L"\mu_t^x",
    ylim = :auto,
    show_intervals = true,
    level = 0.95
)

maybe_save_plot_seed(
    p_mean_latent,
    "local_mean_latent_seeds.pdf"
)

p_mean_log = plot_seed_overlay(
    mean_log_draws;
    prefix = L"\mu_t^{\log y}",
    ylim = :auto,
    show_intervals = true,
    level = 0.95
)

maybe_save_plot_seed(
    p_mean_log,
    "local_mean_log_seeds.pdf"
)

p_mean_data = plot_seed_overlay(
    mean_log_draws;
    prefix = "Local equilibrium mean",
    ylim = (0,50),
    show_intervals = true
)

plot!(
    p_mean_data,
    timestamp_train,
    log.(y_train);
    color = :black,
    linewidth = 1.0,
    linealpha = 0.5,
    label = "Observed log data"
)

display(p_mean_data)

maybe_save_plot_seed(
    p_mean_data,
    "local_mean_vs_data.pdf"
)

for seed in available_seeds

    denominator = 1 .- phi_sum_recomputed[seed]

    println("\nSeed: ", seed)

    @show minimum(denominator)
    @show quantile(vec(denominator),
                  [0.001, 0.01, 0.05, 0.5])

    @show mean(denominator .< 1e-4)
    @show count(x -> x <= 0, denominator)

end

