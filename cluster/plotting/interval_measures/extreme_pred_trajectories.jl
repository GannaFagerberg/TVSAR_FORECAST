using JLD2, Statistics, DataFrames, Plots

# ============================================================
# SETTINGS
# ============================================================

tvsar_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1\SAR123"

origins = 1:52

# Threshold on centered log-demand scale
threshold = 5.0

# ============================================================
# FIND EXTREME TRAJECTORIES
# ============================================================

diagnostics = DataFrame(
    origin_id = Int[],
    trajectory = Int[],
    max_draw = Float64[],
    horizon_max = Int[],
    first_horizon_above_5 = Union{Missing,Int}[],
    n_horizons_above_5 = Int[]
)

for origin in origins

    file = joinpath(
        tvsar_dir,
        "origin_$(lpad(string(origin), 4, '0')).jld2"
    )

    d = JLD2.load(file)
    Y = d["yPred"]

    for j in 1:size(Y, 2)

        path = Y[:, j]

        max_val, h_max = findmax(path)

        if max_val > threshold

            exceed = findall(>(threshold), path)

            push!(diagnostics, (
                origin,
                j,
                max_val,
                h_max,
                first(exceed),
                length(exceed)
            ))
        end
    end
end

sort!(diagnostics, :max_draw, rev=true)

println("Number of extreme trajectories: ", nrow(diagnostics))
println("Origins with extreme trajectories: ",
        sort(unique(diagnostics.origin_id)))

show(diagnostics, allrows=true, allcols=true)

# ============================================================
# SELECT MOST EXTREME TRAJECTORY
# ============================================================

if nrow(diagnostics) > 0

    origin = diagnostics.origin_id[1]
    j = diagnostics.trajectory[1]

    println("\nMost extreme trajectory:")
    println("Origin: ", origin)
    println("Trajectory: ", j)
    println("Maximum: ", diagnostics.max_draw[1])
    println("Horizon: ", diagnostics.horizon_max[1])

    file = joinpath(
        tvsar_dir,
        "origin_$(lpad(string(origin), 4, '0')).jld2"
    )

    d = JLD2.load(file)

    Y = d["yPred"]
    Theta = d["theta_future"]

    # Confirm alignment
    @assert size(Y, 2) == size(Theta, 3)

    # Predictive trajectory
    p = plot(
        1:size(Y, 1),
        Y[:, j];
        xlabel = "Forecast horizon (hours)",
        ylabel = "Predicted centered log-demand",
        label = "Extreme trajectory",
        lw = 2.5,
        grid = false
    )

    hline!(
        p, [threshold];
        color = :red,
        linestyle = :dash,
        label = "Threshold"
    )

    display(p)

    # ========================================================
    # CORRESPONDING COEFFICIENT PATH
    # ========================================================

    theta_path = Theta[:, :, j]

    p_theta = plot(
        xlabel = "Forecast horizon (hours)",
        ylabel = "Latent coefficient state",
        grid = false,
        legend = :outerright
    )

    theta_labels = [
        "Intercept",
        "Regular AR(1)",
        "Daily PACF 1",
        "Daily PACF 2",
        "Weekly PACF 1",
        "Weekly PACF 2",
        "Weekly PACF 3"
    ]

    for k in 1:size(theta_path, 2)

        plot!(
            p_theta,
            1:size(theta_path, 1),
            theta_path[:, k];
            lw = 2,
             label = theta_labels[k]
        )
    end

    display(p_theta)

else
    println("No trajectories exceeded the threshold.")
end