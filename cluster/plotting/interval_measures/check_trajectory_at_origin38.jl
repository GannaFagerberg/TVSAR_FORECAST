using JLD2, Statistics, DataFrames

origin_id = 48

d = load(joinpath(
    tvsar_dir,
    "origin_$(lpad(origin_id, 4, '0')).jld2"
))

Y = d["yPred"]  # 168 × 1000

trajectory_max = vec(maximum(Y, dims=1))

for threshold in [1, 2, 5, 10, 20]
    idx = findall(>(threshold), trajectory_max)

    println(
        "Threshold > ", threshold,
        ": ", length(idx), " trajectories"
    )
end

# Identify most extreme trajectory
j_extreme = argmax(trajectory_max)

println("\nMost extreme trajectory: ", j_extreme)
println("Maximum: ", trajectory_max[j_extreme])
println("Horizon of maximum: ", argmax(Y[:, j_extreme]))

# First horizon exceeding 5
println(
    "First horizon > 5: ",
    findfirst(>(5), Y[:, j_extreme])
)


using Plots

p = plot(
    1:size(Y, 1),
    Y[:, j_extreme];
    label = "Trajectory $j_extreme",
    xlabel = "Forecast horizon (hours)",
    ylabel = "Predicted log-demand (centered)",
    lw = 2.5,
    grid = false
)

hline!(
    p,
    [5.0];
    color = :red,
    linestyle = :dash,
    label = "Threshold = 5"
)

hline!(
    p,
    [0.0];
    color = :black,
    linestyle = :dot,
    label = ""
)

display(p)

# Poblematic hrizomns
horizon_max = vec(maximum(Y, dims=2))

extreme_horizons = findall(>(5), horizon_max)

println("Horizons with values > 5: ",
        extreme_horizons)