using JLD2, Statistics, DataFrames, Plots

# ============================================================
# 1. SETTINGS
# ============================================================

tvsar_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1\SAR123"

# Same origin as your previously identified extreme trajectory
origin = diagnostics.origin_id[1]

file = joinpath(
    tvsar_dir,
    "origin_$(lpad(string(origin), 4, '0')).jld2"
)

d = JLD2.load(file)

Y = d["yPred"]
Theta = d["theta_future"]

H, K, N = size(Theta)

@assert K == 7
@assert size(Y) == (H, N)

p_threshold = d["p_threshold"]
ztrans = d["ztrans"]

# Diagnostic thresholds (can be changed)
jump_threshold = 0.5
boundary_hours_threshold = 24
forecast_threshold = 5.0

println("Origin: ", origin)
println("Saved trajectories: ", N)
println("Forecast horizon: ", H)
println("AR clipping threshold: ", p_threshold)

# ============================================================
# 2. FUNCTION: LONGEST CONSECUTIVE RUN
# ============================================================

function longest_run(v::AbstractVector{Bool})
    longest = 0
    current = 0

    for x in v
        if x
            current += 1
            longest = max(longest, current)
        else
            current = 0
        end
    end

    return longest
end

# ============================================================
# 3. ANALYZE ALL TRAJECTORIES
# ============================================================

results = DataFrame(
    trajectory = Int[],
    max_intercept = Float64[],
    max_intercept_jump = Float64[],
    max_phi = Float64[],
    hours_at_boundary = Int[],
    longest_boundary_run = Int[],
    max_prediction = Float64[],
    horizon_max_prediction = Int[]
)

for j in 1:N

    # Intercept trajectory
    beta = vec(Theta[:, 1, j])

    # Positive intercept innovations
    dbeta = diff(beta)

    max_jump = maximum(dbeta)

    # --------------------------------------------------------
    # Transform regular AR(1) using forecast threshold
    # --------------------------------------------------------

    phi = Vector{Float64}(undef, H)

    for h in 1:H
        phi[h] = arma_reparam(
            [Theta[h, 2, j]];
            ztrans = ztrans,
            threshold = p_threshold,
            negative_signs = true
        )[1][1]
    end

    # AR boundary indicator
    at_boundary = phi .>= p_threshold - 1e-8

    # Prediction trajectory
    y = vec(Y[:, j])

    max_y, h_max = findmax(y)

    push!(results, (
        j,
        maximum(beta),
        max_jump,
        maximum(phi),
        count(at_boundary),
        longest_run(at_boundary),
        max_y,
        h_max
    ))
end

# ============================================================
# 4. CLASSIFY EXTREME EVENTS
# ============================================================

large_jump =
    results.max_intercept_jump .> jump_threshold

persistent_boundary =
    results.longest_boundary_run .>= boundary_hours_threshold

extreme_forecast =
    results.max_prediction .> forecast_threshold

combination =
    large_jump .& persistent_boundary

all_three =
    combination .& extreme_forecast

println("\n========================================")
println("DIAGNOSTIC SUMMARY")
println("========================================")

println("Total trajectories: ", N)

println("\nLarge intercept jumps:")
println("Count: ", count(large_jump))
println("Percentage: ", round(100 * mean(large_jump), digits=2), "%")

println("\nAR at boundary for at least ",
        boundary_hours_threshold, " consecutive hours:")
println("Count: ", count(persistent_boundary))
println("Percentage: ",
        round(100 * mean(persistent_boundary), digits=2), "%")

println("\nExtreme forecasts (maximum > ",
        forecast_threshold, "):")
println("Count: ", count(extreme_forecast))
println("Percentage: ",
        round(100 * mean(extreme_forecast), digits=2), "%")

println("\nLarge intercept jump AND persistent AR boundary:")
println("Count: ", count(combination))
println("Percentage: ",
        round(100 * mean(combination), digits=2), "%")

println("\nAll three events:")
println("Count: ", count(all_three))
println("Percentage: ",
        round(100 * mean(all_three), digits=2), "%")

# ============================================================
# 5. SHOW THE MOST EXTREME TRAJECTORIES
# ============================================================

sort!(results, :max_prediction, rev=true)

println("\nTop 20 trajectories by maximum prediction:")

display(first(results, 20))

##################


println("Trajectories with intercept jump > 0.5:")
display(filter(:max_intercept_jump => >(0.5), results))

println("\nTrajectories with AR boundary for >= 24 hours:")
display(filter(:longest_boundary_run => >=(24), results))

println("\nTrajectories satisfying both:")
display(
    filter(
        row -> row.max_intercept_jump > 0.5 &&
               row.longest_boundary_run >= 24,
        results
    )
)