using JLD2, DataFrames, Statistics

# ============================================================
# SETTINGS
# ============================================================

tvsar_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1\SAR233"

jump_threshold = 0.5
boundary_hours_threshold = 24
forecast_threshold = 5.0

function longest_run(v)
    n = 0
    best = 0
    for x in v
        n = x ? n + 1 : 0
        best = max(best, n)
    end
    return best
end

# ============================================================
# ALL 52 ORIGINS
# ============================================================

summary = DataFrame(
    origin = Int[],
    n_draws = Int[],
    n_large_jump = Int[],
    n_boundary = Int[],
    n_extreme = Int[],
    n_both = Int[],
    n_all_three = Int[],
    max_prediction = Float64[]
)

for origin in 1:52

    file = joinpath(
        tvsar_dir,
        "origin_$(lpad(string(origin), 4, '0')).jld2"
    )

    d = JLD2.load(file)

    Y = d["yPred"]
    Theta = d["theta_future"]

    H, K, N = size(Theta)

    threshold = d["p_threshold"]

    large_jump = 0
    boundary = 0
    extreme = 0
    both = 0
    all_three = 0

    for j in 1:N

        beta = vec(Theta[:, 1, j])

        # Maximum positive intercept innovation
        has_jump = maximum(diff(beta)) > jump_threshold

        # Regular AR(1) transformation
        phi = [
            arma_reparam(
                [Theta[h, 2, j]];
                ztrans = d["ztrans"],
                threshold = threshold,
                negative_signs = true
            )[1][1]
            for h in 1:H
        ]

        has_boundary = longest_run(
            phi .>= threshold - 1e-8
        ) >= boundary_hours_threshold

        has_extreme = maximum(@view Y[:, j]) > forecast_threshold

        large_jump += has_jump
        boundary += has_boundary
        extreme += has_extreme
        both += has_jump && has_boundary
        all_three += has_jump && has_boundary && has_extreme
    end

    push!(summary, (
        origin,
        N,
        large_jump,
        boundary,
        extreme,
        both,
        all_three,
        maximum(Y)
    ))
end

# ============================================================
# CONCISE OVERALL SUMMARY
# ============================================================

total = sum(summary.n_draws)

println("\n========================================")
println("SAR123: ALL 52 FORECAST ORIGINS")
println("========================================")

println("Total saved trajectories: ", total)

for (name, col) in [
    ("Large intercept jump", :n_large_jump),
    ("Prolonged AR clipping", :n_boundary),
    ("Extreme prediction", :n_extreme),
    ("Jump + clipping", :n_both),
    ("All three events", :n_all_three)
]
    n = sum(summary[!, col])
    pct = round(100 * n / total, digits=3)
    println("$name: $n ($pct%)")
end

println("\nOrigins with extreme predictions: ",
    count(>(0), summary.n_extreme))

println("Largest prediction: ",
    maximum(summary.max_prediction))

println("Origin with largest prediction: ",
    summary.origin[argmax(summary.max_prediction)])

# Origins with extreme predictions, sorted by severity
println("\nOrigins with extreme predictions:")

display(
    sort(
        filter(:n_extreme => >(0), summary),
        :max_prediction,
        rev=true
    )
)