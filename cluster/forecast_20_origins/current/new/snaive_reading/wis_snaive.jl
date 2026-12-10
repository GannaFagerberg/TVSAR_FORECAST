using CSV
using DataFrames
using JLD2
using Statistics
using Plots
using Printf

# ============================================================
# 1. SETTINGS
# ============================================================

base_dir = raw"C:\Users\Anna Fagerberg\Desktop\results"

results_dir = joinpath(
    base_dir,
    "AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1"
)

comparison_dir = joinpath(
    results_dir,
    "MODEL_COMPARISON_20_32"
)

mkpath(comparison_dir)

selection_origins = collect(1:20)
eval_origins      = collect(21:52)

n_horizons = 168
level = 95
alpha = 1 - level / 100

# ============================================================
# BENCHMARK CONFIGURATION
# Add any new benchmark here
# ============================================================

model_colors = [
    colors[3],   # TV-SAR
    colors[1],   # MSTL
    colors[2],   # MSARIMA
    colors[4],   # DHR
    colors[5],   # SNAIVE(168)
]

benchmarks = [
    (
        name = "MSTL",
        folder = joinpath(base_dir, "mstl"),
        prefix = "origin_",
        color = colors[1],
        style = :solid
    ),
    (
        name = "MSARIMA",
        folder = joinpath(base_dir, "msarima_fixed"),
        prefix = "origin_",
        color = colors[2],
           style = :solid
    ),
    (
        name = "SNAIVE(168)",
        folder = joinpath(base_dir, "results_snaive168_21_52"),
        prefix = "snaive168_origin_",
        color = colors[5],
           style = :solid
    ),
    (
        name = "DHR",
        folder = joinpath(base_dir, "dhr_K10_5_ARIMA211"),
        prefix = "origin_",
        color =  colors[4],
        style = :solid
    )
]

# ============================================================
# 2. SELECT BEST TV-SAR USING FIRST 20 ORIGINS
# ============================================================

combined_results = JLD2.load(joinpath(results_dir, "combined_results.jld2"))
combined = combined_results["models"]

selection_ranking = DataFrame(
    model = String[],
    mean_LPS = Float64[]
)

for (model, data) in combined

    origins = Int.(data["completed_origins"])
    LPS = data["LPSs"]

    idx = [
        findfirst(==(o), origins)
        for o in selection_origins
    ]

    @assert all(!isnothing, idx)
    @assert size(LPS, 2) == n_horizons

    push!(
        selection_ranking,
        (model, mean(LPS[Int.(idx), :]))
    )
end

@assert nrow(selection_ranking) == 27
sort!(selection_ranking, :mean_LPS, rev = true)
best_name = selection_ranking.model[1]

p = parse.(Int, string.(collect(best_name[4:6])))
tv_label = "TV-SAR($(p[1]),$(p[2]),$(p[3]))"
tvsar_dir = joinpath(results_dir, best_name)
@assert isdir(tvsar_dir)

println("Selected model: ", tv_label)
println("Mean selection LPS: ",
        selection_ranking.mean_LPS[1])

# ============================================================
# 3. AUTOMATIC MODEL AND PLOTTING CONFIGURATION
# ============================================================

model_names = [
    "TV-SAR(2,3,3)";
    [b.name for b in benchmarks]
]

model_colors = Dict(tv_label => colors[3])
model_styles = Dict(tv_label => :solid)

for b in benchmarks
    model_colors[b.name] = b.color
    model_styles[b.name] = b.style
end

# ============================================================
# 4. 95% WINKLER INTERVAL SCORE
# ============================================================

function interval_score(y, lower, upper, alpha)

    return (upper - lower) +
           (2 / alpha) * max(lower - y, 0) +
           (2 / alpha) * max(y - upper, 0)
end

function add_interval_score!(df)

    @assert all(isfinite, df.actual)
    @assert all(isfinite, df.lower95)
    @assert all(isfinite, df.upper95)
    @assert all(df.lower95 .<= df.upper95)

    df.IS95 = interval_score.(
        df.actual,
        df.lower95,
        df.upper95,
        alpha
    )

    return df
end

# ============================================================
# 5. GENERAL FUNCTION FOR READING BENCHMARK FORECASTS
# ============================================================
# ============================================================
# READ BENCHMARK FORECASTS
# Supports individual-origin and combined CSV files
# ============================================================

function read_benchmark_forecasts(folder, model_name, prefix)

    dfs = DataFrame[]

    required_cols = [
        "horizon",
        "actual",
        "lower95",
        "upper95"
    ]

    # --------------------------------------------------------
    # Check whether a combined forecast file exists
    # --------------------------------------------------------

    combined_file = joinpath(
        folder,
        "all_origins_forecasts.csv"
    )

    use_combined = isfile(combined_file)

    if use_combined

        println("$model_name: Loading combined forecast file")

        combined_df = CSV.read(combined_file, DataFrame)

        @assert all(
            c -> c in names(combined_df),
            required_cols
        ) "Missing columns in $combined_file"

        # Identify origin column
        if "origin_id" in names(combined_df)
            origin_col = :origin_id

        elseif "origin" in names(combined_df)
            origin_col = :origin

        else
            error("No origin column found in $combined_file")
        end

    else

        println("$model_name: Loading individual-origin files")

    end

    # --------------------------------------------------------
    # Process each evaluation origin
    # --------------------------------------------------------

    for origin in eval_origins

        if use_combined

            df = combined_df[
                combined_df[!, origin_col] .== origin,
                :
            ]

        else

            file = joinpath(
                folder,
                "$(prefix)$(lpad(origin, 4, '0')).csv"
            )

            @assert isfile(file) "Missing file: $file"

            df = CSV.read(file, DataFrame)

        end

        # ----------------------------------------------------
        # Validate columns and dimensions
        # ----------------------------------------------------

        @assert all(
            c -> c in names(df),
            required_cols
        ) "Missing columns for $model_name, origin $origin"

        @assert nrow(df) == n_horizons (
            "Incorrect dimensions for $model_name, origin $origin"
        )

        sort!(df, :horizon)

        @assert Int.(df.horizon) ==
                collect(1:n_horizons)

        # Validate origin IDs
        if "origin_id" in names(df)

            @assert all(df.origin_id .== origin)

        elseif "origin" in names(df)

            @assert all(df.origin .== origin)

        end

        # Validate numerical values
        @assert all(isfinite, df.actual)
        @assert all(isfinite, df.lower95)
        @assert all(isfinite, df.upper95)

        @assert all(df.lower95 .<= df.upper95)

        # ----------------------------------------------------
        # Standardize column names across benchmarks
        # ----------------------------------------------------

        df.origin_id = fill(origin, n_horizons)

        df.Model = fill(model_name, n_horizons)

        # Compute 95% interval score
        add_interval_score!(df)

        @assert all(isfinite, df.IS95)

        result = select(
            df,
            :Model,
            :origin_id,
            :horizon,
            :actual,
            :lower95,
            :upper95,
            :IS95
        )

        push!(dfs, result)

    end

    # --------------------------------------------------------
    # Combine all evaluation origins
    # --------------------------------------------------------

    result = vcat(dfs...)

    sort!(result, [:origin_id, :horizon])

    @assert nrow(result) ==
            length(eval_origins) * n_horizons

    println(
        "$model_name: $(length(eval_origins)) origins, ",
        "$(nrow(result)) forecasts"
    )

    return result

end

# ============================================================
# 6. LOAD ALL BENCHMARKS AUTOMATICALLY
# ============================================================

benchmark_results = Dict{String, DataFrame}()

for b in benchmarks

    benchmark_results[b.name] =
        read_benchmark_forecasts(
            b.folder,
            b.name,
            b.prefix
        )

end

# ============================================================
# 7. READ TV-SAR PREDICTIVE DRAWS
# ============================================================

tvsar_results = DataFrame[]

for origin in eval_origins

    file = joinpath(
        tvsar_dir,
        "origin_$(lpad(origin, 4, '0')).jld2"
    )

    @assert isfile(file) "Missing TV-SAR file: $file"

    df = JLD2.jldopen(file, "r") do f

        @assert f["origin_id"] == origin
        @assert f["model_name"] == best_name

        Y = f["yPred"]

        @assert ndims(Y) == 2
        @assert size(Y, 1) == n_horizons
        @assert size(Y, 2) > 0
        @assert all(isfinite, Y)

        actual = vec(f["y_test_raw"])
        horizons = vec(f["forecastHorizons"])

        median_model = vec(f["medianPred_model"])
        median_raw = vec(f["medianPred_raw"])

        @assert horizons == collect(1:n_horizons)

        # Origin-specific inverse transformation

        center = Float64(f["center_value"])
        scale = Float64(f["scale_factor"])
        log_transform = Bool(f["log_transform"])

        @assert scale > 0
        @assert isfinite(center)
        @assert isfinite(scale)

        # Verify inverse transformation

        reconstructed = if log_transform
            exp.(center .+ scale .* median_model)
        else
            center .+ scale .* median_model
        end

        @assert all(isapprox.(
            reconstructed,
            median_raw;
            atol = 1e-3,
            rtol = 1e-6
        )) "Inverse transformation failed at origin $origin"

        # ----------------------------------------------------
        # 95% predictive interval on model scale
        # ----------------------------------------------------

        lower_model = [
            quantile(view(Y, h, :), alpha / 2)
            for h in 1:n_horizons
        ]

        upper_model = [
            quantile(view(Y, h, :), 1 - alpha / 2)
            for h in 1:n_horizons
        ]

        # ----------------------------------------------------
        # Transform intervals to original MW scale
        # ----------------------------------------------------

        if log_transform

            lower = exp.(
                center .+ scale .* lower_model
            )

            upper = exp.(
                center .+ scale .* upper_model
            )

        else

            lower = center .+ scale .* lower_model
            upper = center .+ scale .* upper_model

        end

        result = DataFrame(
            Model = fill(tv_label, n_horizons),
            origin_id = fill(origin, n_horizons),
            horizon = horizons,
            actual = actual,
            lower95 = lower,
            upper95 = upper
        )

        add_interval_score!(result)

        return result
    end

    push!(tvsar_results, df)
end

tvsar_df = vcat(tvsar_results...)

@assert nrow(tvsar_df) ==
        length(eval_origins) * n_horizons

println(
    "$tv_label: $(length(eval_origins)) origins, ",
    "$(nrow(tvsar_df)) forecasts"
)

# ============================================================
# 8. VERIFY IDENTICAL FORECAST OBSERVATIONS
# ============================================================

sort!(tvsar_df, [:origin_id, :horizon])

for b in benchmarks

    benchmark = benchmark_results[b.name]

    sort!(benchmark, [:origin_id, :horizon])

    @assert tvsar_df.origin_id == benchmark.origin_id
    @assert tvsar_df.horizon == benchmark.horizon

    @assert all(isapprox.(
        tvsar_df.actual,
        benchmark.actual;
        atol = 1e-5,
        rtol = 1e-10
    )) "Actual demand differs for $(b.name)"
end

println("Actual observations verified across all models.")

# ============================================================
# 9. COMBINE ALL MODELS
# ============================================================

all_results = Dict{String, DataFrame}()

all_results[tv_label] = tvsar_df

for b in benchmarks

    all_results[b.name] =
        benchmark_results[b.name]

end

all_scores = vcat([
    select(
        all_results[model],
        :Model,
        :origin_id,
        :horizon,
        :IS95
    )
    for model in model_names
]...)

@assert nrow(all_scores) ==
        length(model_names) *
        length(eval_origins) *
        n_horizons

# ============================================================
# 10. GLOBAL MEAN 95% INTERVAL SCORE
# ============================================================

score_global = combine(
    groupby(all_scores, :Model),
    :IS95 => mean => :IS95
)

sort!(
    score_global,
    :Model,
    by = x -> findfirst(==(x), model_names)
)

println("\n========================================")
println("GLOBAL 95% INTERVAL SCORE (MW)")
println("Evaluation origins: 21:52")
println("Lower is better")
println("========================================")

display(score_global)

# ============================================================
# 11. MEAN INTERVAL SCORE BY FORECAST HORIZON
# ============================================================

score_horizon = combine(
    groupby(all_scores, [:Model, :horizon]),
    :IS95 => mean => :IS95
)

sort!(score_horizon, [:Model, :horizon])

# ============================================================
# 12. MEAN INTERVAL SCORE BY FORECAST ORIGIN
# ============================================================

score_origin = combine(
    groupby(all_scores, [:Model, :origin_id]),
    :IS95 => mean => :IS95
)

sort!(score_origin, [:Model, :origin_id])

# ============================================================
# 13. SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(
        comparison_dir,
        "interval_score_95_global_20_32.csv"
    ),
    score_global
)

CSV.write(
    joinpath(
        comparison_dir,
        "interval_score_95_horizon_20_32.csv"
    ),
    score_horizon
)

CSV.write(
    joinpath(
        comparison_dir,
        "interval_score_95_origin_20_32.csv"
    ),
    score_origin
)

# Retain individual scores for horizon-specific DM tests

CSV.write(
    joinpath(
        comparison_dir,
        "interval_score_95_all_20_32.csv"
    ),
    all_scores
)

# ============================================================
# 14. 95% WINKLER INTERVAL SCORE PLOT
# ============================================================

p_IS95 = plot(
    xlabel = "Forecast horizon (hours)",
    ylabel = "95% interval score (MW)",
    legend = false,
    background_color = :white,
    background_color_subplot = :white,
    framestyle = :axes,
    grid = false,
    size = (650, 450),
    dpi = 300,
    linewidth = 2.2,
    tickfontsize = 18,
    xguidefontsize = 20,
    yguidefontsize = 20,
    legendfontsize = 12,
    margin = 5Plots.mm,
    xticks = 0:24:168,
    xlims = (1, 168)
)

for model in model_names

    sub = score_horizon[
        score_horizon.Model .== model, :
    ]

    sort!(sub, :horizon)

    plot!(
        p_IS95,
        sub.horizon,
        sub.IS95;
        label = model,
        color = model_colors[model],
        linestyle = model_styles[model],
        lw = 2.2
    )
end

display(p_IS95)

savefig(
    p_IS95,
    joinpath(
        comparison_dir,
        "interval_score_95_20_32.pdf"
    )
)

# ============================================================
# 15. GLOBAL SUMMARY
# ============================================================

println("\n95% WINKLER INTERVAL SCORE")
println("==============================")

for row in eachrow(score_global)

    @printf(
        "%-18s IS95 = %9.2f MW\n",
        row.Model,
        row.IS95
    )
end

# ============================================================
# 16. PERCENTAGE IMPROVEMENT OVER ALL BENCHMARKS
# ============================================================

tv_score = score_global[
    score_global.Model .== tv_label,
    :IS95
][1]

improvement_summary = DataFrame(
    Benchmark = String[],
    TVSAR_IS95 = Float64[],
    Benchmark_IS95 = Float64[],
    Improvement_pct = Float64[]
)

for b in benchmarks

    benchmark_score = score_global[
        score_global.Model .== b.name,
        :IS95
    ][1]

    improvement = 100 * (
        1 - tv_score / benchmark_score
    )

    push!(
        improvement_summary,
        (
            b.name,
            tv_score,
            benchmark_score,
            improvement
        )
    )

    @printf(
        "IS95 improvement over %-15s: %.2f%%\n",
        b.name,
        improvement
    )
end

display(improvement_summary)

CSV.write(
    joinpath(
        comparison_dir,
        "interval_score_95_improvement_20_32.csv"
    ),
    improvement_summary
)

println("\nAll results saved to:")
println(comparison_dir)