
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

mstl_dir = joinpath(base_dir, "mstl")
msarima_dir = joinpath(base_dir, "msarima_fixed")

comparison_dir = joinpath(
    results_dir,
    "MODEL_COMPARISON_20_32"
)

mkpath(comparison_dir)

selection_origins = collect(1:20)
eval_origins = collect(21:52)

n_horizons = 168
levels = (80, 90, 95)

# ============================================================
# 2. SELECT BEST TV-SAR USING FIRST 20 ORIGINS
# ============================================================

#combined_results = JLD2.load(joinpath(results_dir, "combined_results_24.jld2"))
combined_results = JLD2.load(joinpath(results_dir, "combined_results.jld2"))

combined = combined_results["models"]

selection_ranking = DataFrame(
    model = String[],
    mean_LPS = Float64[]
)

for (model, data) in combined

    origins = Int.(data["completed_origins"])
    LPS = data["LPSs"]

    idx = [findfirst(==(o), origins)
           for o in selection_origins]

    @assert all(!isnothing, idx)
    @assert size(LPS, 2) == n_horizons

    push!(
        selection_ranking,
        (model, mean(LPS[Int.(idx), :]))
    )
end

@assert nrow(selection_ranking) == 27

sort!(selection_ranking, :mean_LPS, rev=true)

best_name = selection_ranking.model[1]

p = parse.(Int, string.(collect(best_name[4:6])))

tv_label = "TV-SAR($(p[1]),$(p[2]),$(p[3]))"

tvsar_dir = joinpath(results_dir, best_name)

@assert isdir(tvsar_dir)

println("Selected model: ", tv_label)
println("Mean selection LPS: ",
        selection_ranking.mean_LPS[1])

# ============================================================
# 3. PLOTTING SETTINGS
# ============================================================

model_names = [
    tv_label,
    "MSTL",
    "MSARIMA"
]

model_colors = [
    :dodgerblue,
    :darkorange,
    :forestgreen
]

default(
    background_color = :white,
    background_color_subplot = :white,
    framestyle = :axes,
    grid = false,
    size = (850, 450),
    linewidth = 2.5,
    legendfontsize = 11,
    guidefontsize = 13,
    tickfontsize = 11
)

# ============================================================
# 4. INTERVAL SCORE
# ============================================================

function interval_score(y, lower, upper, level)

    alpha = 1 - level / 100

    return (upper - lower) +
           (2 / alpha) * max(lower - y, 0) +
           (2 / alpha) * max(y - upper, 0)
end

# ============================================================
# 5. COMPUTE IS AND WIS
# ============================================================

function add_interval_scores!(df)

    @assert all(isfinite, df.actual)
    @assert all(isfinite, df.median)

    for level in levels

        lower = df[!, Symbol("lower$level")]
        upper = df[!, Symbol("upper$level")]

        @assert all(isfinite, lower)
        @assert all(isfinite, upper)
        @assert all(lower .<= upper)

        df[!, Symbol("IS$level")] =
            interval_score.(
                df.actual,
                lower,
                upper,
                level
            )
    end

    # Weighted interval score:
    # median weight = 0.5
    # interval weights = alpha / 2

    df.WIS = (
        0.5 .* abs.(df.actual .- df.median) .+
        0.10 .* df.IS80 .+
        0.05 .* df.IS90 .+
        0.025 .* df.IS95
    ) ./ 3.5

    return df
end

# ============================================================
# 6. READ MSTL AND MSARIMA: ORIGINS 21:52
# ============================================================

function read_R_forecasts(folder, model_name)

    dfs = DataFrame[]

    for origin in eval_origins

        file = joinpath(
            folder,
            "origin_$(lpad(origin, 4, '0')).csv"
        )

        @assert isfile(file) "Missing file: $file"

        df = CSV.read(file, DataFrame)

        @assert all(c -> c in names(df),
            ["horizon", "actual", "median"])

        @assert nrow(df) == n_horizons

        sort!(df, :horizon)

        @assert Int.(df.horizon) ==
                collect(1:n_horizons)

        if "origin_id" in names(df)
            @assert all(df.origin_id .== origin)
        end

        df.origin_id = fill(origin, n_horizons)
        df.Model = fill(model_name, n_horizons)

        # Verify that required intervals are available
        for level in levels
            @assert Symbol("lower$level") in propertynames(df)
            @assert Symbol("upper$level") in propertynames(df)
        end

        add_interval_scores!(df)

        push!(dfs, df)
    end

    result = vcat(dfs...)

    @assert nrow(result) ==
            length(eval_origins) * n_horizons

    println(
        "$model_name: $(length(eval_origins)) origins, ",
        "$(nrow(result)) forecasts"
    )

    return result
end

mstl_df = read_R_forecasts(
    mstl_dir,
    "MSTL"
)

msarima_df = read_R_forecasts(
    msarima_dir,
    "MSARIMA"
)

# ============================================================
# 7. READ TV-SAR PREDICTIVE DRAWS: ORIGINS 21:52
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

        # Rows: forecast horizons
        # Columns: saved predictive trajectories
        @assert ndims(Y) == 2
        @assert size(Y, 1) == n_horizons
        @assert size(Y, 2) > 0
        @assert all(isfinite, Y)

        actual = vec(f["y_test_raw"])
        median_model = vec(f["medianPred_model"])
        median_raw = vec(f["medianPred_raw"])
        horizons = vec(f["forecastHorizons"])

        @assert horizons == collect(1:n_horizons)

        # Origin-specific inverse transformation
        center = Float64(f["center_value"])
        scale = Float64(f["scale_factor"])
        log_transform = Bool(f["log_transform"])

        @assert scale > 0
        @assert isfinite(center)
        @assert isfinite(scale)

        # Verify transformation using stored medians
        reconstructed = if log_transform
            exp.(center .+ scale .* median_model)
        else
            center .+ scale .* median_model
        end

        @assert all(isapprox.(
            reconstructed,
            median_raw;
            atol=1e-3,
            rtol=1e-6
        )) "Inverse transformation failed at origin $origin"

        result = DataFrame(
            Model = fill(tv_label, n_horizons),
            origin_id = fill(origin, n_horizons),
            horizon = horizons,
            actual = actual,
            median = median_raw
        )

        # ----------------------------------------------------
        # Prediction intervals on original MW scale
        # ----------------------------------------------------

        for level in levels

            alpha = 1 - level / 100

            lower_model = [
                quantile(view(Y, h, :), alpha / 2)
                for h in 1:n_horizons
            ]

            upper_model = [
                quantile(view(Y, h, :), 1 - alpha / 2)
                for h in 1:n_horizons
            ]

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

            @assert all(isfinite, lower)
            @assert all(isfinite, upper)

            result[!, Symbol("lower$level")] = lower
            result[!, Symbol("upper$level")] = upper
        end

        add_interval_scores!(result)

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
sort!(mstl_df, [:origin_id, :horizon])
sort!(msarima_df, [:origin_id, :horizon])

for benchmark in (mstl_df, msarima_df)

    @assert tvsar_df.origin_id == benchmark.origin_id
    @assert tvsar_df.horizon == benchmark.horizon

    @assert all(isapprox.(
        tvsar_df.actual,
        benchmark.actual;
        atol=1e-5,
        rtol=1e-10
    )) "Actual demand differs between models"
end

println("Actual observations verified across all models.")

# ============================================================
# 9. COMBINE INTERVAL SCORES
# ============================================================

metric_cols = [
    :IS80,
    :IS90,
    :IS95,
    :WIS
]

function keep_scores(df)

    return select(
        df,
        :Model,
        :origin_id,
        :horizon,
        metric_cols...
    )
end

all_scores = vcat(
    keep_scores(tvsar_df),
    keep_scores(mstl_df),
    keep_scores(msarima_df)
)

# ============================================================
# 10. GLOBAL INTERVAL SCORES
# ============================================================

score_global = combine(
    groupby(all_scores, :Model),
    [c => mean => c for c in metric_cols]...
)

sort!(
    score_global,
    :Model,
    by = x -> findfirst(==(x), model_names)
)

println("\n========================================")
println("GLOBAL INTERVAL SCORES")
println("Evaluation origins: 21:52")
println("Lower is better")
println("========================================")

display(score_global)

# ============================================================
# 11. INTERVAL SCORES BY FORECAST HORIZON
# ============================================================

score_horizon = combine(
    groupby(all_scores, [:Model, :horizon]),
    [c => mean => c for c in metric_cols]...
)

sort!(score_horizon, [:Model, :horizon])

# ============================================================
# 12. SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(comparison_dir, "interval_scores_global_20_32.csv"),
    score_global
)

CSV.write(
    joinpath(comparison_dir, "interval_scores_horizon_20_32.csv"),
    score_horizon
)

# Save origin-level scores for subsequent DM tests
score_origin = combine(
    groupby(all_scores, [:Model, :origin_id]),
    [c => mean => c for c in metric_cols]...
)

CSV.write(
    joinpath(comparison_dir, "interval_scores_origin_20_32.csv"),
    score_origin
)

# ============================================================
# 13. GENERAL PLOTTING FUNCTION
# ============================================================

function plot_score(df, metric, ylabel)

    p = plot(
        xlabel = "Forecast horizon (hours)",
        ylabel = ylabel,
        xlims = (1, n_horizons),
        legend = :topleft,
        grid = false,
        size = (850, 450)
    )

    for (model, color) in zip(model_names, model_colors)

        sub = sort(
            filter(:Model => ==(model), df),
            :horizon
        )

        plot!(
            p,
            sub.horizon,
            sub[!, metric];
            label = model,
            color = color,
            lw = 2.5
        )
    end

    return p
end

# ============================================================
# 14. INTERVAL SCORE PLOTS
# ============================================================

for level in levels

    p_IS = plot_score(
        score_horizon,
        Symbol("IS$level"),
        "Mean interval score (MW)"
    )

    display(p_IS)

    savefig(
        p_IS,
        joinpath(
            comparison_dir,
            "interval_score_$(level)_20_32.pdf"
        )
    )
end

# ============================================================
# 14b. 95% WINKLER INTERVAL SCORE BY FORECAST HORIZON
# ============================================================

model_order = [tv_label, "MSTL", "MSARIMA"]

model_colors = Dict(
    tv_label  => colors[3],
    "MSTL"    => colors[1],
    "MSARIMA" => colors[2]
)

model_styles = Dict(
    tv_label  => :solid,
    "MSTL"    => :dash,
    "MSARIMA" => :dot
)

p_IS95 = plot(
    xlabel = "Forecast horizon (hours)",
    ylabel = "WIS (MW)",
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

for model in model_order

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
    joinpath(comparison_dir, "interval_score_95_20_32.pdf")
)

# ============================================================
# 15. WEIGHTED INTERVAL SCORE PLOT
# ============================================================

p_WIS = plot_score(
    score_horizon,
    :WIS,
    "Mean weighted interval score (MW)"
)

display(p_WIS)

savefig(
    p_WIS,
    joinpath(comparison_dir, "WIS_20_32.pdf")
)

# ============================================================
# 16. PRINT GLOBAL SUMMARY
# ============================================================

println("\nINTERVAL SCORE SUMMARY")
println("======================")

for row in eachrow(score_global)

    @printf(
        "%-18s IS80 = %9.2f  IS90 = %9.2f  IS95 = %9.2f  WIS = %9.2f\n",
        row.Model,
        row.IS80,
        row.IS90,
        row.IS95,
        row.WIS
    )
end

println("\nAll results saved to:")
println(comparison_dir)

#display(score_global)
#display(select(score_global, :Model, :WIS))

display(score_global)


tv_wis = score_global[
    score_global.Model .== tv_label, :WIS
][1]

for benchmark in ["MSTL", "MSARIMA"]

    benchmark_wis = score_global[
        score_global.Model .== benchmark, :WIS
    ][1]

    improvement = 100 * (1 - tv_wis / benchmark_wis)

    println(
        "WIS improvement over $benchmark: ",
        round(improvement, digits=2),
        "%"
    )
end