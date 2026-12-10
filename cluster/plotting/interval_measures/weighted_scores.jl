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

tvsar_dir = joinpath(
    base_dir,
    "AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1",
    "SAR123"
)

mstl_dir = joinpath(base_dir, "mstl")
msarima_dir = joinpath(base_dir, "msarima_fixed")

comparison_dir = joinpath(base_dir, "MODEL_COMPARISON")
mkpath(comparison_dir)

H = 168
N = 52

levels = (80, 90, 95)

model_names = [
    "TV-SAR(1,2,3)",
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
# 2. INTERVAL SCORE
# ============================================================

function interval_score(y, lower, upper, level)

    α = 1 - level / 100

    return (upper - lower) +
           (2 / α) * max(lower - y, 0) +
           (2 / α) * max(y - upper, 0)
end

# ============================================================
# 3. CALCULATE COVERAGE, WIDTH, IS AND WIS
# ============================================================

function add_interval_metrics!(df)

    for level in levels

        lower = df[!, Symbol("lower$level")]
        upper = df[!, Symbol("upper$level")]

        @assert all(isfinite, lower)
        @assert all(isfinite, upper)
        @assert all(lower .<= upper)

        df[!, Symbol("coverage$level")] =
            Float64.(
                (lower .<= df.actual) .&
                (df.actual .<= upper)
            )

        df[!, Symbol("width$level")] =
            upper .- lower

        df[!, Symbol("IS$level")] =
            interval_score.(
                df.actual,
                lower,
                upper,
                level
            )
    end

    # Weighted interval score
    df.WIS = (
        0.5 .* abs.(df.actual .- df.median) .+
        0.10 .* df.IS80 .+
        0.05 .* df.IS90 .+
        0.025 .* df.IS95
    ) ./ 3.5

    return df
end

# ============================================================
# 4. READ MSTL AND MSARIMA FORECASTS
# ============================================================

function read_R_forecasts(folder, model_name)

    files = sort(filter(
        f -> occursin(r"^origin_\d{4}\.csv$", f),
        readdir(folder)
    ))

    @assert length(files) == N

    df = vcat(
        [CSV.read(joinpath(folder, f), DataFrame)
         for f in files]...
    )

    @assert nrow(df) == N * H
    @assert nrow(unique(df, [:origin_id, :horizon])) == N * H
    @assert all(isfinite, df.actual)
    @assert all(isfinite, df.median)

    df.Model = fill(model_name, nrow(df))

    add_interval_metrics!(df)

    println(
        "$model_name: $(length(files)) origins, ",
        "$(nrow(df)) forecasts"
    )

    return df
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
# 5. READ TV-SAR PREDICTIVE DRAWS
# ============================================================

files = sort(filter(
    f -> occursin(r"^origin_\d{4}\.jld2$", f),
    readdir(tvsar_dir)
))

@assert length(files) == N

tvsar_results = DataFrame[]

for file in files

    d = load(joinpath(tvsar_dir, file))

    Y = d["yPred"]

    actual = d["y_test_raw"]
    median_model = d["medianPred_model"]
    median_raw = d["medianPred_raw"]
    horizons = d["forecastHorizons"]

    @assert size(Y, 1) == H
    @assert length(actual) == H
    @assert size(Y, 2) > 0
    @assert all(isfinite, Y)
    @assert all(isfinite, actual)

    # --------------------------------------------------------
    # Reconstruct original-scale transformation
    # --------------------------------------------------------

    x = median_model

    if d["log_transform"]
        @assert all(median_raw .> 0)
        z = log.(median_raw)
    else
        z = median_raw
    end

    @assert var(x) > 1e-12

    b = sum(
        (x .- mean(x)) .* (z .- mean(z))
    ) / sum((x .- mean(x)).^2)

    a = mean(z) - b * mean(x)

    @assert b > 0

    reconstructed = d["log_transform"] ?
        exp.(a .+ b .* x) :
        a .+ b .* x

    relative_error = maximum(
        abs.(reconstructed .- median_raw) ./
        max.(abs.(median_raw), 1.0)
    )

    @assert relative_error < 1e-3 """
    Cannot verify inverse transformation for $file.
    Check the original forecasting transformation code.
    """

    # --------------------------------------------------------
    # Prepare forecast results
    # --------------------------------------------------------

    df = DataFrame(
        Model = fill("TV-SAR(1,2,3)", H),
        origin_id = fill(d["origin_id"], H),
        horizon = horizons,
        actual = actual,
        median = median_raw
    )

    # --------------------------------------------------------
    # Prediction intervals
    #
    # IMPORTANT:
    # Calculate quantiles BEFORE inverse transformation.
    # This avoids overflow from extreme individual draws.
    # --------------------------------------------------------

    for level in levels

        α = 1 - level / 100

        lower_model = [
            quantile(view(Y, h, :), α / 2)
            for h in 1:H
        ]

        upper_model = [
            quantile(view(Y, h, :), 1 - α / 2)
            for h in 1:H
        ]

        if d["log_transform"]

            lower_arg = a .+ b .* lower_model
            upper_arg = a .+ b .* upper_model

            @assert all(
                lower_arg .<= log(floatmax(Float64))
            )

            @assert all(
                upper_arg .<= log(floatmax(Float64))
            )

            lower = exp.(lower_arg)
            upper = exp.(upper_arg)

        else

            lower = a .+ b .* lower_model
            upper = a .+ b .* upper_model

        end

        @assert all(isfinite, lower)
        @assert all(isfinite, upper)
        @assert all(lower .<= upper)

        df[!, Symbol("lower$level")] = lower
        df[!, Symbol("upper$level")] = upper
    end

    add_interval_metrics!(df)

    push!(tvsar_results, df)
end

tvsar_df = vcat(tvsar_results...)

@assert nrow(tvsar_df) == N * H

println(
    "TV-SAR: $N origins, $(nrow(tvsar_df)) forecasts"
)

# ============================================================
# 6. VERIFY SAME FORECAST ORIGINS AND ACTUAL VALUES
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
        atol = 1e-2,
        rtol = 1e-5
    )) "Actual demand values differ between models"
end

# ============================================================
# 7. COMBINE ALL METHODS
# ============================================================

metric_cols = [
    :coverage80, :coverage90, :coverage95,
    :width80, :width90, :width95,
    :IS80, :IS90, :IS95,
    :WIS
]

function keep_metrics(df)

    select(
        df,
        :Model,
        :origin_id,
        :horizon,
        metric_cols...
    )
end

all_df = vcat(
    keep_metrics(tvsar_df),
    keep_metrics(mstl_df),
    keep_metrics(msarima_df)
)

# ============================================================
# 8. GLOBAL METRICS
# ============================================================

global_all = combine(
    groupby(all_df, :Model),
    [c => mean => c for c in metric_cols]...
)

# ============================================================
# 9. METRICS BY FORECAST HORIZON
# ============================================================

horizon_all = combine(
    groupby(all_df, [:Model, :horizon]),
    [c => mean => c for c in metric_cols]...
)

sort!(
    global_all,
    :Model,
    by = x -> findfirst(==(x), model_names)
)

sort!(horizon_all, [:Model, :horizon])

# ============================================================
# 10. DISPLAY GLOBAL METRICS
# ============================================================

println("\nGLOBAL INTERVAL COMPARISON")
println("==========================")

show(
    stdout,
    MIME"text/plain"(),
    global_all;
    allrows = true,
    allcols = true
)

println()

# ============================================================
# 11. SAVE CSV TABLES
# ============================================================

CSV.write(
    joinpath(comparison_dir, "interval_global.csv"),
    global_all
)

CSV.write(
    joinpath(comparison_dir, "interval_horizon.csv"),
    horizon_all
)

# ============================================================
# 12. GENERAL PLOTTING FUNCTION
# ============================================================

function plot_metric(df, metric, ylabel; level=nothing)

    p = plot(
        xlabel = "Forecast horizon (hours)",
        ylabel = ylabel,
        xlims = (1, H),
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

    if level !== nothing

        hline!(
            p,
            [level / 100];
            label = "Nominal $(level)%",
            color = :black,
            linestyle = :dash,
            lw = 2
        )

        plot!(p, ylims = (0, 1.01))
    end

    return p
end

# ============================================================
# 13. COVERAGE, WIDTH, AND INTERVAL SCORE PLOTS
# ============================================================

for level in levels

    # Coverage
    p_cov = plot_metric(
        horizon_all,
        Symbol("coverage$level"),
        "Empirical coverage";
        level = level
    )

    # Width
    p_width = plot_metric(
        horizon_all,
        Symbol("width$level"),
        "Mean interval width (MW)"
    )

    # Interval score
    p_IS = plot_metric(
        horizon_all,
        Symbol("IS$level"),
        "Mean interval score (MW)"
    )

    display(p_cov)
    display(p_width)
    display(p_IS)

    savefig(
        p_cov,
        joinpath(
            comparison_dir,
            "coverage$(level).pdf"
        )
    )

    savefig(
        p_width,
        joinpath(
            comparison_dir,
            "width$(level).pdf"
        )
    )

    savefig(
        p_IS,
        joinpath(
            comparison_dir,
            "interval_score$(level).pdf"
        )
    )
end

# ============================================================
# 14. WEIGHTED INTERVAL SCORE PLOT
# ============================================================

p_WIS = plot_metric(
    horizon_all,
    :WIS,
    "Mean weighted interval score (MW)"
)

display(p_WIS)

savefig(
    p_WIS,
    joinpath(comparison_dir, "WIS.pdf")
)

# ============================================================
# 15. PRINT INTERVAL SCORE SUMMARY
# ============================================================

println("\nINTERVAL SCORE SUMMARY")
println("======================")

for row in eachrow(global_all)

    @printf(
        "%-17s IS80 = %9.2f  IS90 = %9.2f  IS95 = %9.2f  WIS = %9.2f\n",
        row.Model,
        row.IS80,
        row.IS90,
        row.IS95,
        row.WIS
    )
end

println("\nAll results saved to:")
println(comparison_dir)