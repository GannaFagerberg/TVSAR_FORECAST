using CSV, DataFrames, Statistics, Plots

# ============================================================
# FUNCTION: Coverage and width from forecast files
# ============================================================

function extract_interval_metrics(folder, model_name)

    files = sort(filter(
        f -> occursin(r"^origin_\d{4}\.csv$", f),
        readdir(folder)
    ))

    @assert !isempty(files) "No forecast files found in $folder"

    df = vcat(
        [CSV.read(joinpath(folder, f), DataFrame) for f in files]...
    )

    @assert nrow(df) == nrow(unique(df, [:origin_id, :horizon]))
    @assert all(.!ismissing.(df.actual))

    for level in (80, 90, 95)

        lower = df[!, Symbol("lower$level")]
        upper = df[!, Symbol("upper$level")]

        @assert all(.!ismissing.(lower)) && all(.!ismissing.(upper))
        @assert all(lower .<= upper)

        df[!, Symbol("coverage$level")] =
            Float64.((lower .<= df.actual) .& (df.actual .<= upper))

        df[!, Symbol("width$level")] =
            upper .- lower
    end

    # Global metrics: pool all origins and horizons
    global_df = DataFrame(
        Model = [model_name]
    )

    for level in (80, 90, 95)
        global_df[!, Symbol("coverage$level")] =
            [mean(df[!, Symbol("coverage$level")])]

        global_df[!, Symbol("width$level")] =
            [mean(df[!, Symbol("width$level")])]
    end

    # Horizon-specific metrics: average across origins
    operations = [
        col => mean => col
        for col in [
            :coverage80, :coverage90, :coverage95,
            :width80, :width90, :width95
        ]
    ]

    horizon_df = combine(
        groupby(df, :horizon),
        operations...
    )

    sort!(horizon_df, :horizon)

    insertcols!(
        horizon_df, 1,
        :Model => fill(model_name, nrow(horizon_df))
    )

    println("$model_name: $(length(files)) origin files, $(nrow(df)) forecasts")

    return global_df, horizon_df
end


using Plots
using DataFrames

# ============================================================
# Plot coverage and interval width across forecast horizons
# ============================================================

function plot_interval_comparison(df, level)

    coverage_col = Symbol("coverage$level")
    width_col = Symbol("width$level")

    p_cov = plot(
        xlabel = "Forecast horizon (hours)",
        ylabel = "Empirical coverage",
        legend = :bottomleft,
        grid = false,
        ylims = (0, 1),
        size = (850, 450)
    )

    p_width = plot(
        xlabel = "Forecast horizon (hours)",
        ylabel = "Mean interval width (MW)",
        legend = :topleft,
        grid = false,
        size = (850, 450)
    )

    for group in groupby(df, :Model)

        sorted = sort(group, :horizon)
        model = first(sorted.Model)

        plot!(
            p_cov,
            sorted.horizon,
            sorted[!, coverage_col];
            label = model,
            lw = 2.5
        )

        plot!(
            p_width,
            sorted.horizon,
            sorted[!, width_col];
            label = model,
            lw = 2.5
        )
    end

    # Nominal coverage reference
    hline!(
        p_cov,
        [level / 100];
        color = :black,
        linestyle = :dash,
        lw = 2,
        label = "Nominal $(level)%"
    )

    return p_cov, p_width
end
# ============================================================
# EXTRACT MSTL AND MSARIMA
# ============================================================

base_dir = raw"C:\Users\Anna Fagerberg\Desktop\results"

mstl_interval_global, mstl_interval_horizon =
    extract_interval_metrics(
        joinpath(base_dir, "mstl"),
        "MSTL"
    )

msarima_interval_global, msarima_interval_horizon =
    extract_interval_metrics(
        joinpath(base_dir, "msarima_fixed"),
        "MSARIMA"
    )

### TVSAR
println(names(model_summary))
println(names(horizon_summary))

using JLD2

#tvsar_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_24\SAR123"
tvsar_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1\SAR131"


files = sort(filter(
    f -> occursin(r"^origin_\d{4}\.jld2$", f),
    readdir(tvsar_dir)
))

println("Number of origins: ", length(files))

sample_file = joinpath(tvsar_dir, first(files))

jldopen(sample_file, "r") do f
    for k in keys(f)
        x = f[k]

        println(
            k,
            " | type: ", typeof(x),
            " | size: ",
            x isa AbstractArray ? size(x) : "not array"
        )
    end
end


using JLD2, CSV, DataFrames, Statistics, Plots

# ============================================================
# TV-SAR: Coverage and width
# ============================================================

tvsar_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1\SAR131"

#tvsar_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_24\SAR131"

files = sort(filter(
    f -> occursin(r"^origin_\d{4}\.jld2$", f),
    readdir(tvsar_dir)
))

@assert length(files) == 52

function extract_tvsar_intervals(files, folder)

    all_results = DataFrame[]

    for file in files

        d = load(joinpath(folder, file))

        Y = d["yPred"]             # 168 × 1000
        actual = d["y_test_raw"]   # Original scale
        median_model = d["medianPred_model"]
        median_raw = d["medianPred_raw"]
        horizons = d["forecastHorizons"]

        @assert size(Y, 1) == length(actual) == length(horizons)
        @assert all(isfinite, Y)

        # Reconstruct and validate original-scale transformation
        x = median_model

        if d["log_transform"]
            @assert all(median_raw .> 0)
            z = log.(median_raw)
        else
            z = median_raw
        end

        @assert var(x) > 1e-12

        b = sum((x .- mean(x)) .* (z .- mean(z))) /
            sum((x .- mean(x)).^2)

        a = mean(z) - b * mean(x)

        @assert b > 0 "Unexpected decreasing scale transformation"

        fitted_raw = d["log_transform"] ?
            exp.(a .+ b .* x) :
            a .+ b .* x

        relative_error = maximum(
            abs.(fitted_raw .- median_raw) ./
            max.(abs.(median_raw), 1.0)
        )

        @assert relative_error < 1e-3 """
        Cannot verify inverse transformation for $file.
        Check the original forecasting transformation code.
        """

        # Transform predictive draws to original scale
        Yraw = d["log_transform"] ?
            exp.(a .+ b .* Y) :
            a .+ b .* Y

        nH = length(horizons)

        result = DataFrame(
            origin_id = fill(d["origin_id"], nH),
            horizon = horizons
        )

        for level in (80, 90, 95)

            alpha = 1 - level / 100

            lower = [
                quantile(view(Yraw, h, :), alpha / 2)
                for h in 1:nH
            ]

            upper = [
                quantile(view(Yraw, h, :), 1 - alpha / 2)
                for h in 1:nH
            ]

            result[!, Symbol("coverage$level")] =
                Float64.((lower .<= actual) .& (actual .<= upper))

            result[!, Symbol("width$level")] =
                upper .- lower
        end

        push!(all_results, result)
    end

    return vcat(all_results...)
end

tvsar_intervals = extract_tvsar_intervals(
    files,
    tvsar_dir
)

println("Total forecasts: ", nrow(tvsar_intervals))

interval_cols = [
    :coverage80, :coverage90, :coverage95,
    :width80, :width90, :width95
]

# Global
tvsar_interval_global = DataFrame(
    Model = ["TV-SAR(1,2,3)"]
)

for col in interval_cols
    tvsar_interval_global[!, col] =
        [mean(tvsar_intervals[!, col])]
end

# By horizon
tvsar_interval_horizon = combine(
    groupby(tvsar_intervals, :horizon),
    [col => mean => col for col in interval_cols]...
)

sort!(tvsar_interval_horizon, :horizon)

insertcols!(
    tvsar_interval_horizon,
    1,
    :Model => fill(
        "TV-SAR(1,2,3)",
        nrow(tvsar_interval_horizon)
    )
)

display(tvsar_interval_global)

###############################
## COMBINE ALL results#########
###############################

interval_global_all = vcat(
    tvsar_interval_global,
    mstl_interval_global,
    msarima_interval_global
)

interval_horizon_all = vcat(
    tvsar_interval_horizon,
    mstl_interval_horizon,
    msarima_interval_horizon
)

display(interval_global_all)

comparison_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\MODEL_COMPARISON"

mkpath(comparison_dir)

CSV.write(
    joinpath(comparison_dir, "interval_global.csv"),
    interval_global_all
)

CSV.write(
    joinpath(comparison_dir, "interval_horizon.csv"),
    interval_horizon_all
)

###############################
# PLOTS###################
###################


for level in (80, 90, 95)

    p_cov, p_width = plot_interval_comparison(
        interval_horizon_all,
        level
    )

    display(p_cov)
    display(p_width)

    savefig(
        p_cov,
        joinpath(comparison_dir, "coverage$(level).pdf")
    )

    savefig(
        p_width,
        joinpath(comparison_dir, "width$(level).pdf")
    )
end

### Coverga vs width

p = plot(
    xlabel = "Empirical coverage",
    ylabel = "Mean interval width",
    legend = :outerright,
    grid = false
)

for level in (80, 90, 95)

    scatter!(
        p,
        interval_global_all[!, Symbol("coverage$level")],
        interval_global_all[!, Symbol("width$level")];
        label = "$(level)% interval",
        markersize = 7
    )
end

display(p)