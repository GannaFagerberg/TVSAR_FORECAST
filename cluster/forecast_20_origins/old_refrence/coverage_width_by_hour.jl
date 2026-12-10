
using CSV
using DataFrames
using JLD2
using Statistics
using Printf

# ============================================================
# 1. SETTINGS
# ============================================================

# Already defined in your preceding 20/32 comparison script:
# results_dir
# comparison_dir
# best_name
# tv_label
# mstl_predictions
# msarima_predictions

levels = [80, 90, 95]
eval_origins = collect(21:52)
n_horizons = 168

# Individual TV-SAR forecast files
tv_dir = joinpath(results_dir, best_name)

@assert isdir(tv_dir) "TV-SAR directory not found: $tv_dir"

mkpath(comparison_dir)

println("Selected TV-SAR model: ", best_name)
println("Evaluation origins: ", first(eval_origins),
        ":", last(eval_origins))

# ============================================================
# 2. COVERAGE AND INTERVAL WIDTH
# ============================================================

function interval_metrics(lower, upper, actual)

    @assert size(lower) == size(upper) == size(actual)

    @assert all(isfinite, lower)
    @assert all(isfinite, upper)
    @assert all(isfinite, actual)
    @assert all(lower .<= upper)

    coverage = mean(
        (lower .<= actual) .& (actual .<= upper)
    )

    width = mean(upper .- lower)

    return coverage, width
end

# ============================================================
# 3. BENCHMARK INTERVAL COLUMN NAMES
# ============================================================

# Change these mappings if your benchmark CSV files
# use different column names.

interval_columns = Dict(
    80 => (:lower80, :upper80),
    90 => (:lower90, :upper90),
    95 => (:lower95, :upper95)
)

println("\nMSTL columns:")
println(names(mstl_predictions))

println("\nMSARIMA columns:")
println(names(msarima_predictions))

# ============================================================
# 4. ACTUAL DEMAND MATRIX
# ============================================================

# Rows: forecast origins 21:52
# Columns: forecast horizons 1:168

actual_matrix = Matrix{Float64}(
    undef,
    length(eval_origins),
    n_horizons
)

for (i, origin) in enumerate(eval_origins)

    df = mstl_predictions[
        mstl_predictions.origin_id .== origin, :
    ]

    sort!(df, :horizon)

    @assert nrow(df) == n_horizons
    @assert Int.(df.horizon) == collect(1:n_horizons)

    actual_matrix[i, :] = df.actual
end

@assert all(isfinite, actual_matrix)

# ============================================================
# 5. STORAGE FOR TV-SAR INTERVAL ENDPOINTS
# ============================================================

lower_arrays = Dict(
    level => zeros(length(eval_origins), n_horizons)
    for level in levels
)

upper_arrays = Dict(
    level => zeros(length(eval_origins), n_horizons)
    for level in levels
)

# Store reconstruction diagnostics
reconstruction_check = DataFrame(
    origin_id = Int[],
    max_median_difference_MW = Float64[],
    max_actual_difference_MW = Float64[],
    n_saved_draws = Int[]
)

# ============================================================
# 6. TV-SAR PREDICTIVE INTERVALS
# ============================================================

for (i, origin) in enumerate(eval_origins)

    file = joinpath(
        tv_dir,
        "origin_$(lpad(origin, 4, '0')).jld2"
    )

    @assert isfile(file) "Missing TV-SAR file: $file"

    JLD2.jldopen(file, "r") do f

        Y = f["yPred"]

        # Your saved structure is:
        # rows = 168 forecast horizons
        # columns = 1000 predictive trajectories

        @assert ndims(Y) == 2
        @assert size(Y, 1) == n_horizons

        @assert all(isfinite, Y)

        n_draws = size(Y, 2)

        # Transformation information specific to this origin
        center = Float64(f["center_value"])
        scale = Float64(f["scale_factor"])
        log_transform = Bool(f["log_transform"])

        @assert isfinite(center)
        @assert isfinite(scale)
        @assert scale > 0

        # ----------------------------------------------------
        # 6A. VERIFY ACTUAL OBSERVATIONS
        # ----------------------------------------------------

        actual_tv = vec(f["y_test_raw"])

        @assert length(actual_tv) == n_horizons

        actual_difference = maximum(
            abs.(actual_tv .- actual_matrix[i, :])
        )

        @assert isapprox(
            actual_difference, 0.0;
            atol=1e-5
        ) "TV-SAR and MSTL actual observations differ at origin $origin"

        # ----------------------------------------------------
        # 6B. VERIFY INVERSE TRANSFORMATION
        # ----------------------------------------------------

        stored_model_median = vec(f["medianPred_model"])
        stored_raw_median = vec(f["medianPred_raw"])

        @assert length(stored_model_median) == n_horizons
        @assert length(stored_raw_median) == n_horizons

        # Inverse transformation
        reconstructed_median = if log_transform
            exp.(center .+ scale .* stored_model_median)
        else
            center .+ scale .* stored_model_median
        end

        median_difference = maximum(
            abs.(reconstructed_median .- stored_raw_median)
        )

        # This should be extremely small if the inverse
        # transformation is correctly specified.
        @assert all(isapprox.(
            reconstructed_median,
            stored_raw_median;
            rtol=1e-5,
            atol=1e-3
        )) "Median reconstruction failed at origin $origin"

        push!(
            reconstruction_check,
            (
                origin,
                median_difference,
                actual_difference,
                n_draws
            )
        )

        # ----------------------------------------------------
        # 6C. CALCULATE PREDICTIVE INTERVALS
        # ----------------------------------------------------

        for level in levels

            alpha = (1 - level / 100) / 2

            for h in 1:n_horizons

                # Predictive quantiles on model scale
                lo_model = quantile(
                    view(Y, h, :),
                    alpha
                )

                hi_model = quantile(
                    view(Y, h, :),
                    1 - alpha
                )

                # Inverse transformation to original MW scale
                if log_transform

                    lower_arrays[level][i, h] =
                        exp(center + scale * lo_model)

                    upper_arrays[level][i, h] =
                        exp(center + scale * hi_model)

                else

                    lower_arrays[level][i, h] =
                        center + scale * lo_model

                    upper_arrays[level][i, h] =
                        center + scale * hi_model
                end
            end
        end
    end

    println(
        "Processed TV-SAR origin ",
        origin,
        " / ",
        last(eval_origins)
    )
end

display(reconstruction_check)

CSV.write(
    joinpath(comparison_dir, "TVSAR_reconstruction_check.csv"),
    reconstruction_check
)

# ============================================================
# 7. GLOBAL TV-SAR COVERAGE AND WIDTH
# ============================================================

tv_interval_results = DataFrame(
    Model = String[],
    Level = Int[],
    Coverage = Float64[],
    Width = Float64[]
)

for level in levels

    coverage, width = interval_metrics(
        lower_arrays[level],
        upper_arrays[level],
        actual_matrix
    )

    push!(
        tv_interval_results,
        (
            tv_label,
            level,
            coverage,
            width
        )
    )
end

println("\nTV-SAR global interval metrics:")
display(tv_interval_results)

# ============================================================
# 8. BENCHMARK COVERAGE AND WIDTH
# ============================================================

function benchmark_intervals(
    df,
    model_name,
    levels,
    interval_columns
)

    result = DataFrame(
        Model = String[],
        Level = Int[],
        Coverage = Float64[],
        Width = Float64[]
    )

    for level in levels

        lo_name, hi_name = interval_columns[level]

        @assert lo_name in propertynames(df) "Missing $lo_name in $model_name"
        @assert hi_name in propertynames(df) "Missing $hi_name in $model_name"

        lower = df[!, lo_name]
        upper = df[!, hi_name]

        coverage, width = interval_metrics(
            lower,
            upper,
            df.actual
        )

        push!(
            result,
            (model_name, level, coverage, width)
        )
    end

    return result
end

mstl_intervals = benchmark_intervals(
    mstl_predictions,
    "MSTL",
    levels,
    interval_columns
)

msarima_intervals = benchmark_intervals(
    msarima_predictions,
    "MSARIMA",
    levels,
    interval_columns
)

# ============================================================
# 9. COMBINE ALL THREE MODELS
# ============================================================

interval_all = vcat(
    tv_interval_results,
    mstl_intervals,
    msarima_intervals
)

interval_all.Coverage_pct =
    100 .* interval_all.Coverage

println("\n========================================")
println("EMPIRICAL COVERAGE AND INTERVAL WIDTH")
println("Evaluation origins: 21:52")
println("========================================")

display(interval_all)

# ============================================================
# 10. SAVE GLOBAL INTERVAL RESULTS
# ============================================================

CSV.write(
    joinpath(comparison_dir, "interval_metrics_20_32.csv"),
    interval_all
)

# ============================================================
# 11. TV-SAR COVERAGE AND WIDTH BY HORIZON
# ============================================================

tv_interval_horizon = DataFrame(
    Model = String[],
    Level = Int[],
    horizon = Int[],
    Coverage = Float64[],
    Width = Float64[]
)

for level in levels

    for h in 1:n_horizons

        coverage, width = interval_metrics(
            lower_arrays[level][:, h],
            upper_arrays[level][:, h],
            actual_matrix[:, h]
        )

        push!(
            tv_interval_horizon,
            (tv_label, level, h, coverage, width)
        )
    end
end

CSV.write(
    joinpath(comparison_dir, "TVSAR_interval_by_horizon.csv"),
    tv_interval_horizon
)

println("\nResults saved in:")
println(comparison_dir)

#reconstruction_check
#display(tv_interval_results)

###############################



using CSV
using DataFrames
using Statistics
using Plots
using Printf

# ============================================================
# 1. SETTINGS
# ============================================================

levels = [80, 90, 95]
eval_origins = collect(21:52)
n_horizons = 168

mkpath(comparison_dir)

# TV-SAR results already calculated:
# tv_interval_results
# tv_interval_horizon
# actual_matrix

println("MSTL columns: ", names(mstl_predictions))
println("MSARIMA columns: ", names(msarima_predictions))

# ============================================================
# 2. IDENTIFY BENCHMARK INTERVAL COLUMNS
# ============================================================

# Supports names such as:
# lower80 / upper80
# lower_80 / upper_80
# lo80 / hi80
# lower80_raw / upper80_raw
#
# If your CSVs use other names, add them below.

function find_interval_column(df, level, side)

    candidates = if side == :lower
        [
            "lower$(level)",
            "lower_$(level)",
            "lo$(level)",
            "lo_$(level)",
            "lower$(level)_raw",
            "lower_$(level)_raw",
            "pi$(level)_lower",
            "l$(level)"
        ]
    else
        [
            "upper$(level)",
            "upper_$(level)",
            "hi$(level)",
            "hi_$(level)",
            "upper$(level)_raw",
            "upper_$(level)_raw",
            "pi$(level)_upper",
            "u$(level)"
        ]
    end

    available = Dict(
        lowercase(String(c)) => c
        for c in propertynames(df)
    )

    for name in candidates
        if haskey(available, name)
            return available[name]
        end
    end

    error(
        "Cannot find $(side) $(level)% interval column.\n" *
        "Available columns: $(names(df))"
    )
end

# ============================================================
# 3. BUILD BENCHMARK INTERVAL MATRICES
# ============================================================

# Align all observations by origin and horizon.
# Output dimensions: 32 origins x 168 horizons.

function benchmark_interval_matrices(
    df, model_name, origins, n_horizons, levels
)

    n = length(origins)

    actual = Matrix{Float64}(undef, n, n_horizons)

    lower = Dict(
        level => Matrix{Float64}(undef, n, n_horizons)
        for level in levels
    )

    upper = Dict(
        level => Matrix{Float64}(undef, n, n_horizons)
        for level in levels
    )

    interval_cols = Dict(
        level => (
            find_interval_column(df, level, :lower),
            find_interval_column(df, level, :upper)
        )
        for level in levels
    )

    println("\n$model_name interval columns:")
    for level in levels
        println(level, "%: ", interval_cols[level])
    end

    for (i, origin) in enumerate(origins)

        sub = df[df.origin_id .== origin, :]
        sort!(sub, :horizon)

        @assert nrow(sub) == n_horizons
        @assert Int.(sub.horizon) == collect(1:n_horizons)

        actual[i, :] = Float64.(sub.actual)

        for level in levels
            lo_col, hi_col = interval_cols[level]

            lower[level][i, :] = Float64.(sub[!, lo_col])
            upper[level][i, :] = Float64.(sub[!, hi_col])
        end
    end

    @assert all(isfinite, actual)

    for level in levels
        @assert all(isfinite, lower[level])
        @assert all(isfinite, upper[level])
        @assert all(lower[level] .<= upper[level])
    end

    return (
        actual = actual,
        lower = lower,
        upper = upper
    )
end

mstl_int = benchmark_interval_matrices(
    mstl_predictions,
    "MSTL",
    eval_origins,
    n_horizons,
    levels
)

msarima_int = benchmark_interval_matrices(
    msarima_predictions,
    "MSARIMA",
    eval_origins,
    n_horizons,
    levels
)

# ============================================================
# 4. VALIDATE ACTUAL OBSERVATIONS
# ============================================================

@assert all(isapprox.(
    mstl_int.actual,
    actual_matrix;
    atol=1e-6,
    rtol=1e-10
)) "MSTL actual values differ from TV-SAR"

@assert all(isapprox.(
    msarima_int.actual,
    actual_matrix;
    atol=1e-6,
    rtol=1e-10
)) "MSARIMA actual values differ from TV-SAR"

println("\nAll three models use identical actual observations.")

# ============================================================
# 5. GLOBAL COVERAGE AND WIDTH
# ============================================================

benchmark_global = DataFrame(
    Model = String[],
    Level = Int[],
    Coverage = Float64[],
    Width = Float64[]
)

benchmark_horizon = DataFrame(
    Model = String[],
    Level = Int[],
    horizon = Int[],
    Coverage = Float64[],
    Width = Float64[]
)

for (model_name, data) in [
    ("MSTL", mstl_int),
    ("MSARIMA", msarima_int)
]
    for level in levels

        lo = data.lower[level]
        hi = data.upper[level]
        actual = data.actual

        # Global empirical coverage
        coverage = mean(
            (lo .<= actual) .& (actual .<= hi)
        )

        # Global average interval width (MW)
        width = mean(hi .- lo)

        push!(
            benchmark_global,
            (model_name, level, coverage, width)
        )

        # Horizon-specific metrics
        for h in 1:n_horizons

            coverage_h = mean(
                (lo[:, h] .<= actual[:, h]) .&
                (actual[:, h] .<= hi[:, h])
            )

            width_h = mean(
                hi[:, h] .- lo[:, h]
            )

            push!(
                benchmark_horizon,
                (model_name, level, h,
                 coverage_h, width_h)
            )
        end
    end
end

# ============================================================
# 6. COMBINE ALL THREE MODELS
# ============================================================

interval_all = vcat(
    tv_interval_results,
    benchmark_global
)

interval_horizon_all = vcat(
    tv_interval_horizon,
    benchmark_horizon
)

interval_all.Coverage_pct =
    100 .* interval_all.Coverage

interval_all.Nominal_pct =
    Float64.(interval_all.Level)

interval_all.Coverage_difference_pp =
    interval_all.Coverage_pct .-
    interval_all.Nominal_pct

sort!(interval_all, [:Level, :Model])
sort!(interval_horizon_all, [:Level, :Model, :horizon])

println("\n============================================")
println("GLOBAL COVERAGE AND WIDTH: ORIGINS 21-52")
println("============================================")

display(interval_all)

using CSV, DataFrames

df = CSV.read(
    joinpath(comparison_dir, "interval_metrics_20_32.csv"),
    DataFrame
)

df95 = df[df.Level .== 95, 
    [:Model, :Coverage_pct, :Width]]

display(df95)

# ============================================================
# 7. SAVE TABLES
# ============================================================

CSV.write(
    joinpath(comparison_dir, "interval_metrics_20_32.csv"),
    interval_all
)

CSV.write(
    joinpath(comparison_dir, "interval_by_horizon_20_32.csv"),
    interval_horizon_all
)

# ============================================================
# 8. PLOT SETTINGS
# ============================================================

model_order = [tv_label, "MSTL", "MSARIMA"]

model_colors = Dict(
    tv_label => colors[3],
    "MSTL" => colors[2],
    "MSARIMA" => colors[1]
)

model_styles = Dict(
    tv_label => :solid,
    "MSTL" => :dash,
    "MSARIMA" => :dot
)

default(
    background_color = :white,
    background_color_subplot = :white,
    framestyle = :axes,
    grid = false,
    linewidth = 2.5,
    legendfontsize = 10,
    guidefontsize = 12,
    tickfontsize = 10
)

# ============================================================
# 9. GLOBAL COVERAGE PLOT
# ============================================================

p_global_coverage = plot(
    xlabel = "Nominal coverage (%)",
    ylabel = "Empirical coverage (%)",
    legend = :topleft,
    xticks = levels,
    xlims = (78, 97),
    ylims = (0, 100),
    grid = false
)

for model in model_order

    sub = interval_all[interval_all.Model .== model, :]
    sort!(sub, :Level)

    plot!(
        p_global_coverage,
        sub.Level,
        sub.Coverage_pct;
        label = model,
        color = model_colors[model],
        linestyle = model_styles[model],
        marker = :circle,
        lw = 2.5
    )
end

plot!(
    p_global_coverage,
    levels,
    levels;
    color = :black,
    linestyle = :dash,
    lw = 1.5,
    label = "Nominal"
)

display(p_global_coverage)

savefig(
    p_global_coverage,
    joinpath(comparison_dir, "coverage_global.pdf")
)

# ============================================================
# 10. GLOBAL INTERVAL WIDTH PLOT
# ============================================================

p_global_width = plot(
    xlabel = "Nominal coverage (%)",
    ylabel = "Average interval width (MW)",
    legend = :topleft,
    xticks = levels,
    grid = false
)

for model in model_order

    sub = interval_all[interval_all.Model .== model, :]
    sort!(sub, :Level)

    plot!(
        p_global_width,
        sub.Level,
        sub.Width;
        label = model,
        color = model_colors[model],
        linestyle = model_styles[model],
        marker = :circle,
        lw = 2.5
    )
end

display(p_global_width)

savefig(
    p_global_width,
    joinpath(comparison_dir, "width_global.pdf")
)

# ============================================================
# 11. COVERAGE AND WIDTH BY FORECAST HORIZON
# ============================================================

level = 95

p_cov = plot(
    xlabel = "Forecast horizon (hours)",
    ylabel = "Coverage (%)",
    legend = :bottomleft,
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
    xlims = (1, 168),
    ylims = (0, 105)
)

for model in model_order

    sub = interval_horizon_all[
        (interval_horizon_all.Model .== model) .&
        (interval_horizon_all.Level .== level),
        :
    ]

    sort!(sub, :horizon)

    plot!(
        p_cov,
        sub.horizon,
        100 .* sub.Coverage;
        label = model,
        color = model_colors[model],
        linestyle = model_styles[model],
        lw = 2.2
    )
end

hline!(
    p_cov,
    [95];
    color = :black,
    linestyle = :dash,
    lw = 1.3,
    label = "Nominal 95%"
)

display(p_cov)

savefig(
    p_cov,
    joinpath(comparison_dir, "coverage_by_horizon_95.pdf")
)

# --------------------------------------------------------
# B. INTERVAL WIDTH BY HORIZON
# --------------------------------------------------------
level = 95

p_width = plot(
    xlabel = "Forecast horizon (hours)",
    ylabel = "Width (MW)",
    #legend = :topleft,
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

    sub = interval_horizon_all[
        (interval_horizon_all.Model .== model) .&
        (interval_horizon_all.Level .== level),
        :
    ]

    sort!(sub, :horizon)

    plot!(
        p_width,
        sub.horizon,
        sub.Width;
        label = model,
        color = model_colors[model],
        linestyle = model_styles[model],
        lw = 2.2
    )
end

display(p_width)

savefig(
    p_width,
    joinpath(comparison_dir, "width_by_horizon_95.pdf")
)

println("\n============================================")
println("All interval tables and plots saved to:")
println(comparison_dir)
println("============================================")
