
using Dates
using DataFrames
using Statistics
using CSV
using Plots

# ============================================================
# 1. READ FORECAST TIMESTAMPS
# ============================================================

weekday_matrix = Matrix{Int}(
    undef, length(eval_origins), n_horizons
)

for (i, origin) in enumerate(eval_origins)

    file = joinpath(
        tv_dir,
        "origin_$(lpad(origin, 4, '0')).jld2"
    )

    JLD2.jldopen(file, "r") do f

        timestamps = vec(f["timestamp_test"])

        @assert length(timestamps) == n_horizons

        for h in 1:n_horizons

            # Monday = 1, ..., Sunday = 7
            t = DateTime(string(timestamps[h]))
            weekday_matrix[i, h] = dayofweek(t)

        end
    end
end

day_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

# ============================================================
# 2. COMPUTE COVERAGE AND WIDTH BY WEEKDAY
# ============================================================

day_results = DataFrame(
    Model = String[],
    Level = Int[],
    Day = Int[],
    Weekday = String[],
    N = Int[],
    Coverage = Float64[],
    Width = Float64[]
)

model_intervals = [
    (
        tv_label,
        lower_arrays,
        upper_arrays
    ),
    (
        "MSTL",
        mstl_int.lower,
        mstl_int.upper
    ),
    (
        "MSARIMA",
        msarima_int.lower,
        msarima_int.upper
    )
]

for (model, lower, upper) in model_intervals

    for level in levels

        for day in 1:7

            mask = weekday_matrix .== day

            lo = lower[level][mask]
            hi = upper[level][mask]
            y = actual_matrix[mask]

            @assert !isempty(y)

            coverage = mean(
                (lo .<= y) .& (y .<= hi)
            )

            width = mean(hi .- lo)

            push!(
                day_results,
                (
                    model,
                    level,
                    day,
                    day_names[day],
                    length(y),
                    coverage,
                    width
                )
            )
        end
    end
end

display(day_results)

CSV.write(
    joinpath(comparison_dir, "interval_by_weekday.csv"),
    day_results
)

# ============================================================
# 3. PLOT BY WEEKDAY
# ============================================================

for level in levels

    p_cov = plot(
        xlabel = "Day of the week",
        ylabel = "Empirical coverage (%)",
        title = "$(level)% prediction intervals",
        xticks = (1:7, day_names),
        xrotation = 35,
        ylims = (0, 105),
        legend = :bottomleft,
        grid = false
    )

    p_width = plot(
        xlabel = "Day of the week",
        ylabel = "Average interval width (MW)",
        title = "$(level)% prediction intervals",
        xticks = (1:7, day_names),
        xrotation = 35,
        legend = :topleft,
        grid = false
    )

    for model in model_order

        sub = day_results[
            (day_results.Model .== model) .&
            (day_results.Level .== level),
            :
        ]

        sort!(sub, :Day)

        plot!(
            p_cov,
            sub.Day,
            100 .* sub.Coverage;
            label = model,
            color = model_colors[model],
            lw = 2.5,
            marker = :circle
        )

        plot!(
            p_width,
            sub.Day,
            sub.Width;
            label = model,
            color = model_colors[model],
            lw = 2.5,
            marker = :circle
        )
    end

    hline!(
        p_cov,
        [level];
        color = :black,
        linestyle = :dash,
        label = "Nominal $(level)%"
    )

    display(p_cov)
    display(p_width)

    savefig(
        p_cov,
        joinpath(comparison_dir,
                 "coverage_weekday_$(level).pdf")
    )

    savefig(
        p_width,
        joinpath(comparison_dir,
                 "width_weekday_$(level).pdf")
    )
end
