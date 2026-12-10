
using CSV
using DataFrames
using JLD2
using Statistics
using Dates
using Plots
using Printf
using Distributions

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

selection_origins = collect(1:20)
eval_origins = collect(21:52)
n_horizons = 168

# ============================================================
# 2. LOGNORMAL APPROXIMATION SETTINGS
# ============================================================

# ALL 1000 TV-SAR predictive trajectories are retained.
# At each horizon fit ONE Lognormal distribution using the
# median and central 90% quantiles of the LOG-scale draws.
# This is a quantile-matched approximation, not the exact
# DSP posterior predictive distribution.

benchmark_mode = :lognormal_approx

comparison_dir = joinpath(
    results_dir,
    "MODEL_COMPARISON_20_32",
    "CRPS_all_models_lognormal_TVSAR_quantilefit"
)
mkpath(comparison_dir)

# ============================================================
# 3. SELECT BEST TV-SAR USING FIRST 20 ORIGINS
# ============================================================
combined_results = JLD2.load(joinpath(results_dir, "combined_results.jld2"))
#combined_results = JLD2.load(joinpath(results_dir, "combined_results_24.jld2"))

combined = combined_results["models"]

ranking = DataFrame(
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

    push!(
        ranking,
        (model, mean(LPS[Int.(idx), :]))
    )
end

@assert nrow(ranking) == 27

sort!(ranking, :mean_LPS, rev=true)

best_name = ranking.model[1]

p = parse.(Int, string.(collect(best_name[4:6])))

tv_label = "TV-SAR($(p[1]),$(p[2]),$(p[3]))"

tv_dir = joinpath(results_dir, best_name)

@assert isdir(tv_dir)

println("Selected TV-SAR: ", tv_label)
println("Selection mean LPS: ", ranking.mean_LPS[1])
println("Benchmark CRPS: lognormal in MW, inferred from quantiles")
println("TV-SAR: single lognormal approximation fitted to all saved log draws")

# ============================================================
# 4. FIT LOGNORMAL PARAMETERS TO TV-SAR LOG-DRAWS
# ============================================================

const STD_NORMAL = Normal()
const Z80 = quantile(STD_NORMAL, 0.90)
const Z90 = quantile(STD_NORMAL, 0.95)
const Z95 = quantile(STD_NORMAL, 0.975)

# Quantile-matching rather than mean/std on the log scale:
# a few extremely large DSP paths cannot dominate the fit.
function fit_lognormal_from_logdraws(draws_model, center, scale)
    @assert all(isfinite, draws_model)
    @assert scale > 0

    q025, q05, q10, q50, q90, q95, q975 = quantile(
        draws_model, [0.025, 0.05, 0.10, 0.50, 0.90, 0.95, 0.975]
    )

    mu_log = center + scale*q50
    sigma80 = scale*(q90-q10)/(2*Z80)
    sigma90 = scale*(q95-q05)/(2*Z90)
    sigma95 = scale*(q975-q025)/(2*Z95)
    @assert sigma90 > 0 && isfinite(sigma90)

    # The 90% interval would be exactly symmetric about the
    # median on log scale if the distribution were lognormal.
    asym90 = abs((q05+q95)/2-q50)/(q95-q05)

    return mu_log, sigma90, asym90, sigma80/sigma90, sigma95/sigma90
end

# ============================================================
# 6. LOGNORMAL CRPS FOR ALL THREE MODELS (IN MW)
# ============================================================

# If log(Y) ~ Normal(mu_log, sigma_log^2), then Y is Lognormal.
# Closed-form CRPS in original MW units:
#  y*(2*Phi(z)-1) + 2*E[Y]*(1-Phi(z-sigma)-Phi(sigma/sqrt(2)))
# where z=(log(y)-mu_log)/sigma, E[Y]=exp(mu_log+sigma^2/2).
function lognormal_crps(mu_log, sigma_log, y)
    @assert y > 0 && isfinite(y)
    @assert sigma_log > 0 && isfinite(sigma_log)
    @assert isfinite(mu_log)

    d = Normal()
    z = (log(y) - mu_log) / sigma_log
    expected_y = exp(mu_log + sigma_log^2 / 2)

    score = y * (2*cdf(d, z) - 1) +
            2*expected_y * (1 - cdf(d, z - sigma_log) -
                            cdf(d, sigma_log / sqrt(2)))

    @assert isfinite(score) "Nonfinite lognormal CRPS"
    # Tiny negative values can occur through floating point cancellation.
    @assert score > -1e-7 "Substantially negative CRPS: $score"
    return max(0.0, score)
end

# ============================================================
# 7. STORAGE
# ============================================================

crps_results = DataFrame(
    Model = String[],
    origin_id = Int[],
    horizon = Int[],
    weekday = Int[],
    actual = Float64[],
    CRPS = Float64[]
)

tv_fit_diagnostics = DataFrame(
    origin_id = Int[],
    horizon = Int[],
    relative_log_asymmetry = Float64[],
    sigma80_over_sigma90 = Float64[],
    sigma95_over_sigma90 = Float64[],
    mu_log = Float64[],
    sigma_log = Float64[]
)

lognormal_checks = DataFrame(
    Model = String[],
    median_relative_log_asymmetry = Float64[],
    median_sigma80_over_sigma90 = Float64[],
    median_sigma95_over_sigma90 = Float64[],
    max_relative_log_asymmetry = Float64[]
)

# ============================================================
# 8. TV-SAR QUANTILE-FITTED LOGNORMAL CRPS
# ============================================================

for origin in eval_origins

    file = joinpath(
        tv_dir,
        "origin_$(lpad(origin, 4, '0')).jld2"
    )

    @assert isfile(file)

    JLD2.jldopen(file, "r") do f

        @assert f["model_name"] == best_name
        @assert f["origin_id"] == origin

        Y = f["yPred"]

        @assert size(Y, 1) == n_horizons
        @assert size(Y, 2) > 1
        @assert all(isfinite, Y)

        actual = vec(f["y_test_raw"])
        timestamps = vec(f["timestamp_test"])

        center = Float64(f["center_value"])
        scale = Float64(f["scale_factor"])
        log_transform = Bool(f["log_transform"])

        @assert scale > 0
        @assert all(isfinite, actual)
        @assert length(timestamps) == n_horizons

        # Verify previously established inverse transformation
        med_model = vec(f["medianPred_model"])
        med_raw = vec(f["medianPred_raw"])

        reconstructed = if log_transform
            exp.(center .+ scale .* med_model)
        else
            center .+ scale .* med_model
        end

        @assert all(isapprox.(
            reconstructed, med_raw;
            atol=1e-3, rtol=1e-6
        ))

        @assert log_transform "Lognormal fit requires TV-SAR forecasts on the log scale"
        @assert all(>(0), actual) "Lognormal CRPS requires positive observed demand"

        for h in 1:n_horizons
            # Use ALL stored draws; no filtering or removal.
            draws_model = Float64.(vec(Y[h, :]))
            mu_log, sigma_log, asym90, ratio80, ratio95 =
                fit_lognormal_from_logdraws(draws_model, center, scale)

            score = lognormal_crps(mu_log, sigma_log, actual[h])

            weekday = dayofweek(DateTime(string(timestamps[h])))
            push!(crps_results,
                  (tv_label, origin, h, weekday, actual[h], score))

            push!(tv_fit_diagnostics,
                  (origin, h, asym90, ratio80, ratio95,
                   mu_log, sigma_log))
        end
    end

    println("Processed TV-SAR origin ", origin)
end

tv_fit_summary = DataFrame(
    Model = [tv_label],
    median_relative_log_asymmetry = [median(tv_fit_diagnostics.relative_log_asymmetry)],
    median_sigma80_over_sigma90 = [median(tv_fit_diagnostics.sigma80_over_sigma90)],
    median_sigma95_over_sigma90 = [median(tv_fit_diagnostics.sigma95_over_sigma90)],
    max_relative_log_asymmetry = [maximum(tv_fit_diagnostics.relative_log_asymmetry)]
)

println("\nTV-SAR LOGNORMAL FIT DIAGNOSTICS (using all saved draws)")
display(tv_fit_summary)
CSV.write(joinpath(comparison_dir, "CRPS_TVSAR_lognormal_fit_by_horizon.csv"),
          tv_fit_diagnostics)

# ============================================================
# 9. MSTL & MSARIMA: LOGNORMAL CRPS ON ORIGINAL MW SCALE
# ============================================================

# This is the exact closed-form CRPS of a lognormal distribution
# whose parameters are inferred from reported median/intervals.
# It is exact for the original benchmark forecast only IF that
# forecast was Gaussian on the log scale and the CSV quantiles
# were obtained by exponentiating its Gaussian quantiles.
function read_benchmark_crps(folder, model_name)

    @assert benchmark_mode == :lognormal_approx

    results = DataFrame(
        Model = String[],
        origin_id = Int[],
        horizon = Int[],
        weekday = Int[],
        actual = Float64[],
        CRPS = Float64[]
    )

    asymmetries = Float64[]
    ratios80 = Float64[]
    ratios95 = Float64[]
    d = Normal()
    z80 = quantile(d, 0.90)
    z90 = quantile(d, 0.95)
    z95 = quantile(d, 0.975)

    for origin in eval_origins
        file = joinpath(folder, "origin_$(lpad(origin, 4, '0')).csv")
        @assert isfile(file) "Missing benchmark file: $file"

        df = CSV.read(file, DataFrame)
        sort!(df, :horizon)
        @assert nrow(df) == n_horizons
        @assert Int.(df.horizon) == collect(1:n_horizons)

        if :origin_id in propertynames(df)
            @assert all(df.origin_id .== origin)
        end

        required = [
            :actual, :median, :lower80, :upper80,
            :lower90, :upper90, :lower95, :upper95
        ]
        @assert all(c -> c in propertynames(df), required)

        for h in 1:n_horizons
            y = Float64(df.actual[h])
            med = Float64(df.median[h])

            lo80 = Float64(df.lower80[h]); hi80 = Float64(df.upper80[h])
            lo90 = Float64(df.lower90[h]); hi90 = Float64(df.upper90[h])
            lo95 = Float64(df.lower95[h]); hi95 = Float64(df.upper95[h])

            @assert all(isfinite, (y, med, lo80, hi80, lo90, hi90, lo95, hi95))
            @assert all(>(0), (y, med, lo80, hi80, lo90, hi90, lo95, hi95)) "Lognormal forecasts require strictly positive values at model=$model_name origin=$origin horizon=$h"
            @assert lo80 < hi80 && lo90 < hi90 && lo95 < hi95

            # Infer Gaussian distribution of LOG demand.
            # On the log scale, the median is mu_log.
            mu_log = log(med)
            sigma80 = (log(hi80) - log(lo80)) / (2*z80)
            sigma90 = (log(hi90) - log(lo90)) / (2*z90)
            sigma95 = (log(hi95) - log(lo95)) / (2*z95)

            @assert sigma90 > 0 && isfinite(sigma90)

            # For a lognormal distribution, the log interval midpoint
            # should equal log(median). Ratios should be near 1.
            relative_log_asymmetry = abs(
                (log(lo90) + log(hi90))/2 - mu_log
            ) / (log(hi90) - log(lo90))

            push!(asymmetries, relative_log_asymmetry)
            push!(ratios80, sigma80 / sigma90)
            push!(ratios95, sigma95 / sigma90)

            score = lognormal_crps(mu_log, sigma90, y)
            push!(results, (model_name, origin, h, 0, y, score))
        end
    end

    push!(
        lognormal_checks,
        (
            model_name,
            median(asymmetries),
            median(ratios80),
            median(ratios95),
            maximum(asymmetries)
        )
    )

    return results
end

mstl_crps = read_benchmark_crps(mstl_dir, "MSTL")
msarima_crps = read_benchmark_crps(msarima_dir, "MSARIMA")

lognormal_checks = vcat(tv_fit_summary, lognormal_checks)

println("\nLOGNORMAL FIT DIAGNOSTICS - ALL THREE MODELS")
display(lognormal_checks)
println("For lognormal forecasts: relative log-asymmetry should be near 0;")
println("sigma80/sigma90 and sigma95/sigma90 should be near 1.")

for row in eachrow(lognormal_checks)
    if row.median_relative_log_asymmetry > 0.02 ||
       abs(row.median_sigma80_over_sigma90 - 1) > 0.05 ||
       abs(row.median_sigma95_over_sigma90 - 1) > 0.05
        @warn "Central predictive quantiles deviate from a single lognormal shape" model=row.Model
    end
end

# ============================================================
# 10. VERIFY IDENTICAL OBSERVED VALUES
# ============================================================

sort!(crps_results, [:origin_id, :horizon])
sort!(mstl_crps, [:origin_id, :horizon])
sort!(msarima_crps, [:origin_id, :horizon])

for benchmark in (mstl_crps, msarima_crps)

    @assert crps_results.origin_id == benchmark.origin_id
    @assert crps_results.horizon == benchmark.horizon

    @assert all(isapprox.(
        crps_results.actual,
        benchmark.actual;
        atol=1e-5,
        rtol=1e-10
    )) "Actual observations do not agree"
end

# Assign actual weekday labels to benchmark results
mstl_crps.weekday .= crps_results.weekday
msarima_crps.weekday .= crps_results.weekday

# ============================================================
# 11. COMBINE ALL THREE MODELS
# ============================================================

all_crps = vcat(
    crps_results,
    mstl_crps,
    msarima_crps
)

model_order = [tv_label, "MSTL", "MSARIMA"]

model_colors = Dict(
    tv_label => :dodgerblue,
    "MSTL" => :darkorange,
    "MSARIMA" => :forestgreen
)

# ============================================================
# 12. GLOBAL CRPS
# ============================================================

crps_global = combine(
    groupby(all_crps, :Model),
    :CRPS => mean => :mean_CRPS
)

sort!(
    crps_global,
    :Model,
    by = x -> findfirst(==(x), model_order)
)

println("\n===================================")
println("GLOBAL CRPS COMPARISON")
println("Origins 21:52")
println("Lower is better")
println("===================================")

display(crps_global)

# ============================================================
# 13. CRPS BY FORECAST HORIZON
# ============================================================

crps_horizon = combine(
    groupby(all_crps, [:Model, :horizon]),
    :CRPS => mean => :mean_CRPS
)

sort!(crps_horizon, [:Model, :horizon])

# ============================================================
# 14. CRPS BY FORECAST ORIGIN
# ============================================================

crps_origin = combine(
    groupby(all_crps, [:Model, :origin_id]),
    :CRPS => mean => :mean_CRPS
)

sort!(crps_origin, [:Model, :origin_id])

# ============================================================
# 15. CRPS BY WEEKDAY
# ============================================================

crps_weekday = combine(
    groupby(all_crps, [:Model, :weekday]),
    :CRPS => mean => :mean_CRPS
)

sort!(crps_weekday, [:Model, :weekday])

day_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

crps_weekday.Day = [
    day_names[d] for d in crps_weekday.weekday
]

# ============================================================
# 16. SAVE ALL RESULTS
# ============================================================

CSV.write(
    joinpath(comparison_dir, "CRPS_global.csv"),
    crps_global
)

CSV.write(
    joinpath(comparison_dir, "CRPS_horizon.csv"),
    crps_horizon
)

CSV.write(
    joinpath(comparison_dir, "CRPS_origin.csv"),
    crps_origin
)

CSV.write(
    joinpath(comparison_dir, "CRPS_weekday.csv"),
    crps_weekday
)

CSV.write(
    joinpath(comparison_dir, "CRPS_individual.csv"),
    all_crps
)

CSV.write(
    joinpath(comparison_dir, "CRPS_lognormal_checks.csv"),
    lognormal_checks
)

# ============================================================
# 17. PLOT SETTINGS
# ============================================================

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
# 18. GENERAL PLOT FUNCTION
# ============================================================

function plot_crps_comparison(
    df, xcol, ycol, xlabel, filename;
    xtick_settings=nothing
)

    p = plot(
        xlabel = xlabel,
        ylabel = "Mean CRPS (MW)",
        legend = :topleft,
        grid = false
    )

    if xtick_settings !== nothing
        plot!(p, xticks=xtick_settings, xrotation=35)
    end

    for model in model_order

        sub = df[df.Model .== model, :]
        sort!(sub, xcol)

        plot!(
            p,
            sub[!, xcol],
            sub[!, ycol];
            label = model,
            color = model_colors[model],
            lw = 2.5
        )
    end

    display(p)

    savefig(
        p,
        joinpath(comparison_dir, filename)
    )

    return p
end

# ============================================================
# 19. CRPS BY FORECAST HORIZON
# ============================================================

p_crps_h = plot_crps_comparison(
    crps_horizon,
    :horizon,
    :mean_CRPS,
    "Forecast horizon (hours)",
    "CRPS_by_horizon.pdf"
)

# ============================================================
# 20. CRPS BY WEEKDAY
# ============================================================

p_crps_day = plot_crps_comparison(
    crps_weekday,
    :weekday,
    :mean_CRPS,
    "Day of the week",
    "CRPS_by_weekday.pdf";
    xtick_settings=(1:7, day_names)
)

# ============================================================
# 21. CRPS BY FORECAST ORIGIN
# ============================================================

p_crps_origin = plot_crps_comparison(
    crps_origin,
    :origin_id,
    :mean_CRPS,
    "Forecast origin",
    "CRPS_by_origin.pdf"
)

# ============================================================
# 22. FINAL SUMMARY
# ============================================================

println("\nGlobal CRPS (MW):")
display(crps_global)
println("\nLognormal approximation diagnostics:")
display(lognormal_checks)
println("\nNo TV-SAR trajectories were removed; all 1000 log draws per horizon were used.")
println("\nResults saved to:")
println(comparison_dir)
