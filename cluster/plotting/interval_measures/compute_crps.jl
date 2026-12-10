
using CSV, DataFrames, JLD2
using Statistics, Distributions, Plots, Printf

# ============================================================
# 1. SETTINGS
# ============================================================

base_dir = raw"C:\Users\Anna Fagerberg\Desktop\results"

tvsar_dir = joinpath(
    base_dir,
    "AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_24",
    "SAR213"
    #"SAR113"
)

mstl_dir = joinpath(base_dir, "mstl")
msarima_dir = joinpath(base_dir, "msarima_fixed")

out_dir = joinpath(base_dir, "MODEL_COMPARISON")
mkpath(out_dir)

H = 168
N = 52

models = ["TV-SAR(1,2,3)", "MSTL", "MSARIMA"]
colors = [:dodgerblue, :darkorange, :forestgreen]

standard_normal = Normal()

# ============================================================
# 2. GAUSSIAN AND LOGNORMAL CRPS
# ============================================================

function gaussian_crps(y, μ, σ)

    @assert σ > 0

    z = (y - μ) / σ

    σ * (
        z * (2cdf(standard_normal, z) - 1) +
        2pdf(standard_normal, z) -
        1 / sqrt(π)
    )
end

function lognormal_crps(y, μlog, σlog)

    @assert σlog > 0

    m = exp(μlog + σlog^2 / 2)

    if y <= 0
        return m * (
            2cdf(standard_normal, σlog / sqrt(2)) - 1
        ) * (-1) + m
    end

    z = (log(y) - μlog) / σlog

    y * (2cdf(standard_normal, z) - 1) +
    2m * (
        1 -
        cdf(standard_normal, z - σlog) -
        cdf(standard_normal, σlog / sqrt(2))
    )
end

# ============================================================
# 3. CRPS FROM EMPIRICAL PREDICTIVE DRAWS
#
# Exact CRPS for the empirical distribution of M draws.
# Uses integration over sorted draws: O(M log M).
# Avoids cancellation of two large expectations.
# ============================================================

function empirical_crps(draws, y)

    x = sort(collect(draws))

    @assert all(isfinite, x)
    @assert isfinite(y)

    M = length(x)
    @assert M >= 2

    score = max(x[1] - y, 0.0) +
            max(y - x[end], 0.0)

    for j in 1:(M - 1)

        left = x[j]
        right = x[j + 1]

        p = j / M

        if y <= left
            score += (right - left) * (1 - p)^2

        elseif y >= right
            score += (right - left) * p^2

        else
            score += (y - left) * p^2 +
                     (right - y) * (1 - p)^2
        end
    end

    return score
end

# ============================================================
# 4. CRPS FOR R FORECASTS
#
# Infer Normal or Lognormal from the published quantiles.
# Verify 80%, 90%, 95% bounds before using the formula.
# ============================================================

function crps_from_R_row(row)

    y = row.actual
    med = row.median

    lowers = [row.lower80, row.lower90, row.lower95]
    uppers = [row.upper80, row.upper90, row.upper95]

    zvalues = [
        quantile(standard_normal, 0.90),
        quantile(standard_normal, 0.95),
        quantile(standard_normal, 0.975)
    ]

    @assert all(lowers .< uppers)

    # Gaussian candidate
    σ = (row.upper90 - row.lower90) /
        (2zvalues[2])

    predicted_normal_lower = med .- σ .* zvalues
    predicted_normal_upper = med .+ σ .* zvalues

    # Compare errors relative to the observed interval range
    scale = max(row.upper95 - row.lower95, 1.0)

    normal_error = maximum(abs.(vcat(
        predicted_normal_lower .- lowers,
        predicted_normal_upper .- uppers
    ))) / scale

    # Lognormal candidate
    lognormal_error = Inf
    μlog = NaN
    σlog = NaN

    if med > 0 && all(lowers .> 0)

        μlog = log(med)

        σlog = (log(row.upper90) - log(row.lower90)) /
               (2zvalues[2])

        predicted_log_lower =
            exp.(μlog .- σlog .* zvalues)

        predicted_log_upper =
            exp.(μlog .+ σlog .* zvalues)

        lognormal_error = maximum(abs.(vcat(
            predicted_log_lower .- lowers,
            predicted_log_upper .- uppers
        ))) / scale
    end

    tolerance = 0.02

    if normal_error <= lognormal_error &&
       normal_error < tolerance

        return gaussian_crps(y, med, σ), "Gaussian"

    elseif lognormal_error < tolerance

        return lognormal_crps(y, μlog, σlog), "Lognormal"

    else
        error(
            "Neither Gaussian nor lognormal intervals match. " *
            "Normal error=$(normal_error), " *
            "Lognormal error=$(lognormal_error). " *
            "Use the original R predictive distribution."
        )
    end
end

function read_R_crps(folder, model_name)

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

    scores = [crps_from_R_row(row) for row in eachrow(df)]

    df.CRPS = first.(scores)
    df.family = last.(scores)
    df.Model = fill(model_name, nrow(df))

    println(
        model_name, ": ",
        nrow(df), " forecasts; distributions: ",
        unique(df.family)
    )

    return select(
        df,
        :Model, :origin_id, :horizon, :actual, :CRPS
    )
end

mstl_crps = read_R_crps(mstl_dir, "MSTL")
msarima_crps = read_R_crps(msarima_dir, "MSARIMA")

# ============================================================
# 5. TV-SAR CRPS FROM PREDICTIVE DRAWS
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
    x = d["medianPred_model"]
    median_raw = d["medianPred_raw"]

    @assert size(Y, 1) == H
    @assert all(isfinite, Y)

    # Infer and validate the monotone inverse transformation
    z = if d["log_transform"]
        @assert all(median_raw .> 0)
        log.(median_raw)
    else
        median_raw
    end

    b = sum((x .- mean(x)) .* (z .- mean(z))) /
        sum((x .- mean(x)).^2)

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
    Inverse transformation could not be verified: $file
    """

    crps_values = Vector{Float64}(undef, H)

    for h in 1:H

        model_draws = view(Y, h, :)

        if d["log_transform"]

            arguments = a .+ b .* model_draws

            if any(arguments .> log(floatmax(Float64)))
                error(
                    "Predictive draw overflows on original scale: " *
                    "$file, horizon $h. " *
                    "Cannot calculate exact empirical CRPS " *
                    "in Float64 without further numerical treatment."
                )
            end

            raw_draws = exp.(arguments)

        else
            raw_draws = a .+ b .* model_draws
        end

        crps_values[h] =
            empirical_crps(raw_draws, actual[h])
    end

    push!(
        tvsar_results,
        DataFrame(
            Model = fill("TV-SAR(1,2,3)", H),
            origin_id = fill(d["origin_id"], H),
            horizon = d["forecastHorizons"],
            actual = actual,
            CRPS = crps_values
        )
    )
end

tvsar_crps = vcat(tvsar_results...)

println("TV-SAR: ", nrow(tvsar_crps), " forecasts")

# ============================================================
# 6. VERIFY COMMON EVALUATION OBSERVATIONS
# ============================================================

sort!(tvsar_crps, [:origin_id, :horizon])
sort!(mstl_crps, [:origin_id, :horizon])
sort!(msarima_crps, [:origin_id, :horizon])

for benchmark in (mstl_crps, msarima_crps)

    @assert tvsar_crps.origin_id == benchmark.origin_id
    @assert tvsar_crps.horizon == benchmark.horizon

    @assert all(isapprox.(
        tvsar_crps.actual,
        benchmark.actual;
        atol=1e-2,
        rtol=1e-5
    ))
end

# ============================================================
# 7. COMBINE RESULTS
# ============================================================

all_crps = vcat(
    tvsar_crps,
    mstl_crps,
    msarima_crps
)

@assert all(isfinite, all_crps.CRPS)

# ============================================================
# 8. GLOBAL CRPS
# ============================================================

crps_global = combine(
    groupby(all_crps, :Model),
    :CRPS => mean => :CRPS
)

crps_global.order = [
    findfirst(==(m), models)
    for m in crps_global.Model
]

sort!(crps_global, :order)
select!(crps_global, Not(:order))

println("\nGLOBAL CRPS (lower is better)")
display(crps_global)

# ============================================================
# 9. CRPS BY HORIZON
# ============================================================

crps_horizon = combine(
    groupby(all_crps, [:Model, :horizon]),
    :CRPS => mean => :CRPS
)

sort!(crps_horizon, [:Model, :horizon])

# ============================================================
# 10. SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(out_dir, "CRPS_global.csv"),
    crps_global
)

CSV.write(
    joinpath(out_dir, "CRPS_horizon.csv"),
    crps_horizon
)

# ============================================================
# 11. PLOT CRPS BY FORECAST HORIZON
# ============================================================

default(
    background_color = :white,
    background_color_subplot = :white,
    framestyle = :axes,
    grid = false
)

p_crps = plot(
    xlabel = "Forecast horizon (hours)",
    ylabel = "Mean CRPS (MW)",
    xlims = (1, 168),
    legend = :topleft,
    size = (850, 450),
    guidefontsize = 14,
    tickfontsize = 11,
    legendfontsize = 11,
    grid = false
)

for (model, color) in zip(models, colors)

    sub = sort(
        filter(:Model => ==(model), crps_horizon),
        :horizon
    )

    plot!(
        p_crps,
        sub.horizon,
        sub.CRPS;
        label = model,
        color = color,
        lw = 2.5
    )
end

display(p_crps)

savefig(
    p_crps,
    joinpath(out_dir, "CRPS_horizon.pdf")
)

# ============================================================
# 12. GLOBAL CRPS SUMMARY
# ============================================================

println("\nGLOBAL CRPS")
println("===========")

for row in eachrow(crps_global)
    @printf("%-18s %.3f MW\n", row.Model, row.CRPS)
end

println("\nResults saved to:")
println(out_dir)
