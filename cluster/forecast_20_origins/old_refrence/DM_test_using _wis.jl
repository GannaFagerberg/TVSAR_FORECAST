
using CSV
using DataFrames
using Statistics
using Distributions
using Printf

# ============================================================
# 1. DIRECTORY
# ============================================================

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_24"

comparison_dir = joinpath(
    results_dir,
    "MODEL_COMPARISON_20_32"
)

# ============================================================
# 2. READ ORIGIN-LEVEL WIS
# ============================================================

scores = CSV.read(
    joinpath(
        comparison_dir,
        "interval_scores_origin_20_32.csv"
    ),
    DataFrame
)

@assert all(c -> c in names(scores),
    ["Model", "origin_id", "WIS"])

# Automatically identify TV-SAR specification
tv_models = unique(
    scores.Model[startswith.(scores.Model, "TV-SAR")]
)

@assert length(tv_models) == 1

tv_model = tv_models[1]

println("Selected TV-SAR: ", tv_model)

# ============================================================
# 3. HAC DIEBOLD-MARIANO TEST
# ============================================================

function dm_wis(d; lags=3)

    n = length(d)

    @assert n > lags
    @assert all(isfinite, d)

    dbar = mean(d)
    u = d .- dbar

    # Long-run variance estimate
    gamma0 = sum(u .^ 2) / n
    longrunvar = gamma0

    for k in 1:lags

        gamma_k = sum(
            u[(k+1):end] .* u[1:(end-k)]
        ) / n

        weight = 1 - k / (lags + 1)

        longrunvar += 2 * weight * gamma_k
    end

    @assert longrunvar > 0

    se = sqrt(longrunvar / n)

    DM = dbar / se

    # Two-sided asymptotic p-value
    pvalue = 2 * ccdf(Normal(), abs(DM))

    return (
        mean_difference = dbar,
        DM = DM,
        pvalue = pvalue,
        SE = se,
        N = n
    )
end

# ============================================================
# 4. COMPARE TV-SAR WITH BENCHMARKS
# ============================================================

dm_results = DataFrame(
    TVSAR = String[],
    Benchmark = String[],
    N = Int[],
    TVSAR_WIS = Float64[],
    Benchmark_WIS = Float64[],
    Difference = Float64[],
    DM = Float64[],
    pvalue = Float64[]
)

tv = scores[scores.Model .== tv_model, :]
sort!(tv, :origin_id)

@assert tv.origin_id == collect(21:52)

for benchmark in ["MSTL", "MSARIMA"]

    bm = scores[scores.Model .== benchmark, :]
    sort!(bm, :origin_id)

    @assert bm.origin_id == tv.origin_id

    # Paired weekly WIS differences
    d = tv.WIS .- bm.WIS

    result = dm_wis(d; lags=3)

    push!(
        dm_results,
        (
            tv_model,
            benchmark,
            result.N,
            mean(tv.WIS),
            mean(bm.WIS),
            result.mean_difference,
            result.DM,
            result.pvalue
        )
    )
end

println("\n====================================")
println("DIEBOLD-MARIANO TESTS: WIS")
println("Origins 21:52")
println("HAC lags: 3")
println("====================================")

display(dm_results)

# ============================================================
# 5. SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(comparison_dir, "DM_WIS_20_32.csv"),
    dm_results
)

# ============================================================
# 6. SENSITIVITY TO HAC LAG SELECTION
# ============================================================

sensitivity = DataFrame(
    Benchmark = String[],
    HAC_lags = Int[],
    DM = Float64[],
    pvalue = Float64[]
)

for benchmark in ["MSTL", "MSARIMA"]

    bm = scores[scores.Model .== benchmark, :]
    sort!(bm, :origin_id)

    d = tv.WIS .- bm.WIS

    for lag in (0, 1, 3, 4, 8)

        r = dm_wis(d; lags=lag)

        push!(
            sensitivity,
            (
                benchmark,
                lag,
                r.DM,
                r.pvalue
            )
        )
    end
end

display(sensitivity)

CSV.write(
    joinpath(comparison_dir, "DM_WIS_HAC_sensitivity.csv"),
    sensitivity
)
