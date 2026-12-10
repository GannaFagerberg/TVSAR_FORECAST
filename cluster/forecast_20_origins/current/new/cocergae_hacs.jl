using DataFrames, Statistics, Distributions

# ============================================================
# HAC CONFIDENCE INTERVAL FOR EMPIRICAL COVERAGE
# ============================================================

function coverage_HAC(x; L=3, alpha=0.05)

    x = Float64.(x)

    N = length(x)

    @assert 0 <= L < N

    C = mean(x)

    u = x .- C

    # Lag-zero autocovariance

    gamma0 = sum(u.^2) / N

    omega = gamma0

    # Newey-West estimator with Bartlett weights

    for k in 1:L

        gamma_k = sum(
            u[k+1:N] .* u[1:N-k]
        ) / N

        weight = 1 - k / (L + 1)

        omega += 2 * weight * gamma_k

    end

    SE = sqrt(max(omega, 0.0) / N)

    critical = quantile(Normal(), 1 - alpha/2)

    lower = max(0.0, C - critical * SE)
    upper = min(1.0, C + critical * SE)

    return (
        coverage = C,
        SE = SE,
        lower = lower,
        upper = upper
    )

end

# ============================================================
# COVERAGE BY FORECAST ORIGIN
# ============================================================

coverage_origin = combine(
    groupby(all_scores, [:Model, :origin_id]),
    :covered80 => mean => :Coverage80,
    :covered90 => mean => :Coverage90,
    :covered95 => mean => :Coverage95
)

sort!(coverage_origin, [:Model, :origin_id])

# ============================================================
# HAC CONFIDENCE INTERVALS
# ============================================================

results = NamedTuple[]

for d in groupby(coverage_origin, :Model)

    for level in (80, 90, 95)

        nominal = level / 100

        x = d[!, Symbol("Coverage", level)]

        for L in (0, 1, 2, 3, 4, 5)

            r = coverage_HAC(x; L=L)

            push!(results, (

                Model = first(d.Model),

                Nominal = level,

                HAC_lag = L,

                Coverage = 100 * r.coverage,

                SE = 100 * r.SE,

                Lower95 = 100 * r.lower,

                Upper95 = 100 * r.upper,

                Nominal_in_CI =
                    r.lower <= nominal <= r.upper

            ))

        end

    end

end

coverage_CI = DataFrame(results)

# ============================================================
# MAIN RESULTS: 95% PREDICTIVE INTERVALS, HAC LAG 3
# ============================================================

coverage_CI95 = coverage_CI[
    (coverage_CI.Nominal .== 95) .&
    (coverage_CI.HAC_lag .== 3),
    :
]

show(coverage_CI95; allrows=true, allcols=true)

# ============================================================
# SENSITIVITY TO HAC LAG
# ============================================================

coverage_sensitivity = coverage_CI[
    coverage_CI.Nominal .== 95,
    :
]

show(coverage_sensitivity; allrows=true, allcols=true)

# ============================================================
# SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(outdir, "coverage_HAC_confidence_intervals.csv"),
    coverage_CI
)