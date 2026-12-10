using CSV, DataFrames, Statistics, Distributions

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1"

outdir = joinpath(
    results_dir,
    "MODEL_COMPARISON_21_72_95_LPS"
)

df = CSV.read(
    joinpath(outdir, "individual_scores.csv"),
    DataFrame
)

tv_model = "TV-SAR(2,3,3)"

benchmarks = [
    "MSTL(24,168,8736)",
    "MSARIMA(1,1,3)(1,0,4)₍₂₄₎(0,1,1)₍₁₆₈₎",
    "DHR(10,5)",
    "Prophet(4,3,10)",
    "SNAIVE(168)"
]

origins = collect(21:72)
H = 168
hac_lags = 3
alpha = 0.05

# Validate model names

@assert tv_model in unique(df.Model)

for m in benchmarks
    @assert m in unique(df.Model) "Missing benchmark: $m"
end


# ============================================================
# 2. EXTRACT SQUARED-ERROR MATRICES
# ============================================================

function extract_loss_matrix(df, model, origins, H)

    d = df[df.Model .== model, :]

    sort!(d, [:origin_id, :horizon])

    @assert nrow(d) == length(origins) * H
    @assert d.origin_id == repeat(origins, inner=H)
    @assert d.horizon == repeat(collect(1:H), length(origins))
    @assert all(isfinite, d.SE)
    @assert all(>=(0), d.SE)

    return permutedims(
        reshape(Float64.(d.SE), H, length(origins))
    )
end

tv_loss = extract_loss_matrix(
    df, tv_model, origins, H
)

benchmark_losses = Dict(
    model => extract_loss_matrix(df, model, origins, H)
    for model in benchmarks
)

# ============================================================
# 3. ONE-SIDED DM TEST WITH BARTLETT HAC
# ============================================================

function dm_test(loss_tv, loss_benchmark; lags=3)

    @assert length(loss_tv) == length(loss_benchmark)

    # Negative differential favours TV-SAR
    d = loss_tv .- loss_benchmark

    n = length(d)
    d_bar = mean(d)

    @assert 0 <= lags < n

    u = d .- d_bar

    # Lag-zero autocovariance
    gamma0 = sum(u.^2) / n

    # Long-run variance
    lrv = gamma0

    for k in 1:lags

        gamma_k = sum(
            u[k+1:end] .* u[1:end-k]
        ) / n

        weight = 1 - k / (lags + 1)

        lrv += 2 * weight * gamma_k
    end

    @assert lrv > 0 "Nonpositive long-run variance"

    DM = d_bar / sqrt(lrv / n)

    # One-sided alternative: TV-SAR has lower MSE
    pvalue = cdf(Normal(), DM)

    return (
        MSE_TVSAR = mean(loss_tv),
        MSE_Benchmark = mean(loss_benchmark),
        Mean_Differential = d_bar,
        DM = DM,
        pvalue = pvalue
    )
end

# ============================================================
# 4. GLOBAL DM TEST
# ============================================================

# Average squared errors over all 168 horizons
# to obtain ONE loss per forecast origin.

tv_global_loss = vec(mean(tv_loss; dims=2))

dm_global = DataFrame()

for model in benchmarks

    benchmark_global_loss = vec(
        mean(benchmark_losses[model]; dims=2)
    )

    res = dm_test(
        tv_global_loss,
        benchmark_global_loss;
        lags=hac_lags
    )

    push!(dm_global, (
        Benchmark = model,
        MSE_TVSAR = res.MSE_TVSAR,
        MSE_Benchmark = res.MSE_Benchmark,
        Mean_Differential = res.Mean_Differential,
        DM = res.DM,
        pvalue = res.pvalue,
        Significant = res.pvalue < alpha
    ))
end

println("\nGLOBAL DM TESTS")
show(dm_global; allrows=true, allcols=true)
println()

# ============================================================
# 5. HORIZON-SPECIFIC DM TESTS
# ============================================================

dm_horizon = DataFrame()

for model in benchmarks

    benchmark_loss = benchmark_losses[model]

    for h in 1:H

        res = dm_test(
            tv_loss[:, h],
            benchmark_loss[:, h];
            lags=hac_lags
        )

        push!(dm_horizon, (
            Benchmark = model,
            Horizon = h,
            MSE_TVSAR = res.MSE_TVSAR,
            MSE_Benchmark = res.MSE_Benchmark,
            Mean_Differential = res.Mean_Differential,
            DM = res.DM,
            pvalue = res.pvalue,
            Favours_TVSAR = res.DM < 0,
            Significant = res.pvalue < alpha
        ))
    end
end


# ============================================================
# 6. SUMMARIZE HORIZON-SPECIFIC DM TESTS
# ============================================================

dm_summary = combine(
    groupby(dm_horizon, :Benchmark),

    :Favours_TVSAR =>
        sum => :Horizons_Favouring_TVSAR,

    :Favours_TVSAR =>
        (x -> 100 * mean(x)) => :Percentage_Favouring_TVSAR,

    :Significant =>
        sum => :Significant_Horizons,

    :Significant =>
        (x -> 100 * mean(x)) => :Percentage_Significant,

    :DM =>
        mean => :Mean_DM,

    :pvalue =>
        minimum => :Min_pvalue
)

# Validation

@assert nrow(dm_summary) == length(benchmarks)

@assert all(
    dm_summary.Significant_Horizons .<=
    dm_summary.Horizons_Favouring_TVSAR
)

@assert all(
    dm_summary.Horizons_Favouring_TVSAR .<= H
)

println("\nHORIZON-SPECIFIC DM TEST SUMMARY")

show(dm_summary; allrows=true, allcols=true)
println()

# ============================================================
# 7. SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(outdir, "DM_global.csv"),
    dm_global
)

CSV.write(
    joinpath(outdir, "DM_by_horizon.csv"),
    dm_horizon
)

CSV.write(
    joinpath(outdir, "DM_horizon_summary.csv"),
    dm_summary
)

println("\nDM results saved to:")
println(outdir)

#### dm_sensitivity

# ============================================================
# 8. SENSITIVITY ANALYSIS: HAC LAG TRUNCATION
# ============================================================

hac_grid = collect(0:6)

dm_sensitivity = DataFrame()

for model in benchmarks

    benchmark_global_loss = vec(
        mean(benchmark_losses[model]; dims=2)
    )

    for lag in hac_grid

        res = dm_test(
            tv_global_loss,
            benchmark_global_loss;
            lags=lag
        )

        push!(dm_sensitivity, (
            Benchmark = model,
            HAC_lags = lag,
            DM = res.DM,
            pvalue = res.pvalue,
            Significant = res.pvalue < alpha
        ))
    end
end

println("\nHAC LAG SENSITIVITY ANALYSIS")

show(dm_sensitivity; allrows=true, allcols=true)
println()

# ============================================================
# 9. WIDE TABLE: DM STATISTICS
# ============================================================

dm_sensitivity_wide = unstack(
    dm_sensitivity,
    :HAC_lags,
    :Benchmark,
    :DM
)

println("\nDM STATISTICS BY HAC LAG")
display(dm_sensitivity_wide)

# ============================================================
# 10. WIDE TABLE: P-VALUES
# ============================================================

pvalue_sensitivity_wide = unstack(
    dm_sensitivity,
    :HAC_lags,
    :Benchmark,
    :pvalue
)

println("\nP-VALUES BY HAC LAG")
display(pvalue_sensitivity_wide)

# ============================================================
# 11. ROBUSTNESS OF STATISTICAL SIGNIFICANCE
# ============================================================

sensitivity_summary = combine(
    groupby(dm_sensitivity, :Benchmark),

    :DM => minimum => :Min_DM,
    :DM => maximum => :Max_DM,

    :pvalue => minimum => :Min_pvalue,
    :pvalue => maximum => :Max_pvalue,

    :Significant => sum => :Significant_lags,
    :Significant => all => :Significant_for_all_lags
)

println("\nROBUSTNESS SUMMARY")
display(sensitivity_summary)

# ============================================================
# 12. SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(outdir, "DM_HAC_sensitivity.csv"),
    dm_sensitivity
)

CSV.write(
    joinpath(outdir, "DM_HAC_statistics_wide.csv"),
    dm_sensitivity_wide
)

CSV.write(
    joinpath(outdir, "DM_HAC_pvalues_wide.csv"),
    pvalue_sensitivity_wide
)

CSV.write(
    joinpath(outdir, "DM_HAC_robustness_summary.csv"),
    sensitivity_summary
)
using Plots

p_hac = plot(
    xlabel = "HAC truncation lag",
    ylabel = "One-sided p-value",
    xticks = hac_grid,
    framestyle = :axes,
    grid = false,
    legend = :topright,
    linewidth = 2.2,
    markersize = 5,
    size = (850, 450),
    dpi = 300,
    tickfontsize = 18,
    xguidefontsize = 20,
    yguidefontsize = 20
)

for model in benchmarks

    d = dm_sensitivity[
        dm_sensitivity.Benchmark .== model, :
    ]

    sort!(d, :HAC_lags)

    plot!(
        p_hac,
        d.HAC_lags,
        d.pvalue,
        marker = :circle,
        label = model
    )
end

hline!(
    p_hac, [0.05],
    color = :black,
    linestyle = :dash,
    label = "5% significance level"
)

vline!(
    p_hac, [3],
    color = :grey,
    linestyle = :dot,
    label = "Baseline HAC lag"
)

display(p_hac)

savefig(
    p_hac,
    joinpath(outdir, "DM_HAC_sensitivity.pdf")
)