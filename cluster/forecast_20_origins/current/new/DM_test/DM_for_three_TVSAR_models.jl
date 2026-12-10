using CSV, DataFrames, Statistics, Distributions

# ============================================================
# 1. SETTINGS
# ============================================================

df_dm = copy(all_scores)
df_dm.NegLPS = -df_dm.LPS_unfiltered
names(df_dm)
unique(df_dm.Model)

tv_model = "TV-SAR(2,3,3), DSP, g=1"

benchmarks = [
    "TV-SAR(2,3,3), DSP, g=168",
    "TV-SAR(2,3,3), Gaussian, g=1"
]


tv_model = "TV-SAR(2,3,3), DSP, g=168"
#tv_model = "TV-SAR(2,3,3), Gaussian, g=1"

benchmarks = [
   "TV-SAR(2,3,3), Gaussian, g=1",
   "TV-SAR(2,3,3), DSP, g=1"
]

origins = collect(21:72)
H = 168
hac_lags = 3
alpha = 0.1


scores = [
    (:SE,     "MSE"),
    (:CRPS,   "CRPS"),
    #(:IS95,   "IS95"),
    (:NegLPS, "LPS")
]


# Validate model names
@assert tv_model in unique(df_dm.Model)

for m in benchmarks
    @assert m in unique(df_dm.Model) "Missing model: $m"
end


# ============================================================
# 2. HAC LONG-RUN VARIANCE (NEWEY-WEST)
# ============================================================

function hac_lrv(d, lags)

    n = length(d)
    u = d .- mean(d)

    @assert 0 <= lags < n

    lrv = sum(u.^2) / n

    for k in 1:lags

        weight = 1 - k/(lags+1)

        gamma_k = sum(
            u[k+1:n] .* u[1:n-k]
        ) / n

        lrv += 2 * weight * gamma_k

    end

    return lrv
end


# ============================================================
# 3. DIEBOLD-MARIANO TEST
# ============================================================

function dm_test(d; lags=3, alpha=0.05)

    n = length(d)
    mean_d = mean(d)

    lrv = hac_lrv(d, lags)

    @assert lrv > 0 "Non-positive long-run variance"

    se = sqrt(lrv/n)

    DM = mean_d/se

    # Asymptotic normal reference distribution
    pvalue = 2 * ccdf(Normal(), abs(DM))

    # Confidence interval for expected loss differential
    critical = quantile(Normal(), 1-alpha/2)

    lower = mean_d - critical*se
    upper = mean_d + critical*se

    return (
        N = n,
        Mean_difference = mean_d,
        HAC_SE = se,
        DM = DM,
        pvalue = pvalue,
        Lower95 = lower,
        Upper95 = upper,
        Significant = pvalue < alpha
    )
end

combine(
    groupby(df_dm, :Model),
    :LPS_unfiltered => length => :N,
    :LPS_unfiltered => (x -> count(ismissing, x)) => :N_missing,
    :LPS_unfiltered => (x -> count(v -> !isfinite(v), skipmissing(x))) => :N_nonfinite,
    :LPS_unfiltered => mean => :Mean_LPS,
    :LPS_unfiltered => minimum => :Min_LPS,
    :LPS_unfiltered => maximum => :Max_LPS
)
# ============================================================
# 4. GLOBAL DM TESTS
# ============================================================

results = NamedTuple[]
origin_differences = DataFrame[]

for benchmark in benchmarks

    for (col, score_name) in scores

        a = select(
            df_dm[df_dm.Model .== tv_model,:],
            :origin_id,
            :horizon,
            col => :Loss_reference
        )

        b = select(
            df_dm[df_dm.Model .== benchmark,:],
            :origin_id,
            :horizon,
            col => :Loss_alternative
        )

        a = a[in.(a.origin_id, Ref(origins)),:]
        b = b[in.(b.origin_id, Ref(origins)),:]

        # Align individual forecasts
        d = innerjoin(
            a,b;
            on = [:origin_id,:horizon],
            validate = (true,true)
        )

        sort!(d,[:origin_id,:horizon])

        @assert nrow(d) == length(origins)*H
        @assert d.origin_id == repeat(origins,inner=H)
        @assert d.horizon == repeat(collect(1:H),length(origins))

        # Individual loss differentials
        d.Difference = d.Loss_reference .- d.Loss_alternative

        # Average over horizons within each origin
        d_origin = combine(
            groupby(d,:origin_id),
            :Difference => mean => :Difference
        )

        sort!(d_origin,:origin_id)

        @assert d_origin.origin_id == origins

        # DM test based on 32 origin-level observations
        test = dm_test(
            d_origin.Difference;
            lags = hac_lags,
            alpha = alpha
        )

        push!(
            results,
            merge(
                (
                    Score = score_name,
                    Benchmark = benchmark
                ),
                test,
                (
                   Favours = test.DM < 0 ?
                        tv_model : benchmark,
                )
            )
        )

        d_origin.Score .= score_name
        d_origin.Benchmark .= benchmark

        push!(origin_differences,d_origin)

    end
end

dm_results = DataFrame(results)
println("\nGLOBAL DIEBOLD-MARIANO TESTS")

show(
    dm_results;
    allrows = true,
    allcols = true
)



# ============================================================
# 5. SENSITIVITY ANALYSIS: NUMBER OF HAC LAGS
# ============================================================

hac_lags_grid = 0:5

sensitivity_results = NamedTuple[]

for d_origin in origin_differences

    score_name = first(d_origin.Score)
    benchmark  = first(d_origin.Benchmark)

    sort!(d_origin, :origin_id)

    @assert d_origin.origin_id == origins

    for lag in hac_lags_grid

        test = dm_test(
            d_origin.Difference;
            lags = lag,
            alpha = alpha
        )

        push!(
            sensitivity_results,
            (
                Score = score_name,
                Benchmark = benchmark,
                HAC_lags = lag,
                N = test.N,
                Mean_difference = test.Mean_difference,
                HAC_SE = test.HAC_SE,
                DM = test.DM,
                pvalue = test.pvalue,
                Significant = test.Significant,
                Favours = test.DM < 0 ?
                    tv_model : benchmark
            )
        )

    end
end

dm_sensitivity = DataFrame(sensitivity_results)

sort!(dm_sensitivity, [:Score, :Benchmark, :HAC_lags])

println("\nGLOBAL DM TESTS: HAC SENSITIVITY ANALYSIS")

show(
    dm_sensitivity;
    allrows = true,
    allcols = true
)

dm_sensitivity_wide = unstack(
    select(
        dm_sensitivity,
        :Score,
        :Benchmark,
        :HAC_lags,
        :pvalue
    ),
    [:Score, :Benchmark],
    :HAC_lags,
    :pvalue
)

display(dm_sensitivity_wide)

# ============================================================
# 5. SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(outdir,"DM_grouping_shrinkage_global.csv"),
    dm_results
)

CSV.write(
    joinpath(outdir,"DM_grouping_shrinkage_origin_differences.csv"),
    vcat(origin_differences...)
)


# Compact summary

display(
    select(
        dm_results,
        :Score,
        :Benchmark,
        :Mean_difference,
        :DM,
        :pvalue,
        :Significant
    )
)

##################



# ============================================================
# 6. HORIZON-WISE DM TESTS
# ============================================================

scores_horizon = [
    (:SE,   "MSE"),
    (:CRPS, "CRPS"),
    (:NegLPS, "LPS")
]

results_horizon = NamedTuple[]

for (col, score_name) in scores_horizon

    for benchmark in benchmarks

        a = select(
            df_dm[df_dm.Model .== tv_model,:],
            :origin_id,
            :horizon,
            col => :Loss_reference
        )

        b = select(
            df_dm[df_dm.Model .== benchmark,:],
            :origin_id,
            :horizon,
            col => :Loss_alternative
        )

        a = a[in.(a.origin_id, Ref(origins)),:]
        b = b[in.(b.origin_id, Ref(origins)),:]

        # Align individual forecasts
        d = innerjoin(
            a,b;
            on = [:origin_id,:horizon],
            validate = (true,true)
        )

        sort!(d,[:origin_id,:horizon])

        @assert nrow(d) == length(origins)*H
        @assert d.origin_id == repeat(origins,inner=H)
        @assert d.horizon == repeat(collect(1:H),length(origins))

        # Individual loss differentials
        d.Difference = d.Loss_reference .- d.Loss_alternative

        for h in 1:H

            dh = sort(d[d.horizon .== h,:], :origin_id)

            @assert dh.origin_id == origins

            test = dm_test(
                dh.Difference;
                lags = hac_lags,
                alpha = alpha
            )

            push!(
                results_horizon,
                merge(
                    (
                        Score = score_name,
                        Benchmark = benchmark,
                        Horizon = h
                    ),
                    test,
                    (
                        Favours = test.DM < 0 ?
                            tv_model : benchmark,
                    )
                )
            )

        end
    end
end

dm_horizon = DataFrame(results_horizon)

CSV.write(
    joinpath(outdir,"DM_grouping_shrinkage_horizon.csv"),
    dm_horizon
)

display(dm_horizon)

# ============================================================
# 7. SUMMARY OF HORIZON-WISE TWO-SIDED DM TESTS
# ============================================================

dm_horizon_summary = combine(
    groupby(dm_horizon, [:Score, :Benchmark]),

    :DM => (x -> count(x .< 0)) =>
        :Horizons_Favouring_DSP168,

    :DM => (x -> count(x .> 0)) =>
        :Horizons_Favouring_Gaussian,

    [:DM, :pvalue] =>
        ((dm, p) -> count((dm .< 0) .& (p .< alpha))) =>
        :Significant_DSP168,

    [:DM, :pvalue] =>
        ((dm, p) -> count((dm .> 0) .& (p .< alpha))) =>
        :Significant_Gaussian,

    :pvalue => (x -> count(x .< alpha)) =>
        :Significant_Total,

    :DM => mean => :Mean_DM,

    :pvalue => minimum => :Min_pvalue
)

# Percentage of horizons with lower loss

dm_horizon_summary.Pct_Favouring_DSP168 =
    100 .* dm_horizon_summary.Horizons_Favouring_DSP168 ./ H

dm_horizon_summary.Pct_Favouring_Gaussian =
    100 .* dm_horizon_summary.Horizons_Favouring_Gaussian ./ H

# Percentage of horizons with significantly lower loss

dm_horizon_summary.Pct_Significant_DSP168 =
    100 .* dm_horizon_summary.Significant_DSP168 ./ H

dm_horizon_summary.Pct_Significant_Gaussian =
    100 .* dm_horizon_summary.Significant_Gaussian ./ H

show(
    dm_horizon_summary;
    allrows = true,
    allcols = true
)

CSV.write(
    joinpath(outdir, "DM_DSP168_vs_Gaussian_horizon_summary.csv"),
    dm_horizon_summary
)

count(
    (dm_horizon.DM .< 0) .&
    (dm_horizon.pvalue .< 0.05)
)