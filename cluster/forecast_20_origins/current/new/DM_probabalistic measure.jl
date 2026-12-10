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

# Validate required probabilistic scores

@assert all(
    c -> c in propertynames(df),
    [:CRPS, :LPS, :IS95]
)

@assert nrow(df) == 6 * length(origins) * H

@assert sort(unique(df.origin_id)) == origins

# Probabilistic loss functions
score_types = [
    :LPS,
    :IS95,
    :CRPS
]

# ============================================================
# VALIDATE INPUT DATA
# ============================================================

println("Available models:")
display(unique(df.Model))

@assert tv_model in df.Model "Missing TV-SAR model"

for model in benchmarks
    @assert model in df.Model "Missing benchmark: $model"
end

for score in score_types
    @assert score in propertynames(df) "Missing score: $score"
end

@assert all(
    count(==(model), df.Model) == length(origins) * H
    for model in vcat([tv_model], benchmarks)
) "Incorrect number of forecasts"

# Separate directory for probabilistic DM tests
dm_outdir = joinpath(outdir, "DM_PROBABILISTIC")
mkpath(dm_outdir)


# ============================================================
# 2. EXTRACT LOSS MATRICES
# ============================================================

function extract_loss_matrix(df, model, origins, H, score)

    d = df[
        (df.Model .== model) .&
        in.(df.origin_id, Ref(Set(origins))),
        :
    ]

    sort!(d, [:origin_id, :horizon])

    @assert nrow(d) == length(origins) * H
    @assert d.origin_id == repeat(origins, inner=H)
    @assert d.horizon == repeat(collect(1:H), length(origins))

    losses = Float64.(d[!, score])

    @assert all(isfinite, losses)

    if score == :LPS
        losses = -losses
    else
        @assert all(>=(0), losses)
    end

    # Rows: forecast origins (52)
    # Columns: forecast horizons (168)

    return permutedims(
        reshape(losses, H, length(origins))
    )
end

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

    # One-sided alternative:
    # TV-SAR has lower expected loss

    pvalue = cdf(Normal(), DM)

    return (
        Mean_Loss_TVSAR = mean(loss_tv),
        Mean_Loss_Benchmark = mean(loss_benchmark),
        Mean_Differential = d_bar,
        DM = DM,
        pvalue = pvalue
    )
end



# ============================================================
# 4. COMPLETE PROBABILISTIC DM ANALYSIS
# ============================================================

function run_dm_analysis(
    df,
    score,
    tv_model,
    benchmarks,
    origins,
    H,
    dm_outdir;
    hac_lags=3,
    hac_grid=0:6,
    alpha=0.05
)

    score_name = string(score)

    score_outdir = joinpath(dm_outdir, score_name)
    mkpath(score_outdir)

    println("\n", "="^65)
    println("DM ANALYSIS BASED ON: ", score_name)
    println("="^65)

    # --------------------------------------------------------
    # 4.1 Extract loss matrices
    # --------------------------------------------------------

    tv_loss = extract_loss_matrix(
        df, tv_model, origins, H, score
    )

    benchmark_losses = Dict(
        model => extract_loss_matrix(
            df, model, origins, H, score
        )
        for model in benchmarks
    )

    @assert size(tv_loss) == (length(origins), H)

    for model in benchmarks
        @assert size(benchmark_losses[model]) ==
                (length(origins), H)
    end

    # --------------------------------------------------------
    # 4.2 Global DM tests
    # --------------------------------------------------------

    # One average loss per forecast origin

    tv_global_loss = vec(
        mean(tv_loss; dims=2)
    )

    @assert length(tv_global_loss) == length(origins)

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
            Score = score_name,
            Benchmark = model,
            Mean_Loss_TVSAR = res.Mean_Loss_TVSAR,
            Mean_Loss_Benchmark = res.Mean_Loss_Benchmark,
            Mean_Differential = res.Mean_Differential,
            DM = res.DM,
            pvalue = res.pvalue,
            Significant = res.pvalue < alpha
        ))

    end

    println("\nGLOBAL DM TESTS")
    show(dm_global; allrows=true, allcols=true)
    println()

    # --------------------------------------------------------
    # 4.3 Horizon-specific DM tests
    # --------------------------------------------------------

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
                Score = score_name,
                Benchmark = model,
                Horizon = h,
                Mean_Loss_TVSAR = res.Mean_Loss_TVSAR,
                Mean_Loss_Benchmark = res.Mean_Loss_Benchmark,
                Mean_Differential = res.Mean_Differential,
                DM = res.DM,
                pvalue = res.pvalue,
                Favours_TVSAR = res.DM < 0,
                Significant = res.pvalue < alpha
            ))

        end

    end

    @assert nrow(dm_global) == length(benchmarks)

    @assert nrow(dm_horizon) == length(benchmarks) * H

    # --------------------------------------------------------
    # 4.4 Horizon-specific summary
    # --------------------------------------------------------

    dm_summary = combine(
        groupby(dm_horizon, [:Score, :Benchmark]),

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

    # --------------------------------------------------------
    # 4.5 HAC sensitivity analysis: GLOBAL DM tests
    # --------------------------------------------------------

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
                Score = score_name,
                Benchmark = model,
                HAC_lags = lag,
                DM = res.DM,
                pvalue = res.pvalue,
                Significant = res.pvalue < alpha
            ))

        end

    end

    @assert nrow(dm_sensitivity) ==
            length(benchmarks) * length(hac_grid)

    println("\nHAC LAG SENSITIVITY ANALYSIS")
    show(dm_sensitivity; allrows=true, allcols=true)
    println()

    # --------------------------------------------------------
    # 4.6 Wide tables
    # --------------------------------------------------------

    dm_sensitivity_wide = unstack(
        select(
            dm_sensitivity,
            :HAC_lags,
            :Benchmark,
            :DM
        ),
        :HAC_lags,
        :Benchmark,
        :DM
    )

    pvalue_sensitivity_wide = unstack(
        select(
            dm_sensitivity,
            :HAC_lags,
            :Benchmark,
            :pvalue
        ),
        :HAC_lags,
        :Benchmark,
        :pvalue
    )

    sort!(dm_sensitivity_wide, :HAC_lags)
    sort!(pvalue_sensitivity_wide, :HAC_lags)

    println("\nDM STATISTICS BY HAC LAG")
    display(dm_sensitivity_wide)

    println("\nP-VALUES BY HAC LAG")
    display(pvalue_sensitivity_wide)

    # --------------------------------------------------------
    # 4.7 Robustness summary
    # --------------------------------------------------------

    sensitivity_summary = combine(
        groupby(dm_sensitivity, [:Score, :Benchmark]),

        :DM =>
            minimum => :Min_DM,

        :DM =>
            maximum => :Max_DM,

        :pvalue =>
            minimum => :Min_pvalue,

        :pvalue =>
            maximum => :Max_pvalue,

        :Significant =>
            sum => :Significant_lags,

        :Significant =>
            all => :Significant_for_all_lags
    )

    println("\nROBUSTNESS SUMMARY")
    display(sensitivity_summary)

    # --------------------------------------------------------
    # 4.8 Save results
    # --------------------------------------------------------

    CSV.write(
        joinpath(score_outdir, "DM_global.csv"),
        dm_global
    )

    CSV.write(
        joinpath(score_outdir, "DM_by_horizon.csv"),
        dm_horizon
    )

    CSV.write(
        joinpath(score_outdir, "DM_horizon_summary.csv"),
        dm_summary
    )

    CSV.write(
        joinpath(score_outdir, "DM_HAC_sensitivity.csv"),
        dm_sensitivity
    )

    CSV.write(
        joinpath(score_outdir, "DM_HAC_statistics_wide.csv"),
        dm_sensitivity_wide
    )

    CSV.write(
        joinpath(score_outdir, "DM_HAC_pvalues_wide.csv"),
        pvalue_sensitivity_wide
    )

    CSV.write(
        joinpath(score_outdir, "DM_HAC_robustness_summary.csv"),
        sensitivity_summary
    )

    println("\nResults saved to:")
    println(score_outdir)

    # --------------------------------------------------------
    # 4.9 Return results
    # --------------------------------------------------------

    return (
        dm_global = dm_global,
        dm_horizon = dm_horizon,
        dm_summary = dm_summary,
        dm_sensitivity = dm_sensitivity,
        dm_sensitivity_wide = dm_sensitivity_wide,
        pvalue_sensitivity_wide = pvalue_sensitivity_wide,
        sensitivity_summary = sensitivity_summary
    )

end




# ============================================================
# 5. RUN DM ANALYSIS FOR ALL PROBABILISTIC SCORES
# ============================================================

dm_results = Dict(
    score => run_dm_analysis(
        df,
        score,
        tv_model,
        benchmarks,
        origins,
        H,
        dm_outdir;
        hac_lags = hac_lags,
        hac_grid = 0:6,
        alpha = alpha
    )
    for score in score_types
)


# Global DM tests
display(dm_results[:LPS].dm_global)
display(dm_results[:IS95].dm_global)
display(dm_results[:CRPS].dm_global)

# Horizon-specific summaries
display(dm_results[:LPS].dm_summary)
display(dm_results[:IS95].dm_summary)
display(dm_results[:CRPS].dm_summary)

# HAC sensitivity: p-values
display(dm_results[:LPS].pvalue_sensitivity_wide)
display(dm_results[:IS95].pvalue_sensitivity_wide)
display(dm_results[:CRPS].pvalue_sensitivity_wide)

