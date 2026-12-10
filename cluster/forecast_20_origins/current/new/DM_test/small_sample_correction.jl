using Statistics, Distributions, DataFrames

# ============================================================
# HLN-STYLE SMALL-SAMPLE CORRECTION
# ============================================================

function dm_test_hln(
    d;
    lags = 3,
    h = 1,
    alpha = 0.10
)

    n = length(d)

    @assert 1 <= h < n

    # Original DM statistic
    mean_d = mean(d)

    lrv = hac_lrv(d, lags)

    @assert lrv > 0

    se = sqrt(lrv / n)

    DM = mean_d / se

    p_asymptotic = 2 * ccdf(Normal(), abs(DM))

    # HLN correction factor
    correction = sqrt(
        (n + 1 - 2*h + h*(h-1)/n) / n
    )

    # Modified DM statistic
    DM_HLN = correction * DM

    # Student-t reference distribution
    t_dist = TDist(n - 1)

    # Two-sided p-value
    p_HLN = 2 * ccdf(t_dist, abs(DM_HLN))

    # One-sided p-value favouring the reference model
    p_HLN_left = cdf(t_dist, DM_HLN)

    return (
        N = n,
        Effective_horizon = h,
        HAC_lags = lags,
        Mean_difference = mean_d,
        HAC_SE = se,
        Correction = correction,
        DM = DM,
        DM_HLN = DM_HLN,
        p_asymptotic = p_asymptotic,
        p_HLN = p_HLN,
        p_HLN_left = p_HLN_left,
        Significant_HLN = p_HLN < alpha
    )

end

# ============================================================
# GLOBAL HLN-STYLE DM TESTS
# ============================================================

hln_results = NamedTuple[]

for d_origin in origin_differences

    score_name = first(d_origin.Score)
    benchmark  = first(d_origin.Benchmark)

    sort!(d_origin, :origin_id)

    @assert d_origin.origin_id == origins

    test_hln = dm_test_hln(
        d_origin.Difference;
        lags = hac_lags,
        h = 1,
        alpha = alpha
    )

    push!(
        hln_results,
        merge(
            (
                Score = score_name,
                Reference = tv_model,
                Benchmark = benchmark
            ),
            test_hln,
            (
                Favours = test_hln.DM_HLN < 0 ?
                    tv_model : benchmark,
            )
        )
    )

end

dm_hln_results = DataFrame(hln_results)

display(
    select(
        dm_hln_results,
        :Score,
        :Benchmark,
        :DM,
        :DM_HLN,
        :p_asymptotic,
        :p_HLN,
        :p_HLN_left,
        :Significant_HLN
    )
)