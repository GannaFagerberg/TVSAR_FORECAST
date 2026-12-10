using Random, Statistics, DataFrames, Distributions

# ============================================================
# BOOTSTRAP DIEBOLD-MARIANO TEST
# Circular moving block bootstrap
# ============================================================

function dm_test_bootstrap(
    d;
    lags = 3,
    alpha = 0.10,
    B = 10000,
    block_length = 4,
    seed = 12345
)

    rng = MersenneTwister(seed)

    n = length(d)

    @assert 1 <= block_length <= n
    @assert 0 <= lags < n
    @assert all(isfinite, d)

    # --------------------------------------------------------
    # Observed DM statistic
    # --------------------------------------------------------

    mean_d = mean(d)

    lrv = hac_lrv(d, lags)

    @assert lrv > 0

    se = sqrt(lrv / n)

    DM_obs = mean_d / se

    p_asymptotic = 2 * ccdf(Normal(), abs(DM_obs))

    # --------------------------------------------------------
    # Centre loss differentials under H0
    # --------------------------------------------------------

    d_centered = d .- mean_d

    # Number of blocks required
    nblocks = cld(n, block_length)

    DM_boot = Float64[]

    # --------------------------------------------------------
    # Bootstrap replications
    # --------------------------------------------------------

    for b in 1:B

        d_boot = Float64[]

        for j in 1:nblocks

            # Random starting position
            start = rand(rng, 1:n)

            # Circular block of consecutive observations
            for k in 0:(block_length - 1)

                idx = mod1(start + k, n)

                push!(d_boot, d_centered[idx])

            end
        end

        # Retain exactly n observations
        resize!(d_boot, n)

        # Re-estimate long-run variance
        lrv_boot = hac_lrv(d_boot, lags)

        if isfinite(lrv_boot) && lrv_boot > 0

            se_boot = sqrt(lrv_boot / n)

            DM_b = mean(d_boot) / se_boot

            if isfinite(DM_b)
                push!(DM_boot, DM_b)
            end

        end
    end

    B_valid = length(DM_boot)

    @assert B_valid > 0

    # --------------------------------------------------------
    # Bootstrap p-values
    # --------------------------------------------------------

    # Two-sided, absolute-statistic bootstrap test
    p_boot_two = (
        1 + count(abs.(DM_boot) .>= abs(DM_obs))
    ) / (B_valid + 1)

    # One-sided: reference model has lower expected loss
    p_boot_left = (
        1 + count(DM_boot .<= DM_obs)
    ) / (B_valid + 1)

    # One-sided: alternative model has lower expected loss
    p_boot_right = (
        1 + count(DM_boot .>= DM_obs)
    ) / (B_valid + 1)

    # Equal-tailed two-sided bootstrap p-value
    p_boot_equal_tailed = min(
        1.0,
        2 * min(p_boot_left, p_boot_right)
    )

    return (
        N = n,
        Mean_difference = mean_d,
        HAC_SE = se,
        DM = DM_obs,
        Block_length = block_length,
        HAC_lags = lags,
        B_valid = B_valid,
        B_invalid = B - B_valid,
        p_asymptotic = p_asymptotic,
        p_boot_two = p_boot_two,
        p_boot_equal_tailed = p_boot_equal_tailed,
        p_boot_left = p_boot_left,
        p_boot_right = p_boot_right,
        Significant_boot = p_boot_two < alpha
    )

end


# ============================================================
# GLOBAL BOOTSTRAP DM TESTS
# ============================================================

B_boot = 10000

block_lengths = [2, 3, 4, 5]

bootstrap_results = NamedTuple[]

for d_origin in origin_differences

    score_name = first(d_origin.Score)

    benchmark = first(d_origin.Benchmark)

    sort!(d_origin, :origin_id)

    @assert d_origin.origin_id == origins

    for block_length in block_lengths

        test_boot = dm_test_bootstrap(
            d_origin.Difference;
            lags = hac_lags,
            alpha = alpha,
            B = B_boot,
            block_length = block_length,
            seed = 12345
        )

        push!(
            bootstrap_results,
            merge(
                (
                    Score = score_name,
                    Reference = tv_model,
                    Benchmark = benchmark
                ),
                test_boot,
                (
                    Favours = test_boot.DM < 0 ?
                        tv_model : benchmark,
                )
            )
        )

    end
end

dm_bootstrap_results = DataFrame(bootstrap_results)

sort!(
    dm_bootstrap_results,
    [:Score, :Benchmark, :Block_length]
)

println("\nGLOBAL BOOTSTRAP DIEBOLD-MARIANO TESTS")

show(
    dm_bootstrap_results;
    allrows = true,
    allcols = true
)

dm_bootstrap_summary = unstack(
    select(
        dm_bootstrap_results,
        :Score,
        :Benchmark,
        :p_asymptotic,
        :Block_length,
        :p_boot_two
    ),
    [:Score, :Benchmark, :p_asymptotic],
    :Block_length,
    :p_boot_two
)

display(dm_bootstrap_summary)