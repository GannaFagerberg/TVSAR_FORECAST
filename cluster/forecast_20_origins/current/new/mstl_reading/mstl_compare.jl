using CSV
using DataFrames
using Statistics
using Distributions
using Plots

# ============================================================
# 1. SETTINGS
# ============================================================

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results"

evaluation_origins = collect(21:72)
N_H = 168

# ============================================================
# 2. LOAD AND EVALUATE MSTL-ETS
# ============================================================

function load_mstl(spec)

    @assert spec in ("double", "annual")

    prefix = "mstl_ets_$(spec)"

    model = spec == "double" ?
        "MSTL-ETS(24,168)" :
        "MSTL-ETS(24,168,8736)"

    dir = joinpath(
        results_dir,
        "results_$(prefix)_21_72"
    )

    # --------------------------------------------------------
    # Load forecasts INCLUDING existing CRPS and IS95
    # --------------------------------------------------------

    forecasts = CSV.read(
        joinpath(dir, "$(prefix)_forecasts_with_scores_21_72.csv"),
        DataFrame
    )

    # --------------------------------------------------------
    # Validate forecasts
    # --------------------------------------------------------

    @assert nrow(forecasts) == length(evaluation_origins) * N_H
    @assert sort(unique(forecasts.origin)) == evaluation_origins

    for df in groupby(forecasts, :origin)
        @assert sort(df.horizon) == collect(1:N_H)
    end

    sort!(forecasts, [:origin, :horizon])

    # --------------------------------------------------------
    # Load existing summary metrics
    # --------------------------------------------------------

    global_metrics = CSV.read(
        joinpath(dir, "$(prefix)_global_metrics_21_72.csv"),
        DataFrame
    )

    horizon_metrics = CSV.read(
        joinpath(dir, "$(prefix)_horizon_metrics_21_72.csv"),
        DataFrame
    )

    origin_metrics = CSV.read(
        joinpath(dir, "$(prefix)_origin_metrics_21_72.csv"),
        DataFrame
    )

    @assert nrow(global_metrics) == 1

    sort!(horizon_metrics, :horizon)
    sort!(origin_metrics, :origin)

    @assert horizon_metrics.horizon == collect(1:N_H)
    @assert origin_metrics.origin == evaluation_origins

    # --------------------------------------------------------
    # LPS: Gaussian predictive density on log scale
    # --------------------------------------------------------

    @assert all(
        x -> isfinite(x) && x > 0,
        forecasts.actual
    )

    @assert all(isfinite, forecasts.mu_log_raw)

    @assert all(
        x -> isfinite(x) && x > 0,
        forecasts.sigma_log_raw
    )

    forecasts.LPS = logpdf.(
        Normal.(
            forecasts.mu_log_raw,
            forecasts.sigma_log_raw
        ),
        log.(forecasts.actual)
    )

    # --------------------------------------------------------
    # Additional Winkler interval scores
    #
    # CRPS and IS95 are already computed in R.
    # Only IS80 and IS90 are calculated here.
    # --------------------------------------------------------

    for (level, alpha) in (
        (80, 0.20),
        (90, 0.10)
    )

        lower = forecasts[!, Symbol("lower$(level)")]
        upper = forecasts[!, Symbol("upper$(level)")]

        @assert all(isfinite, lower)
        @assert all(isfinite, upper)
        @assert all(lower .<= upper)

        forecasts[!, Symbol("IS$(level)")] =
            (upper .- lower) .+
            (2 / alpha) .* (
                max.(lower .- forecasts.actual, 0.0) .+
                max.(forecasts.actual .- upper, 0.0)
            )

    end

    # --------------------------------------------------------
    # Aggregate all probabilistic scores
    # --------------------------------------------------------

    for score in [:LPS, :CRPS, :IS80, :IS90, :IS95]

        @assert score in propertynames(forecasts)
        @assert all(isfinite, forecasts[!, score])

        out_col = score == :LPS ? :mean_LPS : score

        # Global score
        global_metrics[!, out_col] = [
            mean(forecasts[!, score])
        ]

        # Horizon-specific score
        hs = combine(
            groupby(forecasts, :horizon),
            score => mean => out_col
        )

        # Origin-specific score
        os = combine(
            groupby(forecasts, :origin),
            score => mean => out_col
        )

        # Remove existing columns if necessary
        if out_col in propertynames(horizon_metrics)
            select!(horizon_metrics, Not(out_col))
        end

        if out_col in propertynames(origin_metrics)
            select!(origin_metrics, Not(out_col))
        end

        # Merge additional scores
        horizon_metrics = leftjoin(
            horizon_metrics,
            hs;
            on = :horizon,
            validate = (true, true)
        )

        origin_metrics = leftjoin(
            origin_metrics,
            os;
            on = :origin,
            validate = (true, true)
        )

        @assert !any(
            ismissing,
            horizon_metrics[!, out_col]
        )

        @assert !any(
            ismissing,
            origin_metrics[!, out_col]
        )

    end

    sort!(horizon_metrics, :horizon)
    sort!(origin_metrics, :origin)

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    println("\n", model)
    println("Number of forecasts: ", nrow(forecasts))
    println("Number of origins: ", length(unique(forecasts.origin)))
    println("Forecast horizon: ", maximum(forecasts.horizon))
    println("Mean LPS: ", only(global_metrics.mean_LPS))
    println("Mean CRPS: ", only(global_metrics.CRPS))
    println("Mean IS95: ", only(global_metrics.IS95))

    return (
        forecasts = forecasts,
        global_metrics = global_metrics,
        horizon_metrics = horizon_metrics,
        origin_metrics = origin_metrics
    )

end

# ============================================================
# 3. LOAD BOTH MSTL-ETS MODELS
# ============================================================

mstl_double = load_mstl("double")
mstl_annual = load_mstl("annual")

# Validate alignment across models

@assert mstl_double.forecasts.origin ==
        mstl_annual.forecasts.origin

@assert mstl_double.forecasts.horizon ==
        mstl_annual.forecasts.horizon

@assert mstl_double.forecasts.timestamp ==
        mstl_annual.forecasts.timestamp

@assert mstl_double.forecasts.actual ≈
        mstl_annual.forecasts.actual

# ============================================================
# 4. GLOBAL METRICS
# ============================================================

display(mstl_double.global_metrics)
display(mstl_annual.global_metrics)

# ============================================================
# 5. HORIZON-SPECIFIC METRICS
# ============================================================

display(mstl_double.horizon_metrics)
display(mstl_annual.horizon_metrics)

# ============================================================
# 6. ORIGIN-SPECIFIC METRICS
# ============================================================

display(mstl_double.origin_metrics)
display(mstl_annual.origin_metrics)

# ============================================================
# 7. SUMMARY TABLE FOR THE PAPER
# ============================================================

models_mstl = [
    mstl_double,
    mstl_annual
]

paper_table_mstl = DataFrame(

    Model = [
        "MSTL-ETS(24,168)",
        "MSTL-ETS(24,168,8736)"
    ],

    MAE = [
        only(x.global_metrics.MAE_median)
        for x in models_mstl
    ],

    RMSE = [
        only(x.global_metrics.RMSE_median)
        for x in models_mstl
    ],

    LPS = [
        only(x.global_metrics.mean_LPS)
        for x in models_mstl
    ],

    Coverage95 = [
        100 * only(x.global_metrics.coverage95)
        for x in models_mstl
    ],

    Width95 = [
        only(x.global_metrics.width95)
        for x in models_mstl
    ],

    IS95 = [
        only(x.global_metrics.IS95)
        for x in models_mstl
    ],

    CRPS = [
        only(x.global_metrics.CRPS)
        for x in models_mstl
    ]

)

display(paper_table_mstl)