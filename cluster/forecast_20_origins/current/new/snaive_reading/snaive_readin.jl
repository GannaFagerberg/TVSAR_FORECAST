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
# 2. SCORING FUNCTIONS
# ============================================================

# Analytical CRPS for lognormal predictive distribution
function crps_lognormal(y, mu, sigma)

    z = (log(y) - mu) / sigma
    m = exp(mu + sigma^2 / 2)
    Phi = Normal()

    return y * (2 * cdf(Phi, z) - 1) -
           2 * m * (
               cdf(Phi, z - sigma) +
               cdf(Phi, sigma / sqrt(2)) - 1
           )
end

# Winkler interval score
function winkler_score(y, lower, upper, alpha)

    return (upper - lower) +
           (2 / alpha) * max(lower - y, 0.0) +
           (2 / alpha) * max(y - upper, 0.0)
end

# ============================================================
# 3. LOAD AND EVALUATE EACH SNAIVE MODEL
# ============================================================

function load_snaive(s)

    model = "SNAIVE$(s)"
    prefix = "snaive$(s)"

    dir = joinpath(
        results_dir,
        "results_snaive$(s)_21_72"
    )

    forecasts = CSV.read(
        joinpath(dir, "$(prefix)_forecasts_21_72.csv"),
        DataFrame
    )

    # --------------------------------------------------------
    # Validate forecasts
    # --------------------------------------------------------

    @assert nrow(forecasts) == length(evaluation_origins) * N_H
    @assert sort(unique(forecasts.origin)) == evaluation_origins
    @assert sort(unique(forecasts.horizon)) == collect(1:N_H)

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
    # CRPS: lognormal predictive distribution on original scale
    # --------------------------------------------------------

    forecasts.CRPS = crps_lognormal.(
        forecasts.actual,
        forecasts.mu_log_raw,
        forecasts.sigma_log_raw
    )

    # --------------------------------------------------------
    # Winkler interval scores
    # --------------------------------------------------------

    for (level, alpha) in (
        (80, 0.20),
        (90, 0.10),
        (95, 0.05)
    )

        lower = forecasts[!, Symbol("lower$(level)")]
        upper = forecasts[!, Symbol("upper$(level)")]

        @assert all(isfinite, lower)
        @assert all(isfinite, upper)
        @assert all(lower .<= upper)

        forecasts[!, Symbol("IS$(level)")] = winkler_score.(
            forecasts.actual,
            lower,
            upper,
            alpha
        )

    end

    # --------------------------------------------------------
    # Aggregate all additional scores
    # --------------------------------------------------------

    @assert nrow(global_metrics) == 1

    for score in [:LPS, :CRPS, :IS80, :IS90, :IS95]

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

    @assert horizon_metrics.horizon == collect(1:N_H)
    @assert origin_metrics.origin == evaluation_origins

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
# 4. LOAD ALL SNAIVE MODELS
# ============================================================

snaive8736 = load_snaive(8736)
snaive168  = load_snaive(168)
snaive24   = load_snaive(24)

# Validate alignment across models
for obj in (snaive8736, snaive24)

    @assert obj.forecasts.origin == snaive168.forecasts.origin

    @assert obj.forecasts.horizon == snaive168.forecasts.horizon

    @assert obj.forecasts.actual ≈ snaive168.forecasts.actual

end

# ============================================================
# 5. GLOBAL METRICS
# ============================================================

display(snaive8736.global_metrics)
display(snaive168.global_metrics)
display(snaive24.global_metrics)

# ============================================================
# 6. HORIZON-SPECIFIC METRICS
# ============================================================

display(snaive8736.horizon_metrics)
display(snaive168.horizon_metrics)
display(snaive24.horizon_metrics)

# ============================================================
# 7. ORIGIN-SPECIFIC METRICS
# ============================================================

display(snaive8736.origin_metrics)
display(snaive168.origin_metrics)
display(snaive24.origin_metrics)

# ============================================================
# 8. SUMMARY TABLE FOR THE PAPER
# ============================================================

models_snaive = [
    snaive24,
    snaive168,
    snaive8736
]

paper_table = DataFrame(

    Model = [
        "SNAIVE(24)",
        "SNAIVE(168)",
        "SNAIVE(8736)"
    ],

    MAE = [
        only(x.global_metrics.MAE_median)
        for x in models_snaive
    ],

    RMSE = [
        only(x.global_metrics.RMSE_median)
        for x in models_snaive
    ],

    LPS = [
        only(x.global_metrics.mean_LPS)
        for x in models_snaive
    ],

    Coverage95 = [
        100 * only(x.global_metrics.coverage95)
        for x in models_snaive
    ],

    Width95 = [
        only(x.global_metrics.width95)
        for x in models_snaive
    ],

    IS95 = [
        only(x.global_metrics.IS95)
        for x in models_snaive
    ],

    CRPS = [
        only(x.global_metrics.CRPS)
        for x in models_snaive
    ]

)

display(paper_table)
