
using CSV
using DataFrames
using JLD2
using Statistics
using Distributions
using Printf

# ============================================================
# 1. DIRECTORIES
# ============================================================

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1"

mstl_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\mstl"

msarima_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\msarima_fixed"

comparison_dir = joinpath(results_dir, "MODEL_COMPARISON")
mkpath(comparison_dir)

const H = 168
const HAC_LAGS = 3

# ============================================================
# 2. SELECT BEST TV-SAR MODEL BY MEAN LPS
# ============================================================

model_summary = CSV.read(
    joinpath(results_dir, "model_summary.csv"),
    DataFrame
)

# Only compare complete model results
candidates = filter(:n_origins => ==(52), model_summary)

@assert nrow(candidates) == 27 "Expected 27 complete TV-SAR models"

sort!(candidates, :mean_LPS, rev=true)

best_name = candidates.model[1]
best_name = candidates.model[end]

# Select worst TV-SAR model according to MAE
#sort!(candidates, :MAE_raw, rev=true)
#worst_name = candidates.model[1]
#println("Worst TV-SAR model by MAE: ", worst_name)
#println("MAE: ", candidates.MAE_raw[1])


println("Best TV-SAR model: ", best_name)
println("Mean LPS: ", candidates.mean_LPS[1])

# ============================================================
# 3. LOAD TV-SAR ABSOLUTE ERRORS
# ============================================================

results = JLD2.load(
    joinpath(results_dir, "combined_results.jld2")
)

tv = results["models"][best_name]

tv_AE = Matrix{Float64}(tv["AEs_raw"])
tv_origins = Int.(tv["completed_origins"])

@assert size(tv_AE) == (length(tv_origins), H)
@assert length(unique(tv_origins)) == length(tv_origins)
@assert all(isfinite, tv_AE)
@assert all(tv_AE .>= 0)

# ============================================================
# 4. READ BENCHMARK PREDICTIONS
# ============================================================

function read_benchmark(dir)
    files = sort(filter(
        f -> occursin(r"^origin_\d{4}\.csv$", f),
        readdir(dir)
    ))

    @assert !isempty(files) "No origin files found in $dir"

    df_list = DataFrame[]

    for file in files
        origin = parse(Int, match(r"\d{4}", file).match)
        df = CSV.read(joinpath(dir, file), DataFrame)

        @assert all(in.(
            ["horizon", "actual", "median"],
            Ref(names(df))
        )) "Missing required columns in $file"

        @assert nrow(df) == H "Incorrect horizon count in $file"
        @assert sort(Int.(df.horizon)) == collect(1:H)

        # Use filename as authoritative origin identifier
        df.origin_id = fill(origin, nrow(df))

        push!(df_list, df)
    end

    predictions = vcat(df_list...)

    @assert all(isfinite, predictions.actual)
    @assert all(isfinite, predictions.median)

    predictions.AE = abs.(
        predictions.actual .- predictions.median
    )

    return predictions
end

mstl = read_benchmark(mstl_dir)
msarima = read_benchmark(msarima_dir)

# ============================================================
# 5. ALIGN BENCHMARK ERRORS WITH TV-SAR
# ============================================================

function error_matrix(predictions, origins)
    A = Matrix{Float64}(undef, length(origins), H)

    for (i, o) in enumerate(origins)
        df = predictions[predictions.origin_id .== o, :]

        @assert nrow(df) == H "Missing origin $o"
        sort!(df, :horizon)

        @assert Int.(df.horizon) == collect(1:H)
        A[i, :] = df.AE
    end

    return A
end

mstl_AE = error_matrix(mstl, tv_origins)
msarima_AE = error_matrix(msarima, tv_origins)

# ============================================================
# 6. DM TEST WITH NEWEY-WEST HAC VARIANCE
# ============================================================

function dm_test(AE1, AE2; loss=:MAE, lags=3)

    @assert size(AE1) == size(AE2)

    L1 = loss == :MAE ? AE1 : AE1 .^ 2
    L2 = loss == :MAE ? AE2 : AE2 .^ 2

    # Mean loss difference per weekly origin
    d = vec(mean(L1 .- L2, dims=2))

    n = length(d)
    @assert 0 <= lags < n

    dbar = mean(d)
    u = d .- dbar

    # Newey-West / Bartlett long-run variance
    gamma0 = sum(u .^ 2) / n
    longrunvar = gamma0

    for k in 1:lags
        gamma_k = sum(
            u[(k+1):end] .* u[1:(end-k)]
        ) / n

        weight = 1 - k / (lags + 1)

        longrunvar += 2 * weight * gamma_k
    end

    @assert longrunvar > 0 "Non-positive HAC variance"

    se = sqrt(longrunvar / n)

    DM = dbar / se

    # Asymptotic two-sided p-value
    pvalue = 2 * ccdf(Normal(), abs(DM))

    return (
        mean_loss_1 = mean(L1),
        mean_loss_2 = mean(L2),
        mean_difference = dbar,
        DM = DM,
        pvalue = pvalue,
        n_origins = n
    )
end

# ============================================================
# 7. COMPARE BEST TV-SAR WITH BOTH BENCHMARKS
# ============================================================

dm_results = DataFrame(
    TVSAR = String[],
    Benchmark = String[],
    Loss = String[],
    N = Int[],
    TVSAR_loss = Float64[],
    Benchmark_loss = Float64[],
    Difference = Float64[],
    DM = Float64[],
    pvalue = Float64[]
)

for (name, benchmark_AE) in [
    ("MSTL", mstl_AE),
    ("MSARIMA", msarima_AE)
]
    for loss in (:MAE, :MSE)

        r = dm_test(
            tv_AE,
            benchmark_AE;
            loss=loss,
            lags=HAC_LAGS
        )

        push!(dm_results, (
            best_name,
            name,
            string(loss),
            r.n_origins,
            r.mean_loss_1,
            r.mean_loss_2,
            r.mean_difference,
            r.DM,
            r.pvalue
        ))
    end
end

display(dm_results)

# ============================================================
# 8. SAVE RESULTS
# ============================================================

CSV.write(
    joinpath(comparison_dir, "DM_best_TVSAR.csv"),
    dm_results
)

println("\nDM results saved successfully.")
