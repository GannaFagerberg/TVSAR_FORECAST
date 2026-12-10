#!/usr/bin/env julia
# Standalone LPS comparison: TV-SAR, MSTL, MSARIMA.
# TV-SAR model chosen using origins 1:20; all models evaluated on 21:52.
# Convention: LPS = log predictive density (larger is better).

using CSV
using DataFrames
using JLD2
using Plots
using Statistics

# ============================================================
# 1. SETTINGS
# ============================================================
results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_24"
msarima_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\msarima_fixed"
mstl_dir    = raw"C:\Users\Anna Fagerberg\Desktop\results\mstl"

selection_origins  = collect(1:20)
evaluation_origins = collect(21:52)
N_H = 168

comparison_dir = joinpath(results_dir, "MODEL_COMPARISON_20_32")
mkpath(comparison_dir)

# Optional: specify the exact benchmark column name if automatic matching fails.
# Examples: :LPS, :lps, :log_predictive_density
# Leave as nothing to auto-detect from the names below.
benchmark_lps_column = nothing

# IMPORTANT: This script assumes benchmark CSV scores are LOG predictive densities,
# not negative log scores or CRPS. No sign changes are applied automatically.

# ============================================================
# 2. LOAD TV-SAR AND SELECT MODEL USING ORIGINS 1:20
# ============================================================
results = JLD2.load(joinpath(results_dir, "combined_results_24.jld2"))
combined = results["models"]

function get_tvsar_lps(data, requested_origins, n_h, model)
    origins = Int.(data["completed_origins"])
    scores  = Matrix{Float64}(data["LPSs"])
    @assert size(scores) == (length(origins), n_h) "TV-SAR size mismatch: $model"
    @assert length(unique(origins)) == length(origins) "Duplicate TV-SAR origins: $model"
    row_ids = [findfirst(==(o), origins) for o in requested_origins]
    @assert all(!isnothing, row_ids) "Missing TV-SAR origins in $model"
    subset = scores[Int.(row_ids), :]
    @assert all(isfinite, subset) "Nonfinite TV-SAR LPS in $model"
    return subset
end

selection_ranking = DataFrame(model=String[], mean_LPS_selection=Float64[])
for (name, data) in combined
    scores = get_tvsar_lps(data, selection_origins, N_H, name)
    push!(selection_ranking, (string(name), mean(scores)))
end
@assert nrow(selection_ranking) == 27 "Expected 27 TV-SAR configurations"
sort!(selection_ranking, :mean_LPS_selection, rev=true)

best_name = selection_ranking.model[1]
tv_LPS = get_tvsar_lps(combined[best_name], evaluation_origins, N_H, best_name)

# E.g. SAR233 -> TV-SAR(2,3,3)
m = match(r"^SAR(\d)(\d)(\d)$", best_name)
tv_label = isnothing(m) ? "TV-SAR ($best_name)" :
           "TV-SAR($(join(m.captures, ",")))"

println("Selected TV-SAR model: ", best_name)
println("Selection LPS (origins 1:20): ", selection_ranking.mean_LPS_selection[1])

# ============================================================
# 3. LOAD BENCHMARK LPS FROM PER-ORIGIN CSV FILES
# ============================================================
function detect_lps_column(df, file, override)
    if !isnothing(override)
        col = Symbol(override)
        col in propertynames(df) || error("Column $col not found in $file. Available: $(names(df))")
        return col
    end
    candidates = [
        :LPS, :lps, :log_predictive_score, :log_predictive_density,
        :log_pred_density, :log_score, :logscore, :logpdf,
        :predictive_log_density, :log_density
    ]
    matches = [c for c in candidates if c in propertynames(df)]
    if length(matches) != 1
        error("Cannot uniquely identify LPS column in $file. " *
              "Columns: $(names(df)). Set benchmark_lps_column explicitly.")
    end
    return only(matches)
end

function read_benchmark_lps(dir, origins, n_h, override; model)
    scores = Matrix{Float64}(undef, length(origins), n_h)
    for (i, origin) in enumerate(origins)
        file = joinpath(dir, "origin_$(lpad(origin, 4, '0')).csv")
        isfile(file) || error("Missing $model benchmark file: $file")
        df = CSV.read(file, DataFrame)
        :horizon in propertynames(df) || error("Missing horizon column: $file")
        nrow(df) == n_h || error("Expected $n_h rows in $file, got $(nrow(df))")
        sort!(df, :horizon)
        Int.(df.horizon) == collect(1:n_h) || error("Incorrect horizons in $file")
        if :origin_id in propertynames(df)
            all(df.origin_id .== origin) || error("Incorrect origin_id in $file")
        end
        col = detect_lps_column(df, file, override)
        values = Float64.(df[!, col])
        all(isfinite, values) || error("Nonfinite $model LPS in $file")
        scores[i, :] = values
        if i == 1
            println("$model: reading benchmark LPS from column :$col")
        end
    end
    return scores
end

mstl_LPS = read_benchmark_lps(mstl_dir, evaluation_origins, N_H,
                              benchmark_lps_column; model="MSTL")
msarima_LPS = read_benchmark_lps(msarima_dir, evaluation_origins, N_H,
                                 benchmark_lps_column; model="MSARIMA")

# ============================================================
# 4. GLOBAL, BY-HORIZON, AND BY-ORIGIN RESULTS
# ============================================================
models = [(tv_label, tv_LPS), ("MSTL", mstl_LPS), ("MSARIMA", msarima_LPS)]
global_lps = DataFrame(Model=String[], mean_LPS=Float64[])
horizon_lps = DataFrame(Model=String[], horizon=Int[], mean_LPS=Float64[])
origin_lps = DataFrame(Model=String[], origin_id=Int[], mean_LPS=Float64[])

for (name, scores) in models
    @assert size(scores) == (length(evaluation_origins), N_H)
    push!(global_lps, (name, mean(scores)))
    for h in 1:N_H
        push!(horizon_lps, (name, h, mean(view(scores, :, h))))
    end
    for (i, origin) in enumerate(evaluation_origins)
        push!(origin_lps, (name, origin, mean(view(scores, i, :))))
    end
end

sort!(global_lps, :mean_LPS, rev=true)
println("\n========================================")
println("GLOBAL LPS — evaluation origins 21:52")
println("Larger values indicate better predictive density")
println("========================================")
show(stdout, MIME("text/plain"), global_lps)
println("\n")

# ============================================================
# 5. SAVE TABLES
# ============================================================
CSV.write(joinpath(comparison_dir, "TVSAR_LPS_selection_20.csv"), selection_ranking)
CSV.write(joinpath(comparison_dir, "global_LPS.csv"), global_lps)
CSV.write(joinpath(comparison_dir, "LPS_by_horizon.csv"), horizon_lps)
CSV.write(joinpath(comparison_dir, "LPS_by_origin.csv"), origin_lps)

# ============================================================
# 6. LPS BY FORECAST HORIZON FIGURE
# ============================================================
p_lps = plot(
    xlabel="Forecast horizon (hours)",
    ylabel="Mean log predictive score",
    grid=false,
    legend=:best,
    background_color=:white,
    linewidth=2.5,
    size=(900, 530),
)
for (name, scores) in models
    plot!(p_lps, 1:N_H, vec(mean(scores, dims=1)); label=name, lw=2.5)
end

display(p_lps)
savefig(p_lps, joinpath(comparison_dir, "LPS_by_horizon.pdf"))
savefig(p_lps, joinpath(comparison_dir, "LPS_by_horizon.png"))

println("Saved LPS tables and figures in: ", comparison_dir)
