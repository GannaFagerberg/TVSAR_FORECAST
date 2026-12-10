using CSV
using DataFrames
using JLD2
using Statistics
using Printf

# ============================================================
# 1. SETTINGS
# ============================================================

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1"

selection_origins  = collect(1:20)
evaluation_origins = collect(21:52)

N_H = 168

# ============================================================
# 2. LOAD TV-SAR RESULTS
# ============================================================

results = JLD2.load(
    joinpath(results_dir, "combined_results.jld2")
)

combined = results["models"]

# ============================================================
# 3. COMPUTE METRICS FOR BOTH PERIODS
# ============================================================

function compute_ranking(combined, selected_origins, N_H)

    ranking = DataFrame(
        model = String[],
        mean_LPS = Float64[],
        MAE_raw = Float64[],
        RMSE_raw = Float64[]
    )

    for (model, data) in combined

        origins = Int.(data["completed_origins"])
        LPS = Matrix{Float64}(data["LPSs"])
        AEs = Matrix{Float64}(data["AEs_raw"])

        @assert size(LPS) == size(AEs)
        @assert size(LPS, 1) == length(origins)
        @assert size(LPS, 2) == N_H

        idx = [findfirst(==(o), origins) for o in selected_origins]

        @assert all(!isnothing, idx) "Missing origins for $model"

        rows = Int.(idx)

        push!(ranking, (
            model,
            mean(LPS[rows, :]),
            mean(AEs[rows, :]),
            sqrt(mean(AEs[rows, :].^2))
        ))
    end

    sort!(ranking, :mean_LPS, rev=true)

    return ranking
end

CSV.write(
    joinpath(results_dir, "ranking_selection_20.csv"),
    ranking_selection
)

# ============================================================
# 5. LATEX TABLES FOR PAPER AND SUPPLEMENT
# ============================================================

outdir = joinpath(results_dir, "MODEL_SELECTION_TABLES")
mkpath(outdir)

# Format model names, e.g. SAR233 -> TV-SAR(2,3,3)
function latex_model_name(model)
    m = match(r"^SAR(\d)(\d)(\d)$", model)
    @assert m !== nothing "Unexpected model name: $model"

    p, pd, pw = m.captures

    return "TV-SAR($p,$pd,$pw)"
end

# Highest-LPS model
best_model = ranking_selection.model[1]

# ============================================================
# TABLE 1: MAIN PAPER — TOP 10 MODELS
# ============================================================

top10 = first(ranking_selection, 10)

main_file = joinpath(outdir, "model_selection_top10.tex")

open(main_file, "w") do io

    println(io, raw"\begin{table}[htbp]")
    println(io, raw"\centering")
    println(io, raw"\caption{The ten highest-ranked TV-SAR specifications based on mean log predictive scores (LPS) over the first 20 forecast origins.}")
    println(io, raw"\label{tab:tvsar_selection}")
    println(io, raw"\begin{tabular}{lc}")
    println(io, raw"\toprule")
    println(io, raw"Model & Mean LPS \\")
    println(io, raw"\midrule")

    for row in eachrow(top10)

        model_label = latex_model_name(row.model)

        if row.model == best_model
            model_label = "\\textbf{$model_label}"
            lps_label = @sprintf("\\textbf{%.4f}", row.mean_LPS)
        else
            lps_label = @sprintf("%.4f", row.mean_LPS)
        end

        println(io,
            "$model_label & $lps_label " * "\\\\"
        )
    end

    println(io, raw"\bottomrule")
    println(io, raw"\end{tabular}")
    println(io, raw"\end{table}")
end

# ============================================================
# TABLE 2: SUPPLEMENT — ALL 27 MODELS
# ============================================================

supp_file = joinpath(outdir, "model_selection_full.tex")

open(supp_file, "w") do io

    println(io, raw"\begin{table}[htbp]")
    println(io, raw"\centering")
    println(io, raw"\caption{Model selection results for all TV-SAR specifications based on the first 20 forecast origins. MAE and RMSE are reported on the original electricity demand scale (MW).}")
    println(io, raw"\label{tab:tvsar_selection_full}")
    println(io, raw"\begin{tabular}{lccc}")
    println(io, raw"\toprule")
    println(io, raw"Model & Mean LPS & MAE (MW) & RMSE (MW) \\")
    println(io, raw"\midrule")

    for row in eachrow(ranking_selection)

        model_label = latex_model_name(row.model)

        if row.model == best_model
            model_label = "\\textbf{$model_label}"
            lps_label = @sprintf("\\textbf{%.4f}", row.mean_LPS)
        else
            lps_label = @sprintf("%.4f", row.mean_LPS)
        end

        mae_label = @sprintf("%.2f", row.MAE_raw)
        rmse_label = @sprintf("%.2f", row.RMSE_raw)

        println(io,
            "$model_label & $lps_label & $mae_label & $rmse_label " * "\\\\"
        )
    end

    println(io, raw"\bottomrule")
    println(io, raw"\end{tabular}")
    println(io, raw"\end{table}")
end

# ============================================================
# PRINT LATEX CODE FOR OVERLEAF
# ============================================================

println("\n========== MAIN PAPER: TOP 10 ==========\n")
println(read(main_file, String))

println("\n========== SUPPLEMENT: ALL MODELS ==========\n")
println(read(supp_file, String))

println("\nLaTeX tables saved to:")
println(outdir)