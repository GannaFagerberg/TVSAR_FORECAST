
using CSV
using DataFrames
using PrettyTables
using CSV
using DataFrames
using Printf
using Plots
using Statistics

model_summary = CSV.read(
    raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1\model_summary.csv",
    DataFrame
)

#model_summary = CSV.read(raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_24\model_summary_24.csv",DataFrame)

# Choose the best model according to LPS
report_table = select(
    model_summary,
    :p_regular, :p_daily, :p_weekly, :mean_LPS
)

# Sort by LPS (highest = best)
sort!(report_table, :mean_LPS, rev=true)

# Generate LaTeX table
println("\\begin{table}[htbp]")
println("\\centering")
println("\\caption{Mean log predictive score across forecast origins and horizons.}")
println("\\label{tab:tvsar_lps}")
println("\\begin{tabular}{lc}")
println("\\toprule")
println("Model & Mean LPS \\\\")
println("\\midrule")

for (i, row) in enumerate(eachrow(report_table))

    model = "\$\\mathrm{TV\\!-\\!SAR}($(row.p_regular),$(row.p_daily),$(row.p_weekly))_{(24,168)}\$"
    lps = @sprintf("%.4f", row.mean_LPS)

    if i == 1
        println("\\textbf{", model, "} & \\textbf{", lps, "} \\\\")
    else
        println(model, " & ", lps, " \\\\")
    end
end

println("\\bottomrule")
println("\\end{tabular}")
println("\\end{table}")

##################################################################
### Glbal mAE and RMSEusing CSV, DataFrames, Statistics, Plots
##################################################################

#results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_24"

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1"
model_summary = CSV.read(
    joinpath(results_dir, "model_summary.csv"),
    DataFrame
)

# Select best model: TV-SAR(1,2,3)
best_model = filter(
    row -> row.p_regular == 1 &&
           row.p_daily   == 2 &&
           row.p_weekly  == 3,
    model_summary
)

best_model = filter(
    row -> row.p_regular == 1 &&
           row.p_daily   == 2 &&
           row.p_weekly  == 3,
    model_summary
)

@assert nrow(best_model) == 1

# Global comparison table
global_metrics = DataFrame(
    Model = ["TV-SAR(1,2,3)"],
    MAE   = best_model.MAE_raw,
    RMSE  = best_model.RMSE_raw
)

display(global_metrics)

### Over horisons
horizon_summary = CSV.read(
    joinpath(results_dir, "horizon_summary.csv"),
    DataFrame
)

# Select the same best model
best_horizon = filter(
    :model => ==(best_model.model[1]),
    horizon_summary
)

sort!(best_horizon, :horizon)

# Keep horizon-specific error measures
horizon_metrics = select(
    best_horizon,
    :horizon,
    :MAE_raw => :MAE,
    :RMSE_raw => :RMSE
)

# Add model name for future comparisons
insertcols!(
    horizon_metrics,
    1,
    :Model => fill("TV-SAR(1,2,3)", nrow(horizon_metrics))
)

display(horizon_metrics)

comparison_dir = joinpath(results_dir, "MODEL_COMPARISON")
mkpath(comparison_dir)

CSV.write(
    joinpath(comparison_dir, "global_metrics.csv"),
    global_metrics
)

CSV.write(
    joinpath(comparison_dir, "horizon_metrics.csv"),
    horizon_metrics
)

## PLOTS
p_mae = plot(
    horizon_metrics.horizon,
    horizon_metrics.MAE;
    label = "TV-SAR(1,2,3)",
    xlabel = "Forecast horizon (hours)",
    ylabel = "MAE",
    lw = 2.5,
    grid = false,
    legend = :topleft
)

p_rmse = plot(
    horizon_metrics.horizon,
    horizon_metrics.RMSE;
    label = "TV-SAR(1,2,3)",
    xlabel = "Forecast horizon (hours)",
    ylabel = "RMSE",
    lw = 2.5,
    grid = false,
    legend = :topleft
)

display(p_mae)
display(p_rmse)

# ============================================================
# MSARIMA FIXED: Extract predictions
# ============================================================

msarima_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\msarima_fixed"

files = filter(
    f -> occursin(r"^origin_\d{4}\.csv$", f),
    readdir(msarima_dir)
)

sort!(files)

@assert !isempty(files) "No MSARIMA origin files found"

println("Number of MSARIMA origins: ", length(files))

msarima_predictions = vcat(
    [CSV.read(joinpath(msarima_dir, f), DataFrame) for f in files]...
)

# Errors based on predictive median
msarima_predictions.abs_error =
    abs.(msarima_predictions.actual .- msarima_predictions.median)

msarima_predictions.sq_error =
    (msarima_predictions.actual .- msarima_predictions.median).^2

# ============================================================
# Global MAE and RMSE
# ============================================================

msarima_global = DataFrame(
    Model = ["MSARIMA"],
    MAE   = [mean(msarima_predictions.abs_error)],
    RMSE  = [sqrt(mean(msarima_predictions.sq_error))]
)

# ============================================================
# MAE and RMSE by forecast horizon
# ============================================================

msarima_horizon = combine(
    groupby(msarima_predictions, :horizon),
    :abs_error => mean => :MAE,
    :sq_error  => (x -> sqrt(mean(x))) => :RMSE
)

sort!(msarima_horizon, :horizon)

insertcols!(
    msarima_horizon,
    1,
    :Model => fill("MSARIMA", nrow(msarima_horizon))
)



########################
# MSTL
########################

#mstl_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\mstl"
mstl_dir = joinpath(dirname(results_dir), "mstl")
readdir(mstl_dir)

for file in filter(f -> endswith(lowercase(f), ".csv"), readdir(mstl_dir))
    df = CSV.read(joinpath(mstl_dir, file), DataFrame)
    println("\n$file")
    println("Columns: ", names(df))
    println("Rows: ", nrow(df))
end

### Extract MSTL results
using CSV, DataFrames, Statistics

mstl_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\mstl"

# Read all origin prediction files (exclude metrics files)
files = filter(
    f -> occursin(r"^origin_\d{4}\.csv$", f),
    readdir(mstl_dir)
)

sort!(files)

println("Number of MSTL origins: ", length(files))

# Combine predictions across all origins
mstl_predictions = vcat(
    [CSV.read(joinpath(mstl_dir, f), DataFrame) for f in files]...
)

# Calculate errors on original scale
mstl_predictions.abs_error =
    abs.(mstl_predictions.actual .- mstl_predictions.median)

mstl_predictions.sq_error =
    (mstl_predictions.actual .- mstl_predictions.median).^2

### Global MAE and RMSE for MSTL
mstl_global = DataFrame(
    Model = ["MSTL"],
    MAE   = [mean(mstl_predictions.abs_error)],
    RMSE  = [sqrt(mean(mstl_predictions.sq_error))]
)

display(mstl_global)

### Horizon
mstl_horizon = combine(
    groupby(mstl_predictions, :horizon),
    :abs_error => mean => :MAE,
    :sq_error  => (x -> sqrt(mean(x))) => :RMSE
)

sort!(mstl_horizon, :horizon)

insertcols!(
    mstl_horizon,
    1,
    :Model => fill("MSTL", nrow(mstl_horizon))
)

display(mstl_horizon)


# ============================================================
# Combine TV-SAR, MSTL and MSARIMA
# ============================================================

global_all = vcat(
    global_metrics,
    mstl_global,
    msarima_global
)

horizon_all = vcat(
    horizon_metrics,
    mstl_horizon,
    msarima_horizon
)

display(global_all)

# ============================================================
# Save combined results
# ============================================================

CSV.write(
    joinpath(comparison_dir, "global_metrics.csv"),
    global_all
)

CSV.write(
    joinpath(comparison_dir, "horizon_metrics.csv"),
    horizon_all
)


### PLOTS
using Plots

p_mae = plot(
    xlabel = "Forecast horizon (hours)",
    ylabel = "MAE",
    grid = false,
    legend = :topleft
)

p_rmse = plot(
    xlabel = "Forecast horizon (hours)",
    ylabel = "RMSE",
    grid = false,
    legend = :topleft
)

for df in groupby(horizon_all, :Model)
    plot!(
        p_mae,
        df.horizon,
        df.MAE;
        label = first(df.Model),
        lw = 2.5
    )

    plot!(
        p_rmse,
        df.horizon,
        df.RMSE;
        label = first(df.Model),
        lw = 2.5
    )
end

display(p_mae)
display(p_rmse)