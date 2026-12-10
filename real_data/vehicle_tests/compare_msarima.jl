using CSV
using DataFrames
using Dates

#origin = 26

output_dir = raw"C:\Users\Anna Fagerberg\Documents\results_sarima_vehicle_1_82"

origin_str = lpad(string(origin), 4, '0')

@assert isdir(output_dir) "Results directory not found"

# Load evaluation metrics
sarima_metrics = CSV.read(
    joinpath(output_dir, "sarima_vehicle_metrics_$(origin_str).csv"),
    DataFrame
)

# Load complete forecast path
sarima_forecast = CSV.read(
    joinpath(output_dir, "sarima_vehicle_origin_$(origin_str).csv"),
    DataFrame
)

# ============================================================
# Compare TV-SAR and SARIMA
# ============================================================
using Statistics
using DataFrames

# ============================================================
# Compare TV-SAR and SARIMA — including LPS
# ============================================================

main_metrics = [
    :MAE_median,
    :RMSE_median,
    :MAE_mean,
    :RMSE_mean,
    :mean_LPS,
    :CRPS,
    :Coverage95,
    :Width95,
    :IS95
]

tvsar_values = [
    MAE_median_local,
    RMSE_median_local,
    MAE_mean_local,
    RMSE_mean_local,
    mean(LPS_est),
    mean_CRPS_local,
    Coverage95_local,
    Width95_local,
    IS95_local
]

comparison = DataFrame(
    Metric = string.(main_metrics),
    TVSAR  = tvsar_values,
    SARIMA = [sarima_metrics[1, m] for m in main_metrics]
)

display(comparison)