# ============================================================
# SELECT FORECAST ORIGINS BASED ON CRPS
# ============================================================

origin_difficulty_crps = combine(
    groupby(summary_origin, :origin_id),
    :CRPS_MW => mean => :Mean_CRPS,
    :RMSE_MW => mean => :Mean_RMSE,
    :MAE_MW => mean => :Mean_MAE,
    :mean_LPS => mean => :Mean_LPS
)

# Lower CRPS corresponds to better forecasting performance

sort!(origin_difficulty_crps, :Mean_CRPS)

origin_difficulty_crps.Rank = 1:nrow(origin_difficulty_crps)

display(origin_difficulty_crps)

# ------------------------------------------------------------
# Select easy, moderate and difficult forecasting periods
# ------------------------------------------------------------

selected_origins_crps = Int[]

for q in [0.10, 0.50, 0.90]

    target = quantile(
        origin_difficulty_crps.Mean_CRPS, q
    )

    idx = argmin(
        abs.(origin_difficulty_crps.Mean_CRPS .- target)
    )

    push!(
        selected_origins_crps,
        origin_difficulty_crps.origin_id[idx]
    )

end

selected_weeks_crps = DataFrame(
    Difficulty = ["Easy", "Moderate", "Difficult"],
    origin_id = selected_origins_crps
)

selected_weeks_crps = leftjoin(
    selected_weeks_crps,
    origin_difficulty_crps;
    on = :origin_id
)

display(selected_weeks_crps)

println("Selected origins: ", selected_origins_crps)

selected_results_crps = summary_origin[
    in.(
        summary_origin.origin_id,
        Ref(selected_origins_crps)
    ),
    :
]

display(
    select(
        sort(
            selected_results_crps,
            [:origin_id, :CRPS_MW]
        ),
        :origin_id,
        :Model,
        :MAE_MW,
        :RMSE_MW,
        :mean_LPS,
        :CRPS_MW,
        :Coverage95,
        :Width95,
        :IS95
    )
)

comparison_selection = DataFrame(
    Difficulty = ["Easy", "Moderate", "Difficult"],
    RMSE = [58, 39, 28],
    LPS = [64, 59, 53],
    CRPS = selected_origins_crps
)

display(comparison_selection)