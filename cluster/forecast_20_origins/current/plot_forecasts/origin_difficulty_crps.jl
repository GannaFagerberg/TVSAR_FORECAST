origin_difficulty_lps = combine(
    groupby(summary_origin, :origin_id),
    :mean_LPS => mean => :Mean_LPS,
    :RMSE_MW => mean => :Mean_RMSE,
    :MAE_MW => mean => :Mean_MAE,
    :CRPS_MW => mean => :Mean_CRPS
)

# Higher LPS corresponds to better forecasting performance
sort!(origin_difficulty_lps, :Mean_LPS; rev = true)

origin_difficulty_lps.Rank = 1:nrow(origin_difficulty_lps)

display(origin_difficulty_lps)

selected_origins_lps = Int[]

for q in [0.90, 0.50, 0.10]

    target = quantile(
        origin_difficulty_lps.Mean_LPS, q
    )

    idx = argmin(
        abs.(origin_difficulty_lps.Mean_LPS .- target)
    )

    push!(
        selected_origins_lps,
        origin_difficulty_lps.origin_id[idx]
    )

end

selected_weeks_lps = DataFrame(
    Difficulty = ["Easy", "Moderate", "Difficult"],
    origin_id = selected_origins_lps
)

selected_weeks_lps = leftjoin(
    selected_weeks_lps,
    origin_difficulty_lps;
    on = :origin_id
)

display(selected_weeks_lps)