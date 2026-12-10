using DataFrames, Statistics

origin_difficulty = combine(
    groupby(summary_origin, :origin_id),
    :RMSE_MW => mean => :Mean_RMSE,
    :MAE_MW => mean => :Mean_MAE,
    :CRPS_MW => mean => :Mean_CRPS,
    :mean_LPS => mean => :Mean_LPS
)

sort!(origin_difficulty, :Mean_RMSE)

origin_difficulty.Rank = 1:nrow(origin_difficulty)

display(origin_difficulty)

d = sort(origin_difficulty, :origin_id)

p_difficulty = bar(
    d.origin_id,
    d.Mean_RMSE;
    xlabel = "Forecast origin",
    ylabel = "Average RMSE (MW)",
    legend = false,
    color = colors[3],
    grid = false,
    framestyle = :axes,
    size = (1000,450),
    xticks = 21:3:72,
    yformatter = :plain
)

hline!(
    p_difficulty,
    [median(d.Mean_RMSE)];
    color = :black,
    linestyle = :dash,
    linewidth = 2,
    label = ""
)

display(p_difficulty)

selected_origins = Int[]

for q in [0.10, 0.50, 0.90]

    target = quantile(origin_difficulty.Mean_RMSE, q)

    idx = argmin(
        abs.(origin_difficulty.Mean_RMSE .- target)
    )

    push!(
        selected_origins,
        origin_difficulty.origin_id[idx]
    )

end

selected_weeks = DataFrame(
    Difficulty = ["Easy", "Moderate", "Difficult"],
    origin_id = selected_origins
)

selected_weeks = leftjoin(
    selected_weeks,
    origin_difficulty;
    on = :origin_id
)

display(selected_weeks)

selected_results = summary_origin[
    in.(summary_origin.origin_id, Ref(selected_origins)),
    :
]

display(
    select(
        sort(selected_results, [:origin_id, :RMSE_MW]),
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