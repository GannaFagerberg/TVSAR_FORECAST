using Statistics
using DataFrames

center = d["center_value"]
y_actual = d["y_test_raw"]

# Retain entire valid trajectories
valid_correct = vec(
    all(yPred_correct .+ center .<= log(1e6), dims=1)
)

Y_correct = exp.(yPred_correct[:, valid_correct] .+ center)

@show size(Y_correct)

median_correct = vec(median(Y_correct, dims=2))
mean_correct   = vec(mean(Y_correct, dims=2))

err_median = y_actual .- median_correct
err_mean   = y_actual .- mean_correct

MAE_median_correct  = mean(abs.(err_median))
RMSE_median_correct = sqrt(mean(abs2, err_median))

MAE_mean_correct  = mean(abs.(err_mean))
RMSE_mean_correct = sqrt(mean(abs2, err_mean))

H = length(y_actual)

CRPS_correct = zeros(H)

for h in 1:H

    draws = sort(collect(view(Y_correct, h, :)))
    n = length(draws)

    CRPS_correct[h] =
        mean(abs.(draws .- y_actual[h])) -
        sum((2*i - n - 1) * draws[i] for i in 1:n) / n^2

end
lower_correct = [
    quantile(view(Y_correct, h, :), 0.025)
    for h in 1:H
]

upper_correct = [
    quantile(view(Y_correct, h, :), 0.975)
    for h in 1:H
]

lower_wrong = d["q025"]
upper_wrong = d["q975"]

function interval_metrics(y, lower, upper; α=0.05)

    coverage = mean(
        (y .>= lower) .& (y .<= upper)
    )

    width = mean(upper .- lower)

    IS = mean(
        (upper .- lower) .+
        (2/α) .* max.(lower .- y, 0.0) .+
        (2/α) .* max.(y .- upper, 0.0)
    )

    return coverage, width, IS
end

Coverage95_wrong, Width95_wrong, IS95_wrong =
    interval_metrics(y_actual, lower_wrong, upper_wrong)

Coverage95_correct, Width95_correct, IS95_correct =
    interval_metrics(y_actual, lower_correct, upper_correct)

    comparison = DataFrame(

    Metric = [
        "MAE_median",
        "RMSE_median",
        "MAE_mean",
        "RMSE_mean",
        "mean_LPS",
        "CRPS",
        "Coverage95",
        "Width95",
        "IS95",
        "Removed trajectories"
    ],

    Incorrect = [
        d["MAE_median"],
        d["RMSE_median"],
        d["MAE_mean"],
        d["RMSE_mean"],
        d["mean_LPS"],
        mean(d["CRPS"]),
        Coverage95_wrong,
        Width95_wrong,
        IS95_wrong,
        d["nRemoved"]
    ],

    Correct = [
        MAE_median_correct,
        RMSE_median_correct,
        MAE_mean_correct,
        RMSE_mean_correct,
        mean(LPS_correct),
        mean(CRPS_correct),
        Coverage95_correct,
        Width95_correct,
        IS95_correct,
        nRemoved_correct
    ]

)

comparison.Difference =
    comparison.Correct .- comparison.Incorrect

comparison.Change_pct =
    100 .* comparison.Difference ./ comparison.Incorrect

show(comparison; allrows=true, allcols=true)

