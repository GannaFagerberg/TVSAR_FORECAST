using JLD2, Statistics

tv_dir = joinpath(results_dir, "SAR233")

eval_origins = 21:52
H = 168

AE_all = zeros(length(eval_origins), H)
LPS_all = zeros(length(eval_origins), H)

for (i, origin) in enumerate(eval_origins)

    file = joinpath(
        tv_dir,
        "origin_$(lpad(origin, 4, '0')).jld2"
    )

    f = JLD2.load(file)

    @assert f["nPredictiveTotal"] == 10000
    @assert f["nPredictiveSaved"] == 1000

    AE_all[i, :] = vec(f["AE_raw"])
    LPS_all[i, :] = vec(f["LPS"])

end

MAE_global  = mean(AE_all)
RMSE_global = sqrt(mean(AE_all.^2))
LPS_global  = mean(LPS_all)

@show MAE_global
@show RMSE_global
@show LPS_global

# Horizon-specific metrics
MAE_horizon  = vec(mean(AE_all; dims=1))
RMSE_horizon = vec(sqrt.(mean(AE_all.^2; dims=1)))
LPS_horizon  = vec(mean(LPS_all; dims=1))