using JLD2, DataFrames, Statistics, CSV, Plots

forecast_root = raw"C:\Users\Anna Fagerberg\Desktop\results\FORECASTS"

forecast_dirs = [
    "TV-SAR(2,3,3), DSP, g=1"      => joinpath(forecast_root, "dsp1"),
    "TV-SAR(2,3,3), DSP, g=168"    => joinpath(forecast_root, "dsp168"),
    "TV-SAR(2,3,3), Gaussian, g=1" => joinpath(forecast_root, "gaussian")
]

origins = collect(21:52)
H = 168

for (model, dir) in forecast_dirs
    @assert isdir(dir) "Directory not found: $dir"
    println(model, ": ", dir)
end

for (model, dir) in forecast_dirs

    files = [
        joinpath(root, f)
        for (root, dirs, filenames) in walkdir(dir)
        for f in filenames
        if endswith(lowercase(f), ".jld2")
    ]

    println("\n", model)
    println("Number of JLD2 files: ", length(files))
    println("First files:")

    foreach(println, first(sort(files), min(3, length(files))))

end

files_dsp1 = [
    joinpath(root, f)
    for (root, dirs, filenames) in walkdir(joinpath(forecast_root, "dsp1"))
    for f in filenames
    if endswith(lowercase(f), ".jld2")
]

file_example = first(sort(files_dsp1))

println(file_example)

jldopen(file_example, "r") do f
    foreach(println, keys(f))
end

### Check the AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1
using JLD2, Statistics, DataFrames, CSV, Plots

file_example = joinpath(
    forecast_root,
    "dsp1",
    "SAR233",
    "origin_0021.jld2"
)

d = load(file_example)

@show size(d["yPred"])
@show size(d["y_test_raw"])

@show d["nPredictiveTotal"]
@show d["nPredictiveSaved"]

@show extrema(d["yPred"])
@show extrema(d["y_test_raw"])

@show d["center_value"]
@show d["log_transform"]
@show d["scale_factor"]

@show d["medianPred_raw"][1:5]
@show d["medianPred_model"][1:5]

@show median(d["yPred"], dims=2)[1:5]

@show typeof(d["saved_trajectory_retained"])
@show size(d["saved_trajectory_retained"])

### Compute global POINT
using JLD2, DataFrames, Statistics, CSV, Plots, Printf

# ============================================================
# 1. SETTINGS
# ============================================================

origins = collect(21:52)
H = 168

all_pit = DataFrame(
    Model = String[],
    origin_id = Int[],
    horizon = Int[],
    PIT_unfiltered = Float64[],
    PIT_filtered = Float64[],
    N_unfiltered = Int[],
    N_filtered = Int[]
)

# ============================================================
# 2. COMPUTE PIT FOR ALL MODELS AND ORIGINS
# ============================================================

for (model, dir) in forecast_dirs

    for origin in origins

        filename = joinpath(
            dir,
            "SAR233",
            @sprintf("origin_%04d.jld2", origin)
        )

        @assert isfile(filename) "Missing file: $filename"

        jldopen(filename, "r") do f

            # Saved predictive trajectories
            Ypred = f["yPred"]

            # Realized observations
            y_raw = f["y_test_raw"]

            # Transformation settings
            center = f["center_value"]
            scale = f["scale_factor"]
            log_transform = f["log_transform"]

            # Transform observations to the model scale
            @assert scale == 1.0

            y_model = if log_transform
                log.(y_raw) .- center
            else
                y_raw .- center
            end

            # Identify retained trajectories
            retained = f["saved_trajectory_retained"]

            @assert size(Ypred, 1) == H
            @assert length(y_model) == H
            @assert length(retained) == size(Ypred, 2)
            @assert all(isfinite, Ypred)
            @assert all(isfinite, y_model)
            @assert any(retained)

            Ypred_filtered = Ypred[:, retained]

            # Empirical PIT: unfiltered predictive distribution
            pit_unfiltered = [
                mean(Ypred[h, :] .<= y_model[h])
                for h in 1:H
            ]

            # Empirical PIT: filtered predictive distribution
            pit_filtered = [
                mean(Ypred_filtered[h, :] .<= y_model[h])
                for h in 1:H
            ]

            append!(
                all_pit,
                DataFrame(
                    Model = fill(model, H),
                    origin_id = fill(origin, H),
                    horizon = collect(1:H),
                    PIT_unfiltered = pit_unfiltered,
                    PIT_filtered = pit_filtered,
                    N_unfiltered = fill(size(Ypred, 2), H),
                    N_filtered = fill(size(Ypred_filtered, 2), H)
                )
            )

        end

        println(model, ", origin = ", origin, ": completed")

    end

end

@assert nrow(all_pit) == 3 * length(origins) * H

# Save PIT values
CSV.write(
    joinpath(outdir, "PIT_all_models.csv"),
    all_pit
)

display(all_pit)

pit_summary = combine(
    groupby(all_pit, :Model),

    :PIT_unfiltered => length => :N,

    :PIT_unfiltered => mean => :Mean_PIT,
    :PIT_unfiltered => var => :Var_PIT,
    :PIT_unfiltered => median => :Median_PIT,

    :PIT_unfiltered =>
        (x -> mean(x .< 0.025)) => :Lower_tail,

    :PIT_unfiltered =>
        (x -> mean(x .> 0.975)) => :Upper_tail,

    :PIT_unfiltered =>
        (x -> mean(x .== 0)) => :Pct_zero,

    :PIT_unfiltered =>
        (x -> mean(x .== 1)) => :Pct_one
)

pit_summary.Pct_zero .*= 100
pit_summary.Pct_one .*= 100

display(pit_summary)