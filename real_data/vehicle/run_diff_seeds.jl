using Random
using Serialization
using Statistics
using DataFrames
using CSV
using Plots

seeds = [100, 200, 300, 400, 500]

# Directory for results
save_dir = joinpath(
    "results",
    "stability_threshold_$(p_threshold)_relu_$(relu)"
)

mkpath(save_dir)

timing_results = DataFrame(
    seed = Int[],
    elapsed_seconds = Float64[],
    elapsed_minutes = Float64[],
    success = Bool[],
    error_message = String[]
)

for seed in seeds

    println("\n", "="^60)
    println("Running estimation with seed = ", seed)
    println("="^60)

    Random.seed!(seed)

    t_start = time()

    try
        SAR_res = GibbsSamplerTVSARMA_full(
            deepcopy(y_g),
            deepcopy(Y),
            deepcopy(priorSettings),
            deepcopy(modelSettings),
            deepcopy(algoSettings)
        )

        elapsed = time() - t_start

        # Save complete posterior results
        serialize(
            joinpath(save_dir, "SAR_res_seed_$(seed).jls"),
            (
                seed = seed,
                elapsed = elapsed,
                p_threshold = p_threshold,
                arma_threshold = TVSAR_FORECAST.ARMA_THRESHOLD[],
                ztrans = ztrans,
                clipped_partials = clipped_partials,
                straight_through = true,
                SAR_res = SAR_res
            )
        )

        push!(
            timing_results,
            (seed, elapsed, elapsed / 60, true, "")
        )

        println("Elapsed: ", elapsed / 60, " mins")

    catch err

        err isa InterruptException && rethrow()

        elapsed = time() - t_start

        push!(
            timing_results,
            (
                seed,
                elapsed,
                elapsed / 60,
                false,
                sprint(showerror, err)
            )
        )

        @error "Estimation failed" seed exception=(
            err, catch_backtrace()
        )
    end

    # Update timing results after every chain
    CSV.write(
        joinpath(save_dir, "timing_results.csv"),
        timing_results
    )
end

display(timing_results)

p_time = bar(
    string.(timing_results.seed),
    timing_results.elapsed_minutes;
    xlabel = "Random seed",
    ylabel = "Estimation time (minutes)",
    label = false,
    title = "Computational stability",
    color = :steelblue,
    framestyle = :box
)

display(p_time)

savefig(
    p_time,
    joinpath(save_dir, "estimation_times.pdf")
)

successful = timing_results[timing_results.success, :]

@show mean(successful.elapsed_minutes)
@show std(successful.elapsed_minutes)
@show minimum(successful.elapsed_minutes)
@show maximum(successful.elapsed_minutes)

results = Dict(
    seed => deserialize(
        joinpath(save_dir, "SAR_res_seed_$(seed).jls")
    )
    for seed in seeds
    if isfile(
        joinpath(save_dir, "SAR_res_seed_$(seed).jls")
    )
)

#results[100].SAR_res
#results[200].SAR_res

@show TVSAR_FORECAST.ARMA_THRESHOLD[]

@assert all(
    results[seed].arma_threshold ==
    TVSAR_FORECAST.ARMA_THRESHOLD[]
    for seed in available_seeds
)