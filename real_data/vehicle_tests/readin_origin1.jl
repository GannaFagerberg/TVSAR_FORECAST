using JLD2
using Statistics

path = joinpath(homedir(), "Desktop", "origin_0001.jld2")

d = JLD2.load(path)

sort(collect(keys(d)))

@show d["schema_version"]
@show d["model"]
@show d["train_start"]
@show d["train_end"]

@show size(d["theta_post"])
@show size(d["sigma_e_post"])
@show size(d["h_post"])
@show size(d["h_sv_post"])

θₜpost = d["theta_post"]
Hₜpost = d["h_post"]

ϕpost = d["phi_post"]
μpost = d["mu_post"]

ϕ̃post = d["phi_sv_post"]
μ̃post = d["mu_sv_post"]
h̃post = d["h_sv_post"]

σₑ_history = d["sigma_e_post"]

nPosterior = size(θₜpost, 2)

# Incorrect initialization used previously
σₑ_wrong = σₑ_history[1:nPosterior]

# Correct initialization
σₑₜpost = σₑ_history[end, :]

# Terminal log observation variance
hstar_T = 2 .* log.(σₑₜpost)

### Compare

using Statistics

probs = [0.01, 0.025, 0.05, 0.5, 0.95, 0.975, 0.99]

@show quantile(σₑ_wrong, probs)
@show quantile(σₑₜpost, probs)

@show extrema(σₑ_wrong)
@show extrema(σₑₜpost)

@show mean(σₑ_wrong)
@show mean(σₑₜpost)

@show cor(σₑ_wrong, σₑₜpost)


### Rerun the TVSAR_FORECAST

using Random
using Statistics
using TVSAR_FORECAST

nPredPerIter = d["nPredPerIter"]

y_test = d["y_test"]
zₜall_orig = d["lag_history"]

p1 = d["p"]
season = d["season"]
statTrans = d["ztrans"]

forecastHorizons = d["forecastHorizons"]

σ²ₙpost = nothing
σ̄²ₙpost = nothing

Random.seed!(d["forecast_seed"])

yPred_correct, LPS_correct, AE_correct =
    PredLocalMultiSAR_SV_gr(
        nPredPerIter,
        y_test,
        zₜall_orig,
        p1,
        season,
        statTrans,
        θₜpost,
        Hₜpost,
        ϕpost,
        σ²ₙpost,
        μpost,
        σₑₜpost,
        ϕ̃post,
        μ̃post,
        h̃post,
        σ̄²ₙpost,
        forecastHorizons;
        state_var_type = :DSP,
        obs_var_type = :SVDSP,
        g_fc = d["g_forecast"],
        INTERCEPT = true,
        
        H_freeze         = true,
        STATE_fixed      = true,
        SV_freeze        = true,
        INTERCEPT_freeze = true,
        
        use_fourier = false,
        intercept_dynamics = :rw,
        startcol = 2,
        p_threshold = d["p_threshold"],
        scaling = false
    )

    @show size(yPred_correct)

@show d["mean_LPS"]
@show mean(LPS_correct)

@show mean(LPS_correct) - d["mean_LPS"]

@show d["max_abs_predictive_draw"]
@show maximum(abs, yPred_correct)

@show extrema(yPred_correct)
@show all(isfinite, yPred_correct)


center = d["center_value"]

valid_correct = vec(
    all(yPred_correct .+ center .<= log(1e6), dims=1)
)

nRemoved_correct = count(!, valid_correct)

@show d["nRemoved"]
@show nRemoved_correct


using Plots

plot(
    forecastHorizons,
    d["LPS"];
    label = "Incorrect initialization",
    linewidth = 2
)

plot!(
    forecastHorizons,
    LPS_correct;
    label = "Correct initialization",
    linewidth = 2,
    xlabel = "Forecast horizon",
    ylabel = "Log predictive score",
    title = "TV-SAR(1,3): Origin 1"
)