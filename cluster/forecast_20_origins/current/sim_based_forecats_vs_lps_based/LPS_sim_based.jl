using Random, Statistics, Printf, Plots

############################################################
# Monte Carlo experiment settings
############################################################

nRuns = 30                 # Number of independent forecasting runs
nPredPerIter = 1         # Predictive trajectories per posterior draw
base_seed = 1234
@assert nRuns >= 2

forecastHorizons = collect(1:length(x_test))
nH = length(forecastHorizons)
LPS_runs = zeros(nH, nRuns)
AE_runs = zeros(nH, nRuns)
elapsed = zeros(nRuns)
g_new = 1

nPerGroup_fit = nPerGroup
g_new         = 1

T      = length(y_g)
season = s1
forecastHorizons = collect(1:length(x_test))

statTrans    = ztrans

log_transform = true # if data transform

if algoSettings.scaling == :none
    scaling       = false
else
    scaling       = true
end

normalization = algoSettings.normalization
#local_S = false

T_all = length(x)
zₜall_orig = reverse!(x[T_all - p_max[1] + 1:T_all])
activeLags = activeLags_ar

############################################################
# Forecast Setup
############################################################

nPerGroup_fit = nPerGroup
g_new         = 1
statTrans    = ztrans

T      = length(y_g)
season = s1
forecastHorizons = collect(1:length(x_test))

log_transform = true # if data transform

if algoSettings.scaling == :none
    scaling       = false
else
    scaling       = true
end

normalization = algoSettings.normalization
#local_S = false

############################################################
# Initial Lag Vector for Forecasting
############################################################

T_all = length(x)
zₜall_orig = reverse!(x[T_all - p_max[1] + 1:T_all])
activeLags = activeLags_ar

############################################################
# Posterior State at Forecast Origin
############################################################

θₜpost = SAR_res[1][T, :, :]

############################################################
# State-Innovation Variance Parameters
############################################################

if scaling
    S_T = copy(SAR_res[10])
    if !algoSettings.normalization
        S_T .*= sqrt(nPerGroup_fit / g_new)
    end
else
 S_T = nothing
end

if algoSettings.state_var_type == :DSP
    Hₜpost = SAR_res[2][end, :, :] .-log(nPerGroup_fit) .+log(g_new)
    μpost = SAR_res[5] .-log(nPerGroup_fit) .+ log(g_new)
    ϕpost = SAR_res[4]
else
    # Hₜpost is VARIANCE here
    Hₜpost = (SAR_res[7] ./ nPerGroup_fit) .* g_new
    ϕpost = nothing
    μpost = nothing
end

############################################################
# Observation Variance at Forecast Origin
############################################################
σₑₜpost = SAR_res[3]

############################################################
# Optional Fourier Terms
############################################################

if use_fourier

    fourier_coeffs = SAR_res[11][:, 25, :]   # static

    # fourier_coeffs = SAR_res[12]
    # fourier_coeffs = SAR_res[8]

    F_future = build_future_fourier_matrix(
        forecastHorizons;
        period = 24 * 365,
        K      = div(size(fourier_coeffs, 1), 2),
        t_last = T_all
    )

    S_future = F_future * fourier_coeffs

    four_s = reshape(
        S_future,
        size(S_future, 1),
        1,
        size(S_future, 2)
    )

    plot_state(
        four_s;
        prefix   = "Errors",
        ylim     = (-0.9, 0.9),
        xlim     = (0, 336),
        true_phi = nothing
    )
end


############################################################
# Optional SV / SVDSP Posterior Parameters
############################################################

σ²ₙpost = nothing
ϕ̃post   = nothing
μ̃post   = nothing
h̃post   = nothing
σ̄²ₙpost = nothing


# ----------------------------------------------------------
# Standard stochastic volatility
# ----------------------------------------------------------

if algoSettings.obs_var_type == :SV

    μ̃post   = SAR_res[6][1, :] .-log(nPerGroup_fit) .+log(g_new)
    ϕ̃post   = SAR_res[7][1, :]
    σ̄²ₙpost = SAR_res[9][1, :]


# ----------------------------------------------------------
# DSP stochastic volatility
# ----------------------------------------------------------

elseif algoSettings.obs_var_type == :SVDSP

    μ̃post = SAR_res[6][1, :]
    ϕ̃post = SAR_res[7][1, :]

    # h̃post = expand_grouped_states(
    #     SAR44_res[8],
    #     l,
    #     T_all
    # )[T_all, 1:end]

    h̃post = SAR_res[8][T_all, 1:end]

    # plot(h̃post)

end



############################################################
# Independent forecast replications
############################################################

for r in 1:nRuns

    Random.seed!(base_seed + r)
    t_st = time()

    yPreds, LPS_est, AE = PredLocalMultiSAR_SV_gr(
        nPredPerIter, x_test, zₜall_orig, p1, season, statTrans,
        θₜpost, Hₜpost, ϕpost, σ²ₙpost, μpost, σₑₜpost,
        ϕ̃post, μ̃post, h̃post, σ̄²ₙpost, forecastHorizons;
        state_var_type = state_var_type,
        obs_var_type = obs_var_type,
        g_fc = g_new,
        INTERCEPT = INTERCEPT,
        H_freeze = false,
        STATE_fixed = false,
        use_fourier = false,
        intercept_dynamics = intercept_dynamics,
        startcol = startcol,
        p_threshold = p_threshold,
        scaling = scaling,
        S_T = nothing
    )

    LPS_runs[:, r] .= LPS_est
    AE_runs[:, r] .= AE
    elapsed[r] = time() - t_st

    @printf("Run %d | Seed %d | Mean LPS = %.8f | Time = %.2f sec\n",
        r, base_seed + r, mean(LPS_est), elapsed[r])
end

############################################################
# Monte Carlo standard error: across all horizons
############################################################

LPS_global_runs = vec(mean(LPS_runs; dims=1))

mean_LPS = mean(LPS_global_runs)
MCSE_LPS = std(LPS_global_runs)

# MCSE if reporting the average across independent runs
MCSE_average = MCSE_LPS / sqrt(nRuns)

println("\n========== GLOBAL LPS ==========")
println("LPS replications: ", LPS_global_runs)
@printf("Mean LPS:                %.8f\n", mean_LPS)
@printf("MCSE (single run):       %.8f\n", MCSE_LPS)
@printf("MCSE (averaged runs):    %.8f\n", MCSE_average)
@printf("Total time:              %.2f mins\n", sum(elapsed)/60)

previous_runs = [
    0.88333788641991,
    0.8836941323811665,
    0.8843562356143745
]

@show LPS_global_runs[1:3]
@show LPS_global_runs[1:3] .- previous_runs
@show std(LPS_global_runs[1:3])

MCSE_cumulative = [std(LPS_global_runs[1:r]) for r in 2:nRuns]

plot(
    2:nRuns, MCSE_cumulative;
    xlabel = "Number of replications",
    ylabel = "Estimated MCSE",
    linewidth = 2,
    legend = false,
    grid = false
)

hline!([MCSE_LPS]; linestyle = :dash, color = :black)

############################################################
# Monte Carlo standard error: horizon-specific
############################################################

mean_LPS_h = vec(mean(LPS_runs; dims=2))
MCSE_LPS_h = vec(std(LPS_runs; dims=2))
MCSE_average_h = MCSE_LPS_h ./ sqrt(nRuns)

############################################################
# Plot LPS across independent runs
############################################################

p1_mc = plot(
    forecastHorizons, LPS_runs;
    xlabel = "Forecast horizon",
    ylabel = "LPS",
     label = permutedims(["Run $r" for r in 1:nRuns]),
    linewidth = 1.5,
    grid = false
)

display(p1_mc)

############################################################
# Plot horizon-specific Monte Carlo standard errors
############################################################

p2_mc = plot(
    forecastHorizons, MCSE_LPS_h;
    xlabel = "Forecast horizon",
    ylabel = "Monte Carlo standard error",
    linewidth = 2,
    legend = false,
    grid = false
)

display(p2_mc)

############################################################
# Plot mean LPS with Monte Carlo uncertainty
############################################################

p3_mc = plot(
    forecastHorizons, mean_LPS_h;
    ribbon = 1.96 .* MCSE_LPS_h,
    xlabel = "Forecast horizon",
    ylabel = "LPS",
    label = "Mean LPS ± 1.96 MCSE",
    linewidth = 2,
    fillalpha = 0.2,
    grid = false
)

display(p3_mc)

#############

display(sort(LPS_global_runs))

@show minimum(LPS_global_runs)
@show maximum(LPS_global_runs)
@show median(LPS_global_runs)
@show quantile(LPS_global_runs, [0.05, 0.25, 0.75, 0.95])

histogram(
    LPS_global_runs;
    bins = 15,
    xlabel = "Mean LPS",
    ylabel = "Frequency",
    legend = false,
    grid = false
)