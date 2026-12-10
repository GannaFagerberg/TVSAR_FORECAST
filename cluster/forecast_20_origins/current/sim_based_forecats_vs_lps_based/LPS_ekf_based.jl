using Random, Statistics, Printf, Plots

############################################################
# Monte Carlo experiment settings — EKF
############################################################

nRuns_EKF = 30
nPredPerIter_EKF = 1
base_seed = 1234

@assert nRuns_EKF >= 2

nH = length(forecastHorizons)
LPS_runs_EKF = zeros(nH, nRuns_EKF)
AE_runs_EKF = zeros(nH, nRuns_EKF)
elapsed_EKF = zeros(nRuns_EKF)

############################################################
# Independent EKF forecast replications
############################################################

for r in 1:nRuns_EKF

    Random.seed!(base_seed + r)
    t_st = time()

    yPreds_EKF, LPS_EKF, AE_EKF = PredLocalMultiSAR_EKF_gr(
        nPredPerIter_EKF, x_test, zₜall_orig, p1, season, statTrans,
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
        δ_k = 0.0
    )

    @assert all(isfinite, LPS_EKF) "Non-finite LPS in EKF run $r"
    @assert all(isfinite, yPreds_EKF) "Non-finite forecasts in EKF run $r"

    LPS_runs_EKF[:, r] .= LPS_EKF
    AE_runs_EKF[:, r] .= AE_EKF
    elapsed_EKF[r] = time() - t_st

    @printf("EKF Run %d | Seed %d | Mean LPS = %.8f | Time = %.2f sec\n",
        r, base_seed + r, mean(LPS_EKF), elapsed_EKF[r])
end

############################################################
# Monte Carlo standard error: across all horizons
############################################################

LPS_global_runs_EKF = vec(mean(LPS_runs_EKF; dims=1))

mean_LPS_EKF = mean(LPS_global_runs_EKF)
MCSE_LPS_EKF = std(LPS_global_runs_EKF)
MCSE_average_EKF = MCSE_LPS_EKF / sqrt(nRuns_EKF)

println("\n========== GLOBAL LPS: EKF ==========")
println("LPS replications: ", LPS_global_runs_EKF)
@printf("Mean LPS:                %.8f\n", mean_LPS_EKF)
@printf("MCSE (single run):       %.8f\n", MCSE_LPS_EKF)
@printf("MCSE (averaged runs):    %.8f\n", MCSE_average_EKF)
@printf("Total time:              %.2f sec\n", sum(elapsed_EKF))
@printf("Mean time per run:       %.2f sec\n", mean(elapsed_EKF))

############ ANALYSIS

using DataFrames

summary_MC = DataFrame(
    Method = ["Simulation", "EKF"],
    NReplications = [nRuns, nRuns_EKF],
    NPredictions = [
        size(θₜpost, 2) * nPredPerIter,
        size(θₜpost, 2) * nPredPerIter_EKF
    ],
    Mean_LPS = [mean_LPS, mean_LPS_EKF],
    MCSE = [MCSE_LPS, MCSE_LPS_EKF],
    MCSE_Average = [MCSE_average, MCSE_average_EKF],
    Mean_Time_sec = [mean(elapsed), mean(elapsed_EKF)],
    Total_Time_sec = [sum(elapsed), sum(elapsed_EKF)]
)

display(summary_MC)

### Convergence

MCSE_cumulative_SIM = [
    std(LPS_global_runs[1:r]) for r in 2:nRuns
]

MCSE_cumulative_EKF = [
    std(LPS_global_runs_EKF[1:r]) for r in 2:nRuns_EKF
]

p_mc = plot(
    2:nRuns, MCSE_cumulative_SIM;
    label = "Simulation",
    xlabel = "Number of replications",
    ylabel = "Estimated MCSE",
    linewidth = 2,
    grid = false
)

plot!(p_mc,
    2:nRuns_EKF, MCSE_cumulative_EKF;
    label = "EKF",
    linewidth = 2
)

display(p_mc)

############################efficiency_SIM = MCSE_LPS^2 * mean(elapsed)


############################################################
# SAVE RESULTS — LPS COMPARISON
############################################################

using CSV, DataFrames, JLD2

output_dir = joinpath(
    homedir(), "Desktop", "results", "LPS_COMPARISON"
)

mkpath(output_dir)

# ============================================================
# 1. Main summary table
# ============================================================

CSV.write(
    joinpath(output_dir, "summary_MC.csv"),
    summary_MC
)

# ============================================================
# 2. Individual forecasting replications
# ============================================================

replications_MC = vcat(
    DataFrame(
        Method = "Simulation",
        Replication = 1:nRuns,
        Global_LPS = LPS_global_runs,
        Time_sec = elapsed
    ),
    DataFrame(
        Method = "EKF",
        Replication = 1:nRuns_EKF,
        Global_LPS = LPS_global_runs_EKF,
        Time_sec = elapsed_EKF
    )
)

CSV.write(
    joinpath(output_dir, "replications_MC.csv"),
    replications_MC
)

# ============================================================
# 3. Horizon-specific results and original arrays
# ============================================================

jldsave(
    joinpath(output_dir, "LPS_comparison_full.jld2");

    forecastHorizons = forecastHorizons,

    LPS_runs = LPS_runs,
    LPS_runs_EKF = LPS_runs_EKF,

    AE_runs = AE_runs,
    AE_runs_EKF = AE_runs_EKF,

    LPS_global_runs = LPS_global_runs,
    LPS_global_runs_EKF = LPS_global_runs_EKF,

    elapsed = elapsed,
    elapsed_EKF = elapsed_EKF,

    nRuns = nRuns,
    nRuns_EKF = nRuns_EKF,

    nPredPerIter = nPredPerIter,
    nPredPerIter_EKF = nPredPerIter_EKF,

    summary_MC = summary_MC
)

# ============================================================
# 4. MCSE convergence
# ============================================================

convergence_MC = vcat(
    DataFrame(
        Method = "Simulation",
        NReplications = 2:nRuns,
        MCSE = MCSE_cumulative_SIM
    ),
    DataFrame(
        Method = "EKF",
        NReplications = 2:nRuns_EKF,
        MCSE = MCSE_cumulative_EKF
    )
)

CSV.write(
    joinpath(output_dir, "MCSE_convergence.csv"),
    convergence_MC
)

savefig(p_mc, joinpath(output_dir, "MCSE_convergence.pdf"))
savefig(p_mc, joinpath(output_dir, "MCSE_convergence.png"))

# ============================================================
# 5. Computational efficiency
# ============================================================

efficiency_SIM = MCSE_LPS^2 * mean(elapsed)
efficiency_EKF = MCSE_LPS_EKF^2 * mean(elapsed_EKF)

efficiency_MC = DataFrame(
    Method = ["Simulation", "EKF"],
    MCSE = [MCSE_LPS, MCSE_LPS_EKF],
    Mean_Time_sec = [mean(elapsed), mean(elapsed_EKF)],
    Variance_Time = [efficiency_SIM, efficiency_EKF],
    Relative_Inefficiency = [
        1.0,
        efficiency_EKF / efficiency_SIM
    ]
)

CSV.write(
    joinpath(output_dir, "computational_efficiency.csv"),
    efficiency_MC
)

display(efficiency_MC)

println("\nAll results saved to: ", output_dir)