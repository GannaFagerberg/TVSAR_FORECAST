#!/usr/bin/env julia
# US monthly vehicle miles travelled: rolling out-of-sample evaluation of one preselected SAR order.
# One job = one forecast origin; estimate once and forecast.
# Run with julia --project=/path/to/TVSAR_FORECAST forecast_vehicle_evaluation_SVDSP.jl 1
# Collect with julia --project=... forecast_vehicle_evaluation_SVDSP.jl collect
using TVSAR_FORECAST, CSV, DataFrames, Dates, Statistics, Random, LinearAlgebra, PDMats, JLD2
BLAS.set_num_threads(1)

# Save complete posterior inputs for later forecast-only sensitivity runs.
const SAVE_HISTORY = get(
    ENV, "TVSAR_SAVE_HISTORY", "false"
) == "true"

const train_length = 505

const forecastHorizons = collect(1:24)
const maxHorizon = maximum(forecastHorizons)

const selection_origins = collect(
    Date(2012,2,1):Month(1):Date(2016,1,1)
)

const evaluation_origins = collect(
    Date(2018,1,1):Month(1):Date(2024,10,1)
)

@assert length(selection_origins) == 48
@assert length(evaluation_origins) == 82

@assert last(selection_origins) + Month(maxHorizon-1) < first(evaluation_origins)
@assert last(evaluation_origins) + Month(maxHorizon-1) == Date(2026,9,1)

# ------------------------------------------------------------
# Selected model
# ------------------------------------------------------------

# Supply the winning order explicitly; no default model is selected.
const selected_name = get(ENV, "TVSAR_SELECTED_MODEL", "")
@assert occursin(r"^SAR[1-4][1-4]$", selected_name) "Set TVSAR_SELECTED_MODEL to the winning SAR order (e.g. SAR23)."
const selected_p = parse(Int, selected_name[4:4])
const selected_P = parse(Int, selected_name[5:5])
const models = [(name=selected_name, p=[selected_p,selected_P], season=[1,12])]
const jobs = [(model_id=1, origin_id=o) for o in eachindex(evaluation_origins)]
@assert length(jobs) == 82

# ------------------------------------------------------------
# MCMC settings
# ------------------------------------------------------------

const RUN_SIZE = get(
    ENV,
    "TVSAR_RUN_SIZE",
    haskey(ENV,"SLURM_JOB_ID") ? "full" : "mini"
)

@assert RUN_SIZE in ("mini","full")

const nBurn = RUN_SIZE == "full" ? 3000 : 50
const nIter = RUN_SIZE == "full" ? 10000 : 50
const thinFactor = RUN_SIZE == "full" ? 10 : 1
const nPredPerIter = 10

# ------------------------------------------------------------
# Model settings
# ------------------------------------------------------------

const nPerGroup = 1
const g_forecast = 1

const INTERCEPT = true
const intercept_dynamics = :rw

const SAR_conditional = false
const obs_var_type = :SVDSP  # :SV, :SVDSP, :static
const state_var_type = :DSP  # :DSP, :static
@assert obs_var_type == :SVDSP && state_var_type == :DSP "This script uses the SVDSP/DSP posterior interface."

const relu = true
const ztrans = relu ? "partials" : "monahan"
const clipped_partials = relu
const p_threshold = relu ? 0.99 : 1000.0
if relu
    TVSAR_FORECAST.ARMA_THRESHOLD[] = p_threshold
end


const iterated = false
const num_iters = 1
const kf_method = :iekf

const base_seed = 1251222

# ------------------------------------------------------------
# File locations
# ------------------------------------------------------------

const default_data_file = Sys.iswindows() ?
    raw"C:\Users\Anna Fagerberg\Desktop\PROJECTS IN JULIA\DATA\US_vehicle_VMT.csv" :
    joinpath(homedir(),"US_vehicle_VMT.csv")

const data_file = get(
    ENV,"TVSAR_DATA_FILE",default_data_file
)

const results_dir = joinpath(
    get(
        ENV,
        "TVSAR_EVALUATION_RESULTS_DIR",
        joinpath(homedir(),"TVSAR_VEHICLE_EVALUATION_SVDSP")
    ),
    RUN_SIZE, selected_name
)

result_file(model,o) = joinpath(
    results_dir,
    "origin_$(lpad(string(o),4,'0')).jld2"
)

function fit_one_SAR(
    x, model;
    nPerGroup,
    nBurn,
    nIter,
    INTERCEPT,
    intercept_dynamics,
    SAR_conditional,
    obs_var_type,
    state_var_type,
    ztrans,
    clipped_partials,
    p_threshold,
    iterated,
    num_iters,
    kf_method,
    seed
)
    ########################################################
    # Model structure
    ########################################################

    model_type = :SAR
    season = model.season
    s1 = season
    s2 = season
    p1 = copy(model.p)
    p2 = copy(model.p)
    pFit = sum(p1)
    p_max = [sum(p1 .* s1),sum(p2 .* s2)]
    nLags = pFit + (INTERCEPT ? (intercept_dynamics == :ll ? 2 : 1) : 0)

    ########################################################
    # Initial observation variance
    ########################################################
    # Common initialization across candidates; training data only.
    # First differences of monthly log observations, first 200 months.
    # This initializes sigma_e; the observation variance prior is unchanged.
    σ0_obs = max(std(diff(x[1:200])), 1e-6)

    ########################################################
    # SAR regressors
    ########################################################

    @assert !SAR_conditional
    init_y = fill(mean(x[1:50]), p_max[1])
    obs = vcat(init_y, x)


    activeLags_ar =FindActiveLagsMultiSAR(p1,s1)
    activeLags_ma =activeLags_ar
    Y, Z, T =SetupARReg_active(obs,activeLags_ar)

    @assert length(Y) == length(x)
    @assert length(Y) % nPerGroup == 0

    ########################################################
    # Static variance prior
    ########################################################

    alpha_sigma = 0.001
    beta_sigma  = 0.001
    alpha_sigma_hat =alpha_sigma +T / 2

    ########################################################
    # Grouping
    ########################################################

    y_g =group_vector(Y,nPerGroup)
    Cargs =[Z[t, :] for t in 1:T]
    Cargs_g =group_vector_view(Cargs, nPerGroup)

    cache_ar =
        build_sarma_cache(
            p1,
            s1,
            activeLags_ar
        )


    cache_ma =
        build_sarma_cache(
            p2,
            s2,
            activeLags_ma
        )


    ########################################################
    # Initial state prior
    ########################################################

    var_mat =fill(0.3^2,nLags)

    if INTERCEPT

        var_mat[1] =1.0^2
        if intercept_dynamics == :ll
            var_mat[2] =0.005^2
        end
    end


    Σ₀ =PDMat(Diagonal(var_mat))
    μ₀ =zeros(nLags)

    ########################################################
    # Prior settings
    ########################################################

    priorSettings = (

        # State evolution
        ϕ₀ = 0.5,
        κ₀ = 0.3,

        m₀ =-15.0 +log(nPerGroup),

        σ₀ = 3.0,

        ν₀ = 3.0,
        ψ₀ = 1.0,

        μ₀ = μ₀,
        Σ₀ = Σ₀,

        # Observation noise
        σₑ =fill(σ0_obs,T),

        alpha_sigma =alpha_sigma,

        beta_sigma =beta_sigma,

        alpha_sigma_hat =alpha_sigma_hat,

        # UKF / IEKF
        α_ukf = 1e-3,
        β_ukf = 2.0,
        κ_ukf = 0,
        x_mean = nothing,
        sd=nothing
    )


    ########################################################
    # Algorithm settings
    ########################################################

    algoSettings = (

        nBurn =nBurn,

        # Total sampler iterations
        nIter =nIter +nBurn,
        INTERCEPT =INTERCEPT,
        resid_label =iterated,
        method_label =kf_method,
        model_type =model_type,
        SAR_conditional =SAR_conditional,
        obs_var_type =obs_var_type,
        state_var_type =state_var_type,
        ma_regressor_type =:median_freeze,
        clipped_partials =clipped_partials,
        p_threshold =p_threshold,
        presample_AR =:recursive,
        presample_MA =:simple,
        thin_factor = thinFactor
    )


    ########################################################
    # Model settings
    ########################################################

    modelSettings = (

        nPerGroup =nPerGroup,
        s1 = s1,
        p1 = p1,
        s2 = s2,
        p2 = p2,
        p_max =p_max,
        nLags =nLags,
        iterations =num_iters,
        Cargs =Cargs_g,
        Z =Z,
        activeLags_ma =activeLags_ma,
        activeLags_ar =activeLags_ar,
        cache_ma =cache_ma,
        cache_ar =cache_ar,
        ztrans =ztrans,
        updateσₙ =false,
        nMixComp =10,
        α =0.5,
        β = 0.5,

        # SV settings
        ϕ̄₀ = 0.5,
        κ̄₀ = 0.3,

        m̄₀ = -15,
        σ̄₀ = 3,

        ν̄₀ = 3,
        ψ̄₀ = 1.0,

        ϕ̄ = 0.5,
        μ̄ = -15.0,
        σ̄²ₙ = 1.0,

        intercept_dynamics =intercept_dynamics,
        T_use =2 * p_max[2]
    )


    ########################################################
    # Gibbs
    ########################################################

    Random.seed!(seed)

    SAR_res = nothing


    elapsed =
        @elapsed begin

            SAR_res =
                GibbsSamplerTVSARMA_full(
                    y_g,
                    Y,
                    priorSettings,
                    modelSettings,
                    algoSettings
                )

        end


    return (; SAR_res, p_max, nLags, elapsed)

end



# Validate each evaluation result.
function validate_result(d, model, o)
    date = evaluation_origins[o]
    @assert d["schema_version"] == 5
    @assert d["experiment"] == "evaluation" && d["variant"] == "full_dynamic"
    @assert d["obs_var_type"] == string(obs_var_type)
    @assert d["state_var_type"] == string(state_var_type)
    @assert d["INTERCEPT"] == INTERCEPT
    @assert d["model"] == model.name && d["origin_id"] == o && d["origin"] == date
    @assert d["p"] == model.p && d["season"] == model.season
    @assert d["forecastHorizons"] == forecastHorizons && d["run_size"] == RUN_SIZE
    @assert d["train_length"] == train_length
    @assert d["train_start"] == date - Month(train_length)
    @assert d["train_end"] == date - Month(1)
    @assert d["forecast_end"] == date + Month(maxHorizon-1)
    @assert d["nBurn"] == nBurn && d["nIter"] == nIter && d["thinFactor"] == thinFactor
    @assert d["nPosterior"] == cld(nIter, thinFactor)
    @assert d["nPredPerIter"] == nPredPerIter
    @assert d["nPredictive"] == d["nPosterior"] * nPredPerIter
    @assert d["nPerGroup"] == nPerGroup && d["g_forecast"] == g_forecast
    @assert d["p_threshold"] == p_threshold && d["ztrans"] == ztrans
    l = vec(d["LPS"])
    @assert length(l) == maxHorizon && all(isfinite, l)
    @assert isapprox(d["mean_LPS"], mean(l))
    for key in ("elapsed_gibbs", "elapsed_fit", "elapsed_forecast", "elapsed_total")
        @assert isfinite(d[key]) && d[key] >= 0
    end
    for key in ("y_test_raw", "y_median", "y_mean")
        @assert length(d[key]) == maxHorizon && all(isfinite, d[key])
    end
    @assert 0 < d["nRetained"] <= d["nPredictive"]
    @assert d["nRemoved"] == d["nPredictive"] - d["nRetained"]
    if haskey(d, "removed_pct")
        @assert isapprox(d["removed_pct"], 100 * d["nRemoved"] / d["nPredictive"])
    end
    for (suffix, pred) in (("median", d["y_median"]), ("mean", d["y_mean"]))
        err = d["y_test_raw"] .- pred
        @assert isapprox(d["MAE_" * suffix], mean(abs.(err)))
        @assert isapprox(d["MSE_" * suffix], mean(abs2, err))
        @assert isapprox(d["RMSE_" * suffix], sqrt(mean(abs2, err)))
    end
    for key in ("CRPS", "q025", "q050", "q100", "q900", "q950", "q975")
        @assert length(d[key]) == maxHorizon && all(isfinite,d[key])
    end
    @assert d["timestamp_test"] == collect(date:Month(1):date+Month(maxHorizon-1))
    return l
end

# Pooled metrics, not averages of origin-specific RMSEs.
function metric_row(df)
    em = df.actual .- df.predictive_median
    ea = df.actual .- df.predictive_mean
    result = (N=nrow(df), mean_LPS=mean(df.LPS), CRPS=mean(df.CRPS),
              MAE_median=mean(abs.(em)), MSE_median=mean(abs2,em), RMSE_median=sqrt(mean(abs2,em)),
              MAE_mean=mean(abs.(ea)), MSE_mean=mean(abs2,ea), RMSE_mean=sqrt(mean(abs2,ea)))
    for (level, lo, hi) in ((80,:q100,:q900),(90,:q050,:q950),(95,:q025,:q975))
        l=df[!,lo]; u=df[!,hi]; y=df.actual; alpha=1-level/100
        coverage=mean((l .<= y) .& (y .<= u))
        width=mean(u.-l)
        score=mean(u.-l .+ (2/alpha).*(max.(l.-y,0).+max.(y.-u,0)))
        result=merge(result,NamedTuple{(Symbol("Coverage",string(level)),Symbol("Width",string(level)),Symbol("IS",string(level)))}((coverage,width,score)))
    end
    return result
end

function collect_results()
    model=only(models)
    rows=NamedTuple[]; times=NamedTuple[]; problems=String[]
    for (o,date) in enumerate(evaluation_origins)
        path=result_file(model.name,o)
        try
            d=JLD2.load(path)
            l=validate_result(d,model,o)
            push!(times,(origin_id=o,origin=date,nPredictive=d["nPredictive"],nRetained=d["nRetained"],nRemoved=d["nRemoved"],
                removed_pct=100*d["nRemoved"]/d["nPredictive"],
                elapsed_fit=d["elapsed_fit"],elapsed_gibbs=d["elapsed_gibbs"],elapsed_forecast=d["elapsed_forecast"],elapsed_total=d["elapsed_total"]))
            for h in forecastHorizons
                target=d["timestamp_test"][h]
                period=target < Date(2020,3,1) ? "Pre-COVID" : target < Date(2022,1,1) ? "COVID" : "Post-COVID"
                push!(rows,(model=model.name,origin_id=o,origin=date,horizon=h,target=target,period=period,
                    actual=d["y_test_raw"][h],predictive_median=d["y_median"][h],predictive_mean=d["y_mean"][h],LPS=l[h],CRPS=d["CRPS"][h],
                    q025=d["q025"][h],q050=d["q050"][h],q100=d["q100"][h],q900=d["q900"][h],q950=d["q950"][h],q975=d["q975"][h]))
            end
        catch err
            push!(problems,"$path: $(sprint(showerror,err))")
        end
    end
    mkpath(results_dir)
    report=joinpath(results_dir,"validation_errors.txt")
    if !isempty(problems)
        write(report,join(problems,"\n"))
        error("Incomplete/invalid evaluation: $(length(problems)) files. No new summary published.")
    end
    points=DataFrame(rows); timings=DataFrame(times)
    @assert nrow(points)==82*24 && nrow(timings)==82
    total_draws = sum(timings.nPredictive)
    retained_draws = sum(timings.nRetained)
    removed_draws = sum(timings.nRemoved)
    removed_pct = 100 * removed_draws / total_draws
    origins_with_removals = count(>(0), timings.nRemoved)
    @assert total_draws == retained_draws + removed_draws
    filter_global = DataFrame([(model=model.name, variant="full_dynamic", g_forecast=g_forecast,
        n_origins=nrow(timings), total_draws=total_draws, retained_draws=retained_draws,
        removed_draws=removed_draws, removed_pct=removed_pct, origins_with_removals=origins_with_removals)])
    summary=DataFrame([merge((model=model.name,variant="full_dynamic",n_origins=82),metric_row(points),
        (nRemoved=removed_draws,nRetained=retained_draws,nPredictive=total_draws,
        removed_pct=removed_pct,origins_with_removals=origins_with_removals,
        fit_seconds_total=sum(timings.elapsed_fit),forecast_seconds_total=sum(timings.elapsed_forecast)))])
    by_horizon=DataFrame([merge((horizon=first(g.horizon),),metric_row(g)) for g in groupby(points,:horizon)])
    by_period=DataFrame([merge((period=first(g.period),),metric_row(g)) for g in groupby(points,:period)])
    by_origin=DataFrame([merge((origin_id=first(g.origin_id),origin=first(g.origin)),metric_row(g)) for g in groupby(points,:origin_id)])
    isfile(report) && rm(report)
    for (name,table) in (("evaluation_summary.csv",summary),("evaluation_forecasts.csv",points),("evaluation_timings.csv",timings),
        ("evaluation_by_horizon.csv",by_horizon),("evaluation_by_period.csv",by_period),("evaluation_by_origin.csv",by_origin),("filter_global.csv",filter_global))
        path=joinpath(results_dir,name)
        CSV.write(path*".tmp",table); mv(path*".tmp",path;force=true)
    end
    println(summary)
    println("\nGLOBAL TRAJECTORY FILTERING")
    println(filter_global)
end

function main()
    if ARGS == ["collect"]
        collect_results(); return
    end
    df = CSV.read(data_file,DataFrame)
    # Accept raw FRED CSV or the DATE/passengers format used in local scripts.
    date_col = :DATE in propertynames(df) ? :DATE : :observation_date
    value_col = :TRFVOLUSM227NFWA in propertynames(df) ? :TRFVOLUSM227NFWA : :passengers
    dates = Date.(df[!,date_col])
    data = Float64.(df[!,value_col])
    @assert dates == collect(Date(1970,1,1):Month(1):Date(2026,9,1)) "Expected complete monthly snapshot Jan 1970–Sep 2026"
    @assert all(v -> isfinite(v) && v > 0,data)
    ids = if haskey(ENV,"SLURM_ARRAY_TASK_ID")
        [parse(Int,get(ENV,"TVSAR_GLOBAL_TASK_ID",ENV["SLURM_ARRAY_TASK_ID"]))]
    elseif !isempty(ARGS)
        [parse(Int,only(ARGS))]
    elseif RUN_SIZE == "mini"
        [1]
    else
        error("Supply a job ID or submit a SLURM array (1:$(length(jobs))).")
    end
    for id in ids
        @assert 1 <= id <= length(jobs) "Invalid job ID"
        job=jobs[id]; model=models[job.model_id]; o=job.origin_id
        origin=evaluation_origins[o]
        total_start = time_ns()
        k=only(findall(==(origin),dates))
        train = data[k-train_length:k-1]
        test = data[k:k+maxHorizon-1]
        center=median(log.(train[1:30]))
        x=log.(train).-center; y_test=log.(test).-center
        fit_seed=base_seed+2_000_000+10_000*((selected_p-1)*4+selected_P)+o
        forecast_seed=base_seed+3_000_000+10_000*((selected_p-1)*4+selected_P)+o
        local fit
        elapsed_fit = @elapsed fit=fit_one_SAR(x,model; nPerGroup,nBurn,nIter,INTERCEPT,intercept_dynamics,
            SAR_conditional,obs_var_type,state_var_type,ztrans,clipped_partials,p_threshold,
            iterated,num_iters,kf_method,seed=fit_seed)
        r=fit.SAR_res
        keep=axes(r[1],3)
        @assert length(keep)==cld(nIter,thinFactor) "Unexpected number of internally thinned posterior draws"
        @assert size(r[1]) == (train_length ÷ nPerGroup, fit.nLags, length(keep))
        @assert size(r[2]) == size(r[1])
        @assert size(r[4]) == size(r[5]) == (fit.nLags,length(keep))
        theta_post = Array(r[1][end,:,keep])
        h_post = Array(r[2][end,:,keep])
        phi_post = Array(r[4][:,keep])
        mu_post = Array(r[5][:,keep])
        # SVDSP observation-volatility posterior: same layout as local vehicle code.
        # Preserve the full sigma object expected by the prediction interface.
        sigma_e_post = r[3]
        @assert size(r[6],2) == length(keep)
        @assert size(r[7],2) == length(keep)
        @assert size(r[8]) == (train_length, length(keep))
        mu_sv_post = Array(r[6][1,keep])
        phi_sv_post = Array(r[7][1,keep])
        h_sv_post = Array(r[8][end,keep])
        @assert all(isfinite,theta_post) && all(isfinite,h_post) && all(isfinite,phi_post) && all(isfinite,mu_post)
        @assert all(isfinite,mu_sv_post) && all(isfinite,phi_sv_post) && all(isfinite,h_sv_post)
        @assert all(v -> isfinite(v) && v > 0,sigma_e_post)
        elapsed_gibbs = fit.elapsed
        pmax = fit.p_max[1]

        #if RUN_SIZE == "mini"
            #@show typeof(r)
            #@assert r !== nothing
            #@show size(r[1])
            #@show size(r[2])
        #end

        # Release historical posterior arrays in full mode
        # Save predictive trajectories for diagnostics

        # Release historical posterior arrays when not needed
        if RUN_SIZE == "full" && !SAVE_HISTORY
            r = nothing
            fit = nothing
        end

        lag_history=reverse(x[end-pmax+1:end])
        Random.seed!(forecast_seed)
        local yPred, LPS
        elapsed_forecast=@elapsed begin
            yPred,LPS,_=PredLocalMultiSAR_SV_gr(nPredPerIter,y_test,lag_history,model.p,model.season,ztrans,
                theta_post,h_post,phi_post,nothing,mu_post,sigma_e_post,
                phi_sv_post,mu_sv_post,h_sv_post,nothing,forecastHorizons;
                state_var_type,obs_var_type,g_fc=g_forecast,INTERCEPT,H_freeze=false,STATE_fixed=false,
                use_fourier=false,intercept_dynamics,startcol=2,p_threshold)
        end
        @assert length(LPS) == maxHorizon && all(isfinite, LPS)
        @assert all(isfinite, yPred)
        @assert size(yPred) == (maxHorizon,length(keep)*nPredPerIter)
        mean_LPS = mean(LPS)

        # Original-scale point forecasts; retain the existing unfiltered LPS.
        # Reject entire trajectories exceeding the original-scale guard.
        valid = vec(all(yPred .+ center .<= log(1e6), dims=1))
        nRetained = count(valid)
        nRemoved = length(valid) - nRetained
        removed_pct = 100 * nRemoved / length(valid)
        @assert nRetained > 0 "No predictive trajectories retained"
        yPred_raw = exp.(yPred[:, valid] .+ center)
        y_median = vec(median(yPred_raw, dims=2))
        y_mean = vec(mean(yPred_raw, dims=2))
        err_median = test .- y_median
        err_mean = test .- y_mean
        MAE_median = mean(abs.(err_median))
        MSE_median = mean(abs2, err_median)
        RMSE_median = sqrt(MSE_median)
        MAE_mean = mean(abs.(err_mean))
        MSE_mean = mean(abs2, err_mean)
        RMSE_mean = sqrt(MSE_mean)
        # Empirical CRPS and central prediction intervals on original scale.
        CRPS = Float64[]
        q = Dict{Int,Vector{Float64}}(k => Float64[] for k in (25,50,100,900,950,975))
        for h in forecastHorizons
            draws = sort!(collect(view(yPred_raw,h,:)))
            n = length(draws)
            push!(CRPS, mean(abs.(draws .- test[h])) - sum((2*i-n-1)*draws[i] for i in 1:n)/n^2)
            for k in keys(q)
                push!(q[k], quantile(draws,k/1000))
            end
        end
        elapsed_total = (time_ns()-total_start)/1e9

        path = result_file(model.name, o)
        mkpath(dirname(path))

        JLD2.jldopen(path * ".tmp", "w") do f
            for (key, value) in pairs((
                schema_version = 5,
                experiment = "evaluation",
                variant = "full_dynamic",
                obs_var_type = string(obs_var_type),
                state_var_type = string(state_var_type),
                INTERCEPT = INTERCEPT,
                model = model.name,
                p = model.p,
                season = model.season,
                origin_id = o,
                origin = origin,

                train_start = dates[k-train_length],
                train_end = dates[k-1],
                forecast_end = dates[k+maxHorizon-1],
                train_length = train_length,

                forecastHorizons = forecastHorizons,
                LPS = vec(LPS),
                mean_LPS = mean_LPS,
                CRPS = CRPS,
                q025 = q[25], q050 = q[50], q100 = q[100],
                q900 = q[900], q950 = q[950], q975 = q[975],
                MAE_median = MAE_median,
                MSE_median = MSE_median,
                RMSE_median = RMSE_median,
                MAE_mean = MAE_mean,
                MSE_mean = MSE_mean,
                RMSE_mean = RMSE_mean,
                nRetained = nRetained,
                nRemoved = nRemoved,
                removed_pct = removed_pct,
                y_median = y_median,
                y_mean = y_mean,
                y_test_raw = test,
                timestamp_test = dates[k:k+maxHorizon-1],
                center_value = center,

                fit_seed = fit_seed,
                forecast_seed = forecast_seed,
                elapsed_gibbs = elapsed_gibbs,
                elapsed_fit = elapsed_fit,
                elapsed_total = elapsed_total,
                elapsed_forecast = elapsed_forecast,

                run_size = RUN_SIZE,
                nBurn = nBurn,
                nIter = nIter,
                thinFactor = thinFactor,
                nPosterior = length(keep),
                nPredPerIter = nPredPerIter,
                nPredictive = size(yPred,2),
                p_threshold = p_threshold,
                ztrans = ztrans,

                nPerGroup = nPerGroup,
                g_forecast = g_forecast,

                prior_m0 = -15.0,
                prior_sigma0 = 3.0,
                prior_phi0 = 0.5,
                prior_kappa0 = 0.3,
                prior_nu0 = 3.0,
                prior_psi0 = 1.0,

                sv_prior_m0 = -15.0,
                sv_prior_sigma0 = 3.0,
                sv_prior_phi0 = 0.5,
                sv_prior_kappa0 = 0.3,
                sv_prior_nu0 = 3.0,
                sv_prior_psi0 = 1.0,
                alpha_sigma = 0.001,
                beta_sigma = 0.001,

                max_abs_predictive_draw = maximum(abs, yPred)
            ))
                f[string(key)] = value
            end

            # Forecast-only reuse: all inputs required by the existing predictor.
            f["theta_post"] = theta_post
            f["h_post"] = h_post
            f["phi_post"] = phi_post
            f["mu_post"] = mu_post
            f["sigma_e_post"] = sigma_e_post
            f["phi_sv_post"] = phi_sv_post
            f["mu_sv_post"] = mu_sv_post
            f["h_sv_post"] = h_sv_post
            f["lag_history"] = lag_history
            f["y_test"] = y_test

             # Full-run predictive diagnostics
          # Historical posterior trajectories
            if RUN_SIZE == "full" && SAVE_HISTORY
                f["theta_history"] = Array(r[1][:, :, keep])
                f["h_history"] = Array(r[2][:, :, keep])
                f["sigma_e_history"] = Array(r[3])

                # Stochastic volatility parameters
                f["mu_sv_history"] = Array(r[6])
                f["phi_sv_history"] = Array(r[7])
                f["h_sv_history"] = Array(r[8])

                # Training observations
                f["x_train"] = x
                f["y_train_raw"] = train
                f["timestamp_train"] = dates[k-train_length:k-1]
            end


             # Mini-run diagnostics
            if RUN_SIZE == "mini"

                # Historical posterior trajectories
                f["theta_history"] = Array(r[1][:, :, keep])
                f["h_history"] = Array(r[2][:, :, keep])
                f["sigma_e_history"] = Array(r[3])

                # Training observations
                f["x_train"] = x
                f["timestamp_train"] = dates[k-train_length:k-1]

                # Predictive trajectories
                f["yPred"] = yPred

                # Actual test observations
                # Original-scale observations and dates saved above for every run.

            end
        end

        mv(path * ".tmp", path; force=true)

        println(
            model.name, " | ",
            origin, " | mean LPS=", mean_LPS,
            " | MAE_median=", MAE_median,
            " | MSE_median=", MSE_median,
            " | RMSE_median=", RMSE_median,
            " | RMSE_mean=", RMSE_mean,
            " | removed=", nRemoved, "/", length(valid),
            " (", round(removed_pct; digits=5), "%)",
            " | fit_s=", round(elapsed_fit;digits=3),
            " | forecast_s=", round(elapsed_forecast;digits=3)
        )
    end
end

main()


