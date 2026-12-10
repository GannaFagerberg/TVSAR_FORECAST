# ============================================================
# 1. SETTINGS
# ============================================================

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1"

base_dir = dirname(results_dir)

origins = collect(21:72)
H = 168

outdir = joinpath(results_dir, "MODEL_COMPARISON_21_72_FULLMETRICS")
mkpath(outdir)

# ------------------------------------------------------------
# Find the filtered TV-SAR forecasts
# ------------------------------------------------------------

candidates = String[]

for (root, dirs, files) in walkdir(results_dir)
    if "all_origins_forecasts.csv" in files &&
       "summary_global.csv" in files &&
       "filter_global.csv" in files

        push!(candidates, joinpath(root, "all_origins_forecasts.csv"))

    end
end

@assert length(candidates) == 1 "Expected one TV-SAR metrics directory, found: $candidates. Set tv_file explicitly if needed."

tv_file = only(candidates)
metrics_dir = dirname(tv_file)

# ------------------------------------------------------------
# Benchmark forecasts: origins 21–72
# ------------------------------------------------------------

benchmarks = [

    (name = "MSTL(24,168,8736)",
     source = joinpath(
         base_dir,
         "results_mstl_ets_annual_21_72",
         "mstl_ets_annual_forecasts_21_72.csv"
     )),

    (name = "MSARIMA(1,1,3)(1,0,4)₍₂₄₎(0,1,1)₍₁₆₈₎",
    source = joinpath(base_dir,
        "msarima_fixed",
        "msarima_forecasts_21_72.csv")),

    (name = "DHR(10,5)",
    source = joinpath(base_dir,
     "dhr_K10_5_ARIMA211",
     "all_origins_forecasts_21_72.csv")),

    (name = "Prophet(4,3,10)",
    source = joinpath(base_dir,
        "prophet",
     "all_origins_forecasts_21_72.csv")),

    (name = "SNAIVE(168)",
     source = joinpath(
         base_dir,
         "results_snaive168_21_72",
         "snaive168_forecasts_21_72.csv"
     ))
]

# ------------------------------------------------------------
# Validate that all forecast files exist
# ------------------------------------------------------------

println("\nChecking forecast files:\n")

for b in benchmarks
    if isfile(b.source)
        println("OK: ", b.name)
    else
        println("MISSING: ", b.name)
        println("    ", b.source)
    end
end

@assert all(b -> isfile(b.source), benchmarks) "Some benchmark files are missing."

println("\nEvaluation origins: ", first(origins), ":", last(origins))
println("Number of origins: ", length(origins))
println("Forecast horizon: ", H)
println("Expected observations per model: ", length(origins) * H)


# 2. Validate and align forecast rows
function align_rows(df, origins, H)
    @assert all(c -> c in propertynames(df), [:origin_id,:horizon,:actual,:median])
    d = df[in.(df.origin_id,Ref(Set(origins))),:]
    sort!(d,[:origin_id,:horizon])
    @assert d.origin_id == repeat(origins,inner=H) "Missing or duplicate origins"
    @assert d.horizon == repeat(collect(1:H),length(origins)) "Missing or duplicate horizons"
    @assert all(isfinite,d.actual) && all(isfinite,d.median)
    return d
end
function load_benchmark(source, origins, H)
    @assert ispath(source) "Missing benchmark: $source"
    if isdir(source)
        parts = DataFrame[]
        for o in origins
            d = CSV.read(joinpath(source,"origin_$(lpad(o,4,'0')).csv"),DataFrame)
            if :origin_id in propertynames(d)
                @assert all(==(o),d.origin_id)
            end
            d.origin_id = fill(o,nrow(d))
            push!(parts,d)
        end
        df = vcat(parts...; cols=:union)
    else
        df = CSV.read(source,DataFrame)
        if !(:origin_id in propertynames(df))
            if :origin in propertynames(df)
                rename!(df,:origin=>:origin_id)
            else
                @assert nrow(df)==length(origins)*H "Cannot infer origin IDs: $source"
                @assert df.horizon==repeat(collect(1:H),length(origins))
                df.origin_id=repeat(origins,inner=H)
                @warn "Origin IDs inferred from row order; actual observations will be verified" source
            end
        end
    end
    return align_rows(df,origins,H)
end

# 3. TV-SAR: use full-ensemble filtered scores, never stored thinned draws.
tv = align_rows(CSV.read(tv_file,DataFrame),origins,H)
@assert all(==("filtered"),tv.variant)
@assert all(==("TV-SAR(2,3,3)"),tv.Model)
@assert all(n -> 1 < n <= 10000,tv.n_draws)
@assert all(isapprox.(tv.AE,abs.(tv.actual.-tv.median);atol=1e-6,rtol=1e-8))
@assert all(isapprox.(tv.SE,tv.AE.^2;atol=1e-6,rtol=1e-8))
scorecols = [
    :Model,
    :origin_id,
    :horizon,
    :weekday,
    :actual,
    :median,
    :AE,
    :SE,
    :CRPS,
    :LPS
]
for level in (80,90,95)
    append!(scorecols,[Symbol(k,level) for k in ("lower","upper","covered","width","IS")])
end
parts = [select(tv,scorecols)]

# 4. Benchmark scores: original MW scale, lognormal CRPS approximation.
normal = Normal()
function lognormal_crps(y,med,lo,hi)
    @assert y>0 && med>0 && 0<lo<hi
    mu = log(med)
    sigma = (log(hi)-log(lo))/(2*quantile(normal,0.95))
    z = (log(y)-mu)/sigma
    value = y*(2*cdf(normal,z)-1)+2*exp(mu+sigma^2/2)*(1-cdf(normal,z-sigma)-cdf(normal,sigma/sqrt(2)))
    @assert isfinite(value) && value >= -1e-7
    return max(0.0,value)
end
checks = NamedTuple[]
for b in benchmarks
    d = load_benchmark(b.source,origins,H)
    @assert all(isapprox.(d.actual,tv.actual;atol=1e-5,rtol=1e-10)) "Actual observations differ: $(b.name)"
    r = DataFrame(Model=fill(b.name,nrow(d)),origin_id=d.origin_id,horizon=d.horizon,weekday=tv.weekday,actual=d.actual,median=d.median)
    r.AE = abs.(r.actual.-r.median); r.SE=r.AE.^2
    for level in (80,90,95)
        alpha=1-level/100
        lo=Float64.(d[!,Symbol("lower",level)]); hi=Float64.(d[!,Symbol("upper",level)])
        @assert all(isfinite,lo) && all(isfinite,hi) && all(lo.<hi)
        r[!,Symbol("lower",level)]=lo; r[!,Symbol("upper",level)]=hi
        r[!,Symbol("covered",level)]=(lo.<=r.actual).&(r.actual.<=hi)
        r[!,Symbol("width",level)]=hi.-lo
        r[!,Symbol("IS",level)]=hi.-lo.+(2/alpha).*(max.(lo.-r.actual,0.0).+max.(r.actual.-hi,0.0))
    end
    r.CRPS=lognormal_crps.(r.actual,r.median,r.lower90,r.upper90)
    sig(level)=(log.(r[!,Symbol("upper",level)]).-log.(r[!,Symbol("lower",level)]))./(2*quantile(normal,(1+level/100)/2))
    asym=abs.((log.(r.lower90).+log.(r.upper90))./2 .- log.(r.median))./(log.(r.upper90).-log.(r.lower90))
    s90=sig(90)
    push!(checks,(Model=b.name,median_relative_log_asymmetry=median(asym),median_sigma80_over_sigma90=median(sig(80)./s90),median_sigma95_over_sigma90=median(sig(95)./s90)))
    push!(parts,select(r,scorecols))
end
all_scores=vcat(parts...)
models=vcat(["TV-SAR(2,3,3)"],[b.name for b in benchmarks])
for m in models
    @assert count(==(m),all_scores.Model)==length(origins)*H
end
for c in setdiff(scorecols,[:Model])
    @assert all(isfinite,all_scores[!,c]) "Invalid score column $c"
end

(name = "MSTL(24,168,8736)",
 source = joinpath(
     base_dir,
     "results_mstl_ets_annual_21_72",
     "mstl_ets_annual_forecasts_with_scores_21_72.csv"
 )),

 


# 5. Aggregate individual scores; never average RMSEs.
function summarize(d)
    r=(n_forecasts=nrow(d),MAE_MW=mean(d.AE),RMSE_MW=sqrt(mean(d.SE)),CRPS_MW=mean(d.CRPS))
    for level in (80,90,95)
        keys=Tuple(Symbol(k,level) for k in ("Coverage","Width","IS"))
        r=merge(r,NamedTuple{keys}((mean(d[!,Symbol("covered",level)]),mean(d[!,Symbol("width",level)]),mean(d[!,Symbol("IS",level)]))))
    end
    return r
end
order!(d)=sort!(d,:Model;by=m->findfirst(==(m),models))
summary_global=order!(combine(summarize,groupby(all_scores,:Model)))
summary_horizon=combine(summarize,groupby(all_scores,[:Model,:horizon]))
summary_origin=combine(summarize,groupby(all_scores,[:Model,:origin_id]))
summary_weekday=combine(summarize,groupby(all_scores,[:Model,:weekday]))
summary_h1=order!(summary_horizon[summary_horizon.horizon.==1,:])
# Cross-check against the cluster global summary.
ref=CSV.read(joinpath(metrics_dir,"summary_global.csv"),DataFrame)
ref=ref[ref.variant.=="filtered",:]
@assert nrow(ref)==1
for c in setdiff(propertynames(summary_global),[:Model])
    @assert isapprox(summary_global[1,c],ref[1,c];atol=1e-6,rtol=1e-9) "TV-SAR cluster summary mismatch: $c"
end
for (name,d) in [("summary_global",summary_global),("summary_horizon",summary_horizon),("summary_origin",summary_origin),("summary_weekday",summary_weekday),("summary_h1",summary_h1),("individual_scores",all_scores),("benchmark_lognormal_checks",DataFrame(checks))]
    CSV.write(joinpath(outdir,name*".csv"),d)
end
accuracy=select(summary_global,:Model,:MAE_MW,:RMSE_MW)
CSV.write(joinpath(outdir,"forecast_accuracy_summary.csv"),accuracy)
wide=DataFrame(Horizon=1:H)
for m in models
    d=sort(summary_horizon[summary_horizon.Model.==m,:],:horizon)
    wide[!,m*"_MAE"]=d.MAE_MW; wide[!,m*"_RMSE"]=d.RMSE_MW
end
CSV.write(joinpath(outdir,"accuracy_by_horizon.csv"),wide)
println("\nGLOBAL POINT FORECAST ACCURACY"); display(accuracy)

println("\nONE-STEP-AHEAD ACCURACY"); display(select(summary_h1,:Model,:MAE_MW,:RMSE_MW))
for level in (80,90,95)
    t=select(summary_global,:Model,Symbol("Coverage",level),Symbol("Width",level),Symbol("IS",level),:CRPS_MW)
    t[!,2].*=100
    println("\nINTERVAL METRICS: $level% (coverage in percent)"); display(t)
end
println("\nTRAJECTORY EXCLUSIONS"); display(CSV.read(joinpath(metrics_dir,"filter_global.csv"),DataFrame))
println("\nBENCHMARK LOGNORMAL DIAGNOSTICS"); display(DataFrame(checks))
for c in checks
    if c.median_relative_log_asymmetry>0.02 || abs(c.median_sigma80_over_sigma90-1)>0.05 || abs(c.median_sigma95_over_sigma90-1)>0.05
        @warn "Benchmark intervals may not follow a single lognormal distribution" model=c.Model
    end
end

# 6. Reference plots, plus probabilistic metrics. Use existing palette if supplied.
palette_base = collect(colors)[[3,1,6,7,4,5]]
default(background_color=:white,background_color_subplot=:white,grid=false,linewidth=2.2,size=(850,450),dpi=300,legend=:topleft,tickfontsize=18,xguidefontsize=20,yguidefontsize=20,legendfontsize=12,margin=5Plots.mm,framestyle=:axes)
function bar_metric(col,ylabel,filename; factor=1.0, nominal=nothing)
    values=factor.*summary_global[!,col]
    p=bar(models,values;color=palette_base,bar_width=0.85,legend=false,ylabel=ylabel,xlabel="",ylim=(0,nominal===nothing ? 1.15*maximum(values) : 100),tickfontsize=12,xrotation=30)
    if nominal!==nothing
        hline!(p,[nominal];color=:black,linestyle=:dash,label="")
    end
    display(p); savefig(p,joinpath(outdir,filename*".pdf"))
end

function line_metric(df,xcol,col,xlabel,ylabel,filename;factor=1.0,nominal=nothing)
    p=plot(xlabel=xlabel,ylabel=ylabel)
    if xcol==:horizon
        plot!(p;xticks=24:24:168,xlims=(1,168))
    elseif xcol==:weekday
        plot!(p;xticks=(1:7,["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]))
    end
    for (i,m) in enumerate(models)
        d=sort(df[df.Model.==m,:],xcol)
        plot!(p,d[!,xcol],factor.*d[!,col];label=m,color=palette_base[i],linestyle=:solid)
    end
    if nominal!==nothing
        hline!(p,[nominal];color=:black,linestyle=:dash,label="Nominal")
        plot!(p;ylims=(0,100))
    end
    display(p); savefig(p,joinpath(outdir,filename*".pdf"))
end
for (col,label,stem) in [(:MAE_MW,"MAE (MW)","MAE"),(:RMSE_MW,"RMSE (MW)","RMSE"),(:CRPS_MW,"CRPS (MW)","CRPS")]
    bar_metric(col,label,"overall_"*stem)
    line_metric(summary_horizon,:horizon,col,"Forecast horizon (hours)",label,stem*"_by_horizon")
    line_metric(summary_weekday,:weekday,col,"Day of the week",label,stem*"_by_weekday")
    line_metric(summary_origin,:origin_id,col,"Forecast origin",label,stem*"_by_origin")
end
for level in (80,90,95)
    for (prefix,label,factor,nominal) in [("Coverage","Coverage (%)",100.0,level),("Width","Interval width (MW)",1.0,nothing),("IS","Interval score (MW)",1.0,nothing)]
        col=Symbol(prefix,level); stem=prefix*string(level)
        bar_metric(col,label,"overall_"*stem;factor=factor,nominal=nominal)
        line_metric(summary_horizon,:horizon,col,"Forecast horizon (hours)",label,stem*"_by_horizon";factor=factor,nominal=nominal)
    end
end
println("\nAll results saved to: ",outdir)


using CSV, DataFrames

summary_global = CSV.read(
    joinpath(outdir, "summary_global.csv"),
    DataFrame
)

show(summary_global; allrows=true, allcols=true)

select(summary_global, :Model, :MAE_MW, :RMSE_MW)

select(
    summary_global,
    :Model,
    :Coverage95,
    :Width95,
    :IS95,
    :CRPS_MW
)

########### 95%

# ============================================================
# 6. HORIZON-SPECIFIC FORECASTING METRICS
# ============================================================

# ------------------------------------------------------------
# 6.1. Plot settings
# ------------------------------------------------------------

palette_base = collect(colors)[[3,1,11,4,12,2]]

plot_labels = [
    "TV-SAR(2,3,3)",
    "MSTL(24,168,8736)",
    "MSARIMA",
    "DHR(10,5)",
    "Prophet(4,3,10)",
    "SNAIVE(168)"
]

line_styles = [
    :solid,
    :solid,
    :solid,
    :solid,
    :solid,
    :solid
]

x_label = "Forecast horizon (hours)"
legend_position = :topleft

@assert length(models) == length(plot_labels) ==
        length(palette_base) == length(line_styles)

default(
    background_color = :white,
    background_color_subplot = :white,
    grid = false,
    linewidth = 2.2,
    size = (850,450),
    dpi = 300,
    legend = legend_position,
    tickfontsize = 20,
    xguidefontsize = 20,
    yguidefontsize = 20,
    legendfontsize = 16,
    margin = 5Plots.mm,
    framestyle = :axes
)

# ------------------------------------------------------------
# 6.2. Horizon-specific plotting function
# ------------------------------------------------------------

function plot_horizon_metric(
    col,
    ylabel,
    filename;
    factor = 1.0,
    nominal = nothing,
    ylims = :auto,
    legend = legend_position
)

 p = plot(
    xlabel = x_label,
    ylabel = ylabel,

    # Axis limits and tick positions
    xticks = 24:24:H,
    yticks = :auto,
    xlims = (1,H),
    ylims = ylims,

    # Font sizes
    xtickfontsize = 22,
    ytickfontsize = 22,
    xguidefontsize = 22,
    yguidefontsize = 22,

    # Legend
    legend = legend,
    legendfontsize = 16,
    legend_columns = 1,
    foreground_color_legend = nothing,
    background_color_legend = nothing,

    # Figure appearance
    size = (850,450),
    dpi = 300,
    linewidth = 2.2,
    background_color = :white,
    background_color_subplot = :white,
    grid = false,
    framestyle = :axes,

    # Margins
    left_margin = 5Plots.mm,
    right_margin = 5Plots.mm,
    bottom_margin = 5Plots.mm,
    top_margin = 5Plots.mm
)

    for (i,m) in enumerate(models)

        d = sort(
            summary_horizon[summary_horizon.Model .== m,:],
            :horizon
        )

        plot!(
            p,
            d.horizon,
            factor .* d[!,col];
            label = plot_labels[i],
            color = palette_base[i],
            linestyle = line_styles[i]
        )
    end

    if nominal !== nothing
        hline!(
            p,[nominal];
            color = :black,
            linestyle = :dash,
            linewidth = 1.5,
            label = "Nominal"
        )
    end

    display(p)
    savefig(p,joinpath(outdir,filename * ".pdf"))

    return p
end

# ------------------------------------------------------------
# 6.3. Point forecast accuracy
# ------------------------------------------------------------

p_mae = plot_horizon_metric(
    :MAE_MW,
    "MAE (MW)",
    "MAE_by_horizon",
    ylims = ylims(p_rmse)
)
#plot!(p_mae; legendfontsize=12)

p_rmse = plot_horizon_metric(
    :RMSE_MW,
    "RMSE (MW)",
    "RMSE_by_horizon",
    legend = false
)

# ------------------------------------------------------------
# 6.4. CRPS
# ------------------------------------------------------------

p_crps = plot_horizon_metric(
    :CRPS_MW,
    "CRPS (MW)",
    "CRPS_by_horizon",
      legend = false
)

p_LPS = plot_horizon_metric(
    :mean_LPS_unfiltered,
    "Mean LPS",
    "LPS_by_horizon",
    legend=false
)


# ------------------------------------------------------------
# 6.5. 95% predictive intervals
# ------------------------------------------------------------

p_coverage95 = plot_horizon_metric(
    :Coverage95,
    "Coverage (%)",
    "Coverage95_by_horizon";
    factor = 100.0,
    nominal = 95,
    ylims = (0,100),
    legend = :bottomright,
)
 #plot!(p_coverage95; legendfontsize=10)

p_width95 = plot_horizon_metric(
    :Width95,
    "Interval width (MW)",
    "Width95_by_horizon",
      legend = false
)

p_is95 = plot_horizon_metric(
    :IS95,
    "WIS (MW)",
    "IS95_by_horizon",
      legend = false
)

println("\nAll plots saved to: ",outdir)