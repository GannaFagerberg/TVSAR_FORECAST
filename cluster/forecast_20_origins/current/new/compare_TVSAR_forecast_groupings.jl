using CSV, DataFrames, Statistics, Plots

# ============================================================
# 1. SETTINGS
# ============================================================

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1"

base_dir = dirname(results_dir)

origins = collect(21:72)
H = 168

outdir = joinpath(
    base_dir,
    "TVSAR233_PRIOR_AND_GROUPING_COMPARISON"
)

mkpath(outdir)

specifications = [

    (
        name = "TV-SAR(2,3,3), DSP, g=1",
        source = results_dir,
        stored_model = "TV-SAR(2,3,3)",
        grouping = 1
    ),

    (
        name = "TV-SAR(2,3,3), DSP, g=168",
        source = joinpath(
            base_dir,
            "AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_168"
        ),
        stored_model = "TV-SAR(2,3,3)",
        grouping = 168
    ),

    (
        name = "TV-SAR(2,3,3), Gaussian, g=1",
        source = joinpath(
            base_dir,
            "AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_Gaussian"
        ),
        stored_model = "TV-SAR(2,3,3)-Gaussian",
        grouping = 1
    )
]

models = [s.name for s in specifications]

@assert allunique(models)


# 2. Validate and align forecast rows
function find_metrics(source)

    @assert isdir(source) "Missing results directory: $source"

    candidates = String[]

    for (root, dirs, files) in walkdir(source)

        # Exclude preliminary single-origin test summaries
        if occursin("METRICS_TEST_ORIGIN", root)
            continue
        end

        if all(
            f -> f in files,
            (
                "all_origins_forecasts.csv",
                "summary_global.csv",
                "filter_global.csv"
            )
        )
            push!(candidates, root)
        end
    end

    @assert length(candidates) == 1 """
    Expected one metrics directory in $source.
    Found: $candidates
    """

    return only(candidates)
end
function align_rows(df, origins, H)
    @assert all(c -> c in propertynames(df), [:origin_id,:horizon,:actual,:median])
    d = df[in.(df.origin_id,Ref(Set(origins))),:]
    sort!(d,[:origin_id,:horizon])
    @assert d.origin_id == repeat(origins,inner=H) "Missing or duplicate origins"
    @assert d.horizon == repeat(collect(1:H),length(origins)) "Missing or duplicate horizons"
    @assert all(isfinite,d.actual) && all(isfinite,d.median)
    return d
end


# 3. Load full-ensemble filtered scores for every specification.# ============================================================
# 3. LOAD FULL-ENSEMBLE FILTERED SCORES
# ============================================================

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
    :LPS_unfiltered
]

for level in (80, 90, 95)

    append!(
        scorecols,
        [
            Symbol(k, level)
            for k in ("lower", "upper", "covered", "width", "IS")
        ]
    )
end

parts = DataFrame[]
filters = DataFrame[]
references = Dict{String, DataFrame}()

for spec in specifications

    metrics_dir = find_metrics(spec.source)

    println("Loading ", spec.name, " from ", metrics_dir)

    tv = align_rows(
        CSV.read(
            joinpath(metrics_dir, "all_origins_forecasts.csv"),
            DataFrame
        ),
        origins,
        H
    )

    # --------------------------------------------------------
    # Validate model specification
    # --------------------------------------------------------

    @assert all(==("filtered"), tv.variant)

    @assert all(==(spec.stored_model), tv.Model) """
    Unexpected stored model name for $(spec.name).
    Found: $(unique(tv.Model))
    Expected: $(spec.stored_model)
    """

  if :g_forecast in propertynames(tv)

    @assert all(==(spec.grouping), tv.g_forecast) """
    Incorrect forecast grouping for $(spec.name)
    """

else

    @warn "g_forecast column missing for $(spec.name). Using grouping from specifications."

    tv.g_forecast = fill(spec.grouping, nrow(tv))

end

    @assert all(n -> 1 < n <= 10000, tv.n_draws)

    @assert all(
        isapprox.(
            tv.AE,
            abs.(tv.actual .- tv.median);
            atol = 1e-6,
            rtol = 1e-8
        )
    )

    @assert all(
        isapprox.(
            tv.SE,
            tv.AE.^2;
            atol = 1e-6,
            rtol = 1e-8
        )
    )

    # --------------------------------------------------------
    # Verify identical evaluation observations
    # --------------------------------------------------------

    if !isempty(parts)

        @assert all(
            isapprox.(
                tv.actual,
                parts[1].actual;
                atol = 1e-5,
                rtol = 1e-10
            )
        ) "Actuals differ: $(spec.name)"

        @assert tv.weekday == parts[1].weekday """
        Weekdays differ: $(spec.name)
        """
    end

    # Use unique specification labels
    tv.Model = fill(spec.name, nrow(tv))

    push!(parts, select(tv, scorecols))

    # --------------------------------------------------------
    # Load reference global metrics
    # --------------------------------------------------------

    ref = CSV.read(
        joinpath(metrics_dir, "summary_global.csv"),
        DataFrame
    )

    ref = ref[ref.variant .== "filtered", :]

    @assert nrow(ref) == 1

    references[spec.name] = ref

    # --------------------------------------------------------
    # Load trajectory filtering information
    # --------------------------------------------------------

    f = CSV.read(
        joinpath(metrics_dir, "filter_global.csv"),
        DataFrame
    )

    f.Specification = fill(spec.name, nrow(f))

    push!(filters, f)

end

all_scores = vcat(parts...)

filter_global = vcat(filters...; cols = :union)

for m in models

    @assert count(==(m), all_scores.Model) ==
            length(origins) * H

end

for c in setdiff(scorecols, [:Model])

    @assert all(isfinite, all_scores[!, c]) """
    Invalid score column $c
    """

end

# 5. Aggregate individual scores; never average RMSEs.
function summarize(d)

    r = (
        n_forecasts = nrow(d),

        MAE_MW = mean(d.AE),
        RMSE_MW = sqrt(mean(d.SE)),

        CRPS_MW = mean(d.CRPS),

        mean_LPS_unfiltered = mean(d.LPS_unfiltered)
    )

    for level in (80, 90, 95)

        keys = Tuple(
            Symbol(k, level)
            for k in ("Coverage", "Width", "IS")
        )

        values = (
            mean(d[!, Symbol("covered", level)]),
            mean(d[!, Symbol("width", level)]),
            mean(d[!, Symbol("IS", level)])
        )

        r = merge(
            r,
            NamedTuple{keys}(values)
        )

    end

    return r

end


order!(d)=sort!(d,:Model;by=m->findfirst(==(m),models))
summary_global=order!(combine(summarize,groupby(all_scores,:Model)))
summary_horizon=combine(summarize,groupby(all_scores,[:Model,:horizon]))
summary_origin=combine(summarize,groupby(all_scores,[:Model,:origin_id]))
summary_weekday=combine(summarize,groupby(all_scores,[:Model,:weekday]))
summary_h1=order!(summary_horizon[summary_horizon.horizon.==1,:])

# Cross-check each specification against its own cluster summary.
for row in eachrow(summary_global)
    ref = references[row.Model]
    for c in setdiff(propertynames(summary_global),[:Model])
        @assert isapprox(row[c],ref[1,c];atol=1e-6,rtol=1e-9) "Cluster summary mismatch: $(row.Model), $c"
    end
end
for (name,d) in [("summary_global",summary_global),("summary_horizon",summary_horizon),("summary_origin",summary_origin),("summary_weekday",summary_weekday),("summary_h1",summary_h1),("individual_scores",all_scores),("filter_global",filter_global)]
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
println("\nTRAJECTORY EXCLUSIONS"); display(filter_global)

# 6. Reference plots, plus probabilistic metrics. Use existing palette if supplied.
#palette_base = palette(:auto,length(models))

palette_base = [
    colors[3],       # DSP, g=1
    colors[14],      # DSP, g=168
    colors[15]      # Gaussian, g=1
]


default(background_color=:white,background_color_subplot=:white,grid=false,linewidth=2.2,size=(850,450),dpi=300,legend=:topleft,tickfontsize=18,xguidefontsize=20,yguidefontsize=20,legendfontsize=12,margin=5Plots.mm,framestyle=:axes)
function bar_metric(col,ylabel,filename; factor=1.0, nominal=nothing)
    values=factor.*summary_global[!,col]
    p=bar(models,values;color=palette_base,bar_width=0.85,legend=false,ylabel=ylabel,xlabel="",ylim=(0,nominal===nothing ? max(1e-9,1.15*maximum(values)) : 100),tickfontsize=12,xrotation=30)
    if nominal!==nothing
        hline!(p,[nominal];color=:black,linestyle=:dash,label="")
    end
    display(p); savefig(p,joinpath(outdir,filename*".pdf"))
end
function line_metric(df,xcol,col,xlabel,ylabel,filename;factor=1.0,nominal=nothing)
    p=plot(xlabel=xlabel,ylabel=ylabel)
    if xcol==:horizon
        plot!(p;xticks=24:24:H,xlims=(1,H))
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

line_metric(
    summary_horizon,
    :horizon,
    :mean_LPS_unfiltered,
    "Forecast horizon (hours)",
    "Mean LPS",
    "LPS_by_horizon"
)

line_metric(
    summary_origin,
    :origin_id,
    :mean_LPS_unfiltered,
    "Forecast origin",
    "Mean LPS",
    "LPS_by_origin"
)

line_metric(
    summary_weekday,
    :weekday,
    :mean_LPS_unfiltered,
    "Day of the week",
    "Mean LPS",
    "LPS_by_weekday"
)
println("\nAll results saved to: ",outdir)



# Convenient console tables (coverage as percentages in the display only).
show(summary_global; allrows=true, allcols=true)
println()
select(summary_global,:Model,:MAE_MW,:RMSE_MW,:Coverage95,:Width95,:IS95,:CRPS_MW, :mean_LPS_unfiltered)


file1 = joinpath(
    specifications[1].source,
    "all_origins_forecasts.csv"
)

file168 = joinpath(
    specifications[2].source,
    "all_origins_forecasts.csv"
)

@show read(file1) == read(file168)

###########################


# ============================================================
# 6. HORIZON-SPECIFIC PLOTS
# ============================================================

palette_base = [
    colors[3],       # DSP, g=1
    colors[14],      # DSP, g=168
    colors[15]       # Gaussian, g=1
]



# ============================================================
# HORIZON-SPECIFIC PLOTTING FUNCTION
# ============================================================


x_label = "Forecast horizon (hours)"
legend_position = :topleft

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
    legendfontsize = 12,
    margin = 5Plots.mm,
    framestyle = :axes
)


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
    xlabel = models,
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
    legend_position =:bottimright,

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
    top_margin = 5Plots.mm,

            yformatter = :plain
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
            label = models[i],
            color = palette_base[i],
            #linestyle = line_styles[i]
            linestyle = :solid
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

# ============================================================
# 1. POINT FORECAST ACCURACY
# ============================================================
p_rmse = plot_horizon_metric(
    :RMSE_MW,
    "RMSE (MW)",
    "RMSE_by_horizon",
    legend = false
)

p_mae = plot_horizon_metric(
    :MAE_MW,
    "MAE (MW)",
    "MAE_by_horizon",
    ylims = ylims(p_rmse)
)
#plot!(p_mae; legendfontsize=12)

# ============================================================
# 2. LOG PREDICTIVE DENSITY SCORE
# ============================================================

p_LPS = plot_horizon_metric(
    :mean_LPS_unfiltered,
    "Mean LPS",
    "LPS_by_horizon",
    legend=false
)

# ============================================================
# 3. 95% PREDICTIVE INTERVAL METRICS
# ============================================================


p_crps = plot_horizon_metric(
    :CRPS_MW,
    "CRPS (MW)",
    "CRPS_by_horizon",
      legend = false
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

println("\nAll plots saved to: ", outdir)


comparison = select(
    summary_global,
    :Model,
    :MAE_MW,
    :RMSE_MW,
    :mean_LPS_unfiltered,
    :Coverage95,
    :Width95,
    :IS95,
    :CRPS_MW
)

comparison.Coverage95 .*= 100

show(comparison; allrows=true, allcols=true)
println()

#################################


