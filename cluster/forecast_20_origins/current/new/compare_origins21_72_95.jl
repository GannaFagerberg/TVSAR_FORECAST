using CSV, DataFrames, Statistics, Distributions, Plots

# 1. SETTINGS
results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\AUS_ELEC_SAR_DSP_STATIC_MODEL_SELECTION_1"
base_dir = dirname(results_dir)
origins = collect(21:72)
H = 168
outdir = joinpath(results_dir, "MODEL_COMPARISON_21_72_95_LPS")
mkpath(outdir)

candidates = String[]
for (root, dirs, files) in walkdir(results_dir)
    if all(f -> f in files, ["all_origins_forecasts.csv", "summary_global.csv", "filter_global.csv"])
        push!(candidates, joinpath(root, "all_origins_forecasts.csv"))
    end
end
@assert length(candidates) == 1 "Expected one TV-SAR metrics directory; found $candidates. Set tv_file explicitly."
tv_file = only(candidates)
metrics_dir = dirname(tv_file)


### Diagnosticsprintln("TV-SAR forecast file: ", tv_file)

tv_check = CSV.read(tv_file, DataFrame)

println("Available origins: ", sort(unique(tv_check.origin_id)))
println("Number of origins: ", length(unique(tv_check.origin_id)))
println("Number of rows: ", nrow(tv_check))
println("Forecast horizons: ", extrema(tv_check.horizon))

@assert all(o -> o in tv_check.origin_id, origins) "Missing evaluation origins"

benchmarks = [
    (name="MSTL(24,168,8736)", source=joinpath(base_dir,"results_mstl_ets_annual_21_72","mstl_ets_annual_forecasts_with_scores_21_72.csv")),
    (name="MSARIMA(1,1,3)(1,0,4)₍₂₄₎(0,1,1)₍₁₆₈₎", source=joinpath(base_dir,"msarima_fixed","msarima_forecasts_21_72.csv")),
    (name="DHR(10,5)", source=joinpath(base_dir,"dhr_K10_5_ARIMA211","all_origins_forecasts_21_72.csv")),
    (name="Prophet(4,3,10)", source=joinpath(base_dir,"prophet","all_origins_forecasts_21_72.csv")),
    (name="SNAIVE(168)", source=joinpath(base_dir,"results_snaive168_21_72","snaive168_forecasts_21_72.csv"))
]
for b in benchmarks
    @assert isfile(b.source) "Missing file: $(b.source)"
    println("OK: ", b.name)
end


# 2. ALIGN AND VALIDATE
function align_rows(df, origins, H)
    @assert all(c -> c in propertynames(df), [:origin_id,:horizon,:actual,:median])
    d = df[in.(df.origin_id, Ref(Set(origins))), :]
    sort!(d, [:origin_id,:horizon])
    @assert d.origin_id == repeat(origins, inner=H) "Missing or duplicate origins"
    @assert d.horizon == repeat(collect(1:H), length(origins)) "Missing or duplicate horizons"
    @assert all(isfinite,d.actual) && all(isfinite,d.median)
    return d
end
function load_benchmark(source, origins, H)
    df = CSV.read(source, DataFrame)
    if !(:origin_id in propertynames(df))
        if :origin in propertynames(df)
            rename!(df, :origin => :origin_id)
        else
            @assert nrow(df) == length(origins)*H "Cannot infer origins: $source"
            @assert df.horizon == repeat(collect(1:H),length(origins))
            df.origin_id = repeat(origins,inner=H)
            @warn "Origin IDs inferred from row order; actuals checked below" source
        end
    end
    return align_rows(df,origins,H)
end

# 3. TV-SAR: full-ensemble filtered scores; LPS may be unfiltered.
# The TV-SAR collector reports unfiltered density scores separately.
# Never recompute scores from stored thinned trajectories.
function find_column(d, choices, description)
    for c in choices
        c in propertynames(d) && return c
    end
    error("Missing $description. Available columns: $(names(d))")
end

tv = align_rows(CSV.read(tv_file,DataFrame),origins,H)
@assert all(==("filtered"),tv.variant)
@assert all(==("TV-SAR(2,3,3)"),tv.Model)
@assert all(n -> 1 < n <= 10000,tv.n_draws)
@assert all(isapprox.(tv.AE,abs.(tv.actual.-tv.median);atol=1e-6,rtol=1e-8))
@assert all(isapprox.(tv.SE,tv.AE.^2;atol=1e-6,rtol=1e-8))
if :g_forecast in propertynames(tv)
    @assert all(==(1), tv.g_forecast) "Expected g_forecast = 1"
    println("TV-SAR g_forecast: ", only(unique(tv.g_forecast)))
else
    @warn "g_forecast column unavailable; verify model specification manually"
end

tv_lps_col = find_column(tv, (:LPS_unfiltered,:LPS), "TV-SAR LPS")
tv.LPS = Float64.(tv[!,tv_lps_col])
println("TV-SAR LPS source: ", tv_lps_col)
scorecols = [:Model,:origin_id,:horizon,:weekday,:actual,:median,:AE,:SE,
             :LPS,:CRPS,:lower95,:upper95,:covered95,:width95,:IS95]
parts = [select(tv,scorecols)]
score_sources = [(Model="TV-SAR(2,3,3)", LPS_source=string(tv_lps_col), CRPS_source="saved full-ensemble filtered CRPS")]


println("TV-SAR model: ", unique(tv.Model))
println("Variant: ", unique(tv.variant))
println("Origins: ", extrema(tv.origin_id))
println("Number of origins: ", length(unique(tv.origin_id)))
println("Horizons: ", extrema(tv.horizon))
println("Number of forecasts: ", nrow(tv))
println("Retained draws: ", extrema(tv.n_draws))

println("\nAvailable columns:")
println(names(tv))

println("\nGlobal point forecast accuracy:")
println("MAE: ", mean(tv.AE))
println("RMSE: ", sqrt(mean(tv.SE)))
println("CRPS: ", mean(tv.CRPS))


# 4. BENCHMARK SCORES
# LPS on centered log scale; all other scores on MW scale.
# Prefer saved CRPS. If missing, stop rather than silently approximate.
for b in benchmarks
    d = load_benchmark(b.source,origins,H)
    @assert all(isapprox.(d.actual,tv.actual;atol=1e-5,rtol=1e-10)) "Actual observations differ: $(b.name)"
    if startswith(b.name,"Prophet")
        @assert :model in propertynames(d) && all(==("prophet_default"),d.model) "Expected triple-seasonal default Prophet"
    end
    r = DataFrame(Model=fill(b.name,nrow(d)),origin_id=d.origin_id,
        horizon=d.horizon,weekday=tv.weekday,actual=d.actual,median=d.median)
    r.AE = abs.(r.actual.-r.median)
    r.SE = r.AE.^2
    lo = Float64.(d.lower95)
    hi = Float64.(d.upper95)
    @assert all(isfinite,lo) && all(isfinite,hi) && all(lo.<hi) "Invalid interval: $(b.name)"
    r.lower95 = lo
    r.upper95 = hi
    r.covered95 = (lo.<=r.actual).&(r.actual.<=hi)
    r.width95 = hi.-lo
    r.IS95 = hi.-lo.+40.0.*(max.(lo.-r.actual,0.0).+max.(r.actual.-hi,0.0))

# ------------------------------------------------------------
# LPS on the centered log scale
# ------------------------------------------------------------

lps_candidates = (
    :LPS,
    :LPS_log,
    :LPS_log_centered,
    :LPS_centered
)

available_lps = filter(
    c -> c in propertynames(d),
    lps_candidates
)

if !isempty(available_lps)

    lc = first(available_lps)
    r.LPS = Float64.(d[!, lc])

elseif all(
    c -> c in propertynames(d),
    [:forecast_log, :sigma_log, :center_value, :scale_factor]
)

    @assert all(d.actual .> 0)
    @assert all(d.sigma_log .> 0)
    @assert all(d.scale_factor .> 0)

    actual_transformed =
        log.(d.actual) ./ d.scale_factor .- d.center_value

    r.LPS = logpdf.(
        Normal.(d.forecast_log, d.sigma_log),
        actual_transformed
    )

    lc = "Analytical Gaussian LPS"

else

    error(
        "Cannot compute centered-log LPS for $(b.name). " *
        "Available columns: $(names(d))"
    )

end


# ------------------------------------------------------------
# CRPS on the original MW scale
# ------------------------------------------------------------

crps_candidates = (
    :CRPS_MW,
    :CRPS,
    :CRPS_raw
)

available_crps = filter(
    c -> c in propertynames(d),
    crps_candidates
)

if !isempty(available_crps)

    # Use previously computed CRPS
    cc = first(available_crps)
    r.CRPS = Float64.(d[!, cc])

elseif all(
    c -> c in propertynames(d),
    [:mu_log_raw, :sigma_log_raw]
)

    # Analytical CRPS for lognormal predictive distributions
    @assert all(d.actual .> 0)
    @assert all(d.sigma_log_raw .> 0)

    mu = Float64.(d.mu_log_raw)
    sigma = Float64.(d.sigma_log_raw)
    y = Float64.(d.actual)

    Phi = Normal()

    z = (log.(y) .- mu) ./ sigma

    m = exp.(mu .+ sigma.^2 ./ 2)

    r.CRPS =
        y .* (2 .* cdf.(Phi, z) .- 1) .-
        2 .* m .* (
            cdf.(Phi, z .- sigma) .+
            cdf.(Phi, sigma ./ sqrt(2)) .- 1
        )

    cc = "Analytical lognormal CRPS"

else

    error(
        "Cannot compute MW CRPS for $(b.name). " *
        "Available columns: $(names(d))"
    )

end
    @assert all(isfinite,r.LPS) && all(isfinite,r.CRPS) "Invalid scores: $(b.name)"
    @assert all(r.CRPS.>=-1e-7) "Negative CRPS: $(b.name)"
    r.CRPS = max.(r.CRPS,0.0)
    push!(score_sources,(Model=b.name,LPS_source=string(lc),CRPS_source=string(cc)))
    push!(parts,select(r,scorecols))
    println(b.name, ": mean LPS = ", mean(r.LPS), "; mean CRPS = ",mean(r.CRPS))
end
all_scores = vcat(parts...)
models = vcat(["TV-SAR(2,3,3)"],[b.name for b in benchmarks])
for m in models
    @assert count(==(m),all_scores.Model)==length(origins)*H
end
for c in setdiff(scorecols,[:Model])
    @assert all(isfinite,all_scores[!,c]) "Invalid score column $c"
end


# 5. AGGREGATE SCORES (never average RMSEs)
function summarize(d)
    return (n_forecasts=nrow(d), MAE_MW=mean(d.AE), RMSE_MW=sqrt(mean(d.SE)),
        mean_LPS=mean(d.LPS), Coverage95=mean(d.covered95), Width95=mean(d.width95),
        IS95=mean(d.IS95), CRPS_MW=mean(d.CRPS))
end
order!(d) = sort!(d,:Model;by=m->findfirst(==(m),models))
summary_global = order!(combine(summarize,groupby(all_scores,:Model)))
summary_horizon = combine(summarize,groupby(all_scores,[:Model,:horizon]))
summary_origin = combine(summarize,groupby(all_scores,[:Model,:origin_id]))
summary_weekday = combine(summarize,groupby(all_scores,[:Model,:weekday]))
summary_h1 = order!(summary_horizon[summary_horizon.horizon.==1,:])

# Cross-check against the saved TV-SAR summary (LPS naming may differ).
ref = CSV.read(joinpath(metrics_dir,"summary_global.csv"),DataFrame)
ref = ref[ref.variant.=="filtered",:]
@assert nrow(ref)==1 "Expected one filtered TV-SAR summary row"
ref_lps = find_column(ref,(:mean_LPS_unfiltered,:mean_LPS,:LPS),"TV-SAR global LPS")
for c in setdiff(propertynames(summary_global),[:Model])
    rc = c == :mean_LPS ? ref_lps : c
    @assert rc in propertynames(ref) "Missing TV-SAR summary column $rc"
    @assert isapprox(summary_global[1,c],ref[1,rc];atol=1e-6,rtol=1e-9) "TV-SAR cluster summary mismatch: $c"
end
for (name,d) in [("summary_global",summary_global),("summary_horizon",summary_horizon),
    ("summary_origin",summary_origin),("summary_weekday",summary_weekday),("summary_h1",summary_h1),
    ("individual_scores",all_scores),("score_sources",DataFrame(score_sources))]
    CSV.write(joinpath(outdir,name*".csv"),d)
end
accuracy = select(summary_global,:Model,:MAE_MW,:RMSE_MW)
CSV.write(joinpath(outdir,"forecast_accuracy_summary.csv"),accuracy)
wide = DataFrame(Horizon=1:H)
for m in models
    d = sort(summary_horizon[summary_horizon.Model.==m,:],:horizon)
    wide[!,m*"_MAE"] = d.MAE_MW
    wide[!,m*"_RMSE"] = d.RMSE_MW
end
CSV.write(joinpath(outdir,"accuracy_by_horizon.csv"),wide)


#display(DataFrame(score_sources))

display(
    combine(
        groupby(all_scores, :Model),
        nrow => :n_forecasts,
        :origin_id => minimum => :first_origin,
        :origin_id => maximum => :last_origin,
        :AE => mean => :MAE,
        :SE => (x -> sqrt(mean(x))) => :RMSE,
        :LPS => mean => :mean_LPS,
        :CRPS => mean => :mean_CRPS,
        :covered95 => mean => :Coverage95,
        :width95 => mean => :Width95,
        :IS95 => mean => :IS95
    )
)

tablecols = [:Model,:MAE_MW,:RMSE_MW,:mean_LPS,:Coverage95,:Width95,:IS95,:CRPS_MW]
for (label,d) in [("GLOBAL",summary_global),("ONE-STEP-AHEAD",summary_h1)]
    t = select(d,tablecols)
    t.Coverage95 .*= 100
    println("\n",label," FORECAST PERFORMANCE (coverage in percent)")
    show(stdout,t;allrows=true,allcols=true); println()
end
println("\nTRAJECTORY EXCLUSIONS")
display(CSV.read(joinpath(metrics_dir,"filter_global.csv"),DataFrame))
println("\nSCORE SOURCES")
display(DataFrame(score_sources))

# 6. PLOTS: MAE, RMSE, LPS, CRPS and 95% interval metrics only.
# Retain the user's palette when available; otherwise use the default palette.
palette_base = @isdefined(colors) && length(colors)>=7 ? collect(colors)[[3,1,6,7,4,5]] : palette(:auto,6)
default(background_color=:white,background_color_subplot=:white,grid=false,linewidth=2.2,
    size=(850,450),dpi=300,legend=:topleft,tickfontsize=18,xguidefontsize=20,
    yguidefontsize=20,legendfontsize=12,margin=5Plots.mm,framestyle=:axes)
function bar_metric(col,ylabel,filename;factor=1.0,nominal=nothing)
    values = factor.*summary_global[!,col]
    ymin = min(0.0,minimum(values)); ymax = max(0.0,maximum(values))
    pad = max(0.15*(ymax-ymin),1e-8)
    limits = nominal===nothing ? (ymin<0 ? ymin-pad : 0.0,ymax+pad) : (0.0,100.0)
    p = bar(models,values;color=palette_base,bar_width=0.85,legend=false,
        ylabel=ylabel,xlabel="",ylim=limits,tickfontsize=12,xrotation=30)
    if nominal!==nothing
        hline!(p,[nominal];color=:black,linestyle=:dash,label="")
    end
    display(p); savefig(p,joinpath(outdir,filename*".pdf"))
end
function line_metric(df,xcol,col,xlabel,ylabel,filename;factor=1.0,nominal=nothing)
    p = plot(xlabel=xlabel,ylabel=ylabel)
    if xcol==:horizon
        plot!(p;xticks=24:24:H,xlims=(1,H))
    elseif xcol==:weekday
        plot!(p;xticks=(1:7,["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]))
    end
    for (i,m) in enumerate(models)
        d = sort(df[df.Model.==m,:],xcol)
        plot!(p,d[!,xcol],factor.*d[!,col];label=m,color=palette_base[i],linestyle=:solid)
    end
    if nominal!==nothing
        hline!(p,[nominal];color=:black,linestyle=:dash,label="Nominal")
        plot!(p;ylims=(0,100))
    end
    display(p); savefig(p,joinpath(outdir,filename*".pdf"))
end
for (col,label,stem) in [(:MAE_MW,"MAE (MW)","MAE"),(:RMSE_MW,"RMSE (MW)","RMSE"),
    (:mean_LPS,"LPS","LPS"),(:CRPS_MW,"CRPS (MW)","CRPS")]
    bar_metric(col,label,"overall_"*stem)
    line_metric(summary_horizon,:horizon,col,"Forecast horizon (hours)",label,stem*"_by_horizon")
    line_metric(summary_weekday,:weekday,col,"Day of the week",label,stem*"_by_weekday")
    line_metric(summary_origin,:origin_id,col,"Forecast origin",label,stem*"_by_origin")
end
for (col,label,stem,factor,nominal) in [(:Coverage95,"Coverage (%)","Coverage95",100.0,95),
    (:Width95,"Interval width (MW)","Width95",1.0,nothing),(:IS95,"Interval score (MW)","IS95",1.0,nothing)]
    bar_metric(col,label,"overall_"*stem;factor=factor,nominal=nominal)
    line_metric(summary_horizon,:horizon,col,"Forecast horizon (hours)",label,stem*"_by_horizon";factor=factor,nominal=nominal)
end
println("\nAll results saved to: ",outdir)



# ============================================================
# 6. HORIZON-SPECIFIC FORECAST PERFORMANCE PLOTS
# ============================================================

using Plots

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

@assert all(
    c -> c in propertynames(summary_horizon),
    [
        :Model,
        :horizon,
        :MAE_MW,
        :RMSE_MW,
        :mean_LPS,
        :CRPS_MW,
        :Coverage95,
        :Width95,
        :IS95
    ]
)

for m in models

    d = sort(
        summary_horizon[summary_horizon.Model .== m, :],
        :horizon
    )

    @assert d.horizon == collect(1:H)

end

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
        yformatter = :plain,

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
            summary_horizon[
                summary_horizon.Model .== m, :
            ],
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
            p,
            [nominal];
            color = :black,
            linestyle = :dash,
            linewidth = 1.5,
            label = "Nominal"
        )

    end

    display(p)

    savefig(
        p,
        joinpath(outdir, filename * ".pdf")
    )

    return p

end

# ------------------------------------------------------------
# 6.3. Point forecast accuracy
# ------------------------------------------------------------

# RMSE first, to obtain common y-axis limits

p_rmse = plot_horizon_metric(
    :RMSE_MW,
    "RMSE (MW)",
    "RMSE_by_horizon";
    legend = false
)

p_mae = plot_horizon_metric(
    :MAE_MW,
    "MAE (MW)",
    "MAE_by_horizon";
    ylims = ylims(p_rmse),
    legend = :topleft
)

# ------------------------------------------------------------
# 6.4. Log predictive score
# ------------------------------------------------------------

p_lps = plot_horizon_metric(
    :mean_LPS,
    "LPS",
    "LPS_by_horizon";
    legend = false
)

# ------------------------------------------------------------
# 6.5. CRPS
# ------------------------------------------------------------

p_crps = plot_horizon_metric(
    :CRPS_MW,
    "CRPS (MW)",
    "CRPS_by_horizon";
    legend = false
)

# ------------------------------------------------------------
# 6.6. Coverage of 95% predictive intervals
# ------------------------------------------------------------

p_coverage95 = plot_horizon_metric(
    :Coverage95,
    "Coverage (95%)",
    "Coverage95_by_horizon";
    factor = 100.0,
    nominal = 95,
    ylims = (0,100),
    legend = :bottomright
)

# ------------------------------------------------------------
# 6.7. Width of 95% predictive intervals
# ------------------------------------------------------------

p_width95 = plot_horizon_metric(
    :Width95,
    "Interval width (MW)",
    "Width95_by_horizon";
    legend = false
)

# ------------------------------------------------------------
# 6.8. Interval score for 95% predictive intervals
# ------------------------------------------------------------

p_is95 = plot_horizon_metric(
    :IS95,
    "IS95 (MW)",
    "IS95_by_horizon";
    legend = false
)

# ------------------------------------------------------------
# 6.9. Completion
# ------------------------------------------------------------

println("\nAll horizon-specific plots saved to: ", outdir)