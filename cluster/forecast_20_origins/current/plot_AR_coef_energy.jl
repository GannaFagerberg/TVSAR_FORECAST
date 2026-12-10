using JLD2

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\ESTIMATION"
DIR = joinpath(results_dir, "SAR233")

files = sort(filter(
    f -> endswith(f, ".jld2"),
    readdir(DIR; join=true)
))

println("Number of estimation files: ", length(files))
foreach(println, files)

using JLD2

files = sort(filter(
    f -> endswith(f, ".jld2"),
    readdir(DIR; join=true)
))

println("Number of estimation files: ", length(files))
foreach(println, files)

### Load
file = files[48]

println("Loading: ", file)

res = load(file)

for k in sort(collect(keys(res)))

    println(k, " => ", typeof(res[k]))

    if res[k] isa AbstractArray
        println("    Dimensions: ", size(res[k]))
    else
        println("    Value: ", res[k])
    end

end

######################

using Dates
using Statistics
using StatsBase
using Plots
using LaTeXStrings

# Historical posterior trajectories
theta_history = res["theta_history"]

# Model specification
p1 = res["p1"]
s1 = res["season"]

INTERCEPT = true
startcol = 2
model_type = :SAR

# Grouping
nPerGroup_fit = res["nPerGroup"]

T_group = size(theta_history, 1)
nDraws = size(theta_history, 3)

# Reconstruct historical hourly timestamps
timestamp_train = collect(
    res["train_start"]:Hour(1):res["train_end"]
)

@assert length(timestamp_train) == length(res["x_train"])
@assert length(timestamp_train) == T_group * nPerGroup_fit
@assert size(theta_history, 2) == 1 + sum(p1)

# Midpoint of each estimation group
idx_group = [
    (g - 1) * nPerGroup_fit + 1 + fld(nPerGroup_fit - 1, 2)
    for g in 1:T_group
]

time_group = timestamp_train[idx_group]

@show p1
@show s1
@show size(theta_history)
@show first(time_group)
@show last(time_group)

# ============================================================
# Plotting settings
# ============================================================

Plots.reset_defaults()

default(
    background_color = :white,
    background_color_subplot = :white,
    framestyle = :axes,
    grid = false,
    xaxis = true,
    yaxis = true,
    size = (650, 450),
    dpi = 300,
    linewidth = 2.2,
    tickfontsize = 18,
    xguidefontsize = 20,
    yguidefontsize = 20,
    legendfontsize = 12,
    legend = :topright,
    margin = 5Plots.mm
)

# Numerical x-coordinates
xindex_group = collect(1:T_group)

# Annual date ticks
tick_years = year(first(time_group)):year(last(time_group))

tick_dates = [DateTime(y, 1, 1) for y in tick_years]

# Keep only dates within the estimation period
tick_dates = filter(
    d -> first(time_group) <= d <= last(time_group),
    tick_dates
)

# Find the closest estimation group to each annual tick
tick_positions = [
    argmin(abs.(Dates.value.(time_group .- d)))
    for d in tick_dates
]

xticks_custom = (
    tick_positions,
    string.(year.(tick_dates))
)

ztrans = "partials"

summarize_and_plot_t(
    theta_history[:, 1:1, :];
    ylim = (-0.01, 0.01),
    prefix = "Intercept",
    xindex = xindex_group,
    xticks = xticks_custom
)

plot!(
    xlims = (1, T_group),
    xticks = xticks_custom,
    xaxis = true,
    xtickfontsize = 20,
    ytickfontsize = 20
)

###################
# Regular AR block
###################

p_reg = p1[1]

trans_AR_reg = transform_theta(
    theta_history[:, startcol:(startcol + p_reg - 1), :],
    ztrans = ztrans,
    negative_signs = true
)

for j in 1:p_reg

    summarize_and_plot_t(
        trans_AR_reg[:, j:j, :];
        ylim = (-1, 2),
        prefix = latexstring("\\phi_{$j,t}"),
        xindex =  xindex_group,
        xticks = xticks_custom
    )
    plot!(
        xlims = (1, T_group),
        xticks = xticks_custom,
        xaxis = true,
        xtickfontsize = 20,
        ytickfontsize = 20
    )

    display(Plots.current())

end


###################
# Seasonal AR block
###################
seasonal_startcol = startcol + p1[1]

for k in 2:length(s1)

    p_seas = p1[k]
    s = s1[k]

    cols = seasonal_startcol:(
        seasonal_startcol + p_seas - 1
    )

    trans_AR_seas = transform_theta(
        theta_history[:, cols, :],
        ztrans = ztrans,
        negative_signs = true
    )

    for j in 1:p_seas

        summarize_and_plot_t(
            trans_AR_seas[:, j:j, :];
            ylim = (-1, 1),
            prefix = latexstring("\\Phi_{$j,t}^{($s)}"),
            xindex = time_group,
            xticks = xticks_custom
        )

        plot!(
            xlims = (1, T_group),
            xticks = xticks_custom,
            xaxis = true,
            xtickfontsize = 20,
            ytickfontsize = 20
        )

      

    end

    #display(Plots.current())

    seasonal_startcol += p_seas

end

