using JLD2
using Dates
using Statistics
using StatsBase
using Plots
using LaTeXStrings

file = joinpath(
    homedir(),
    "Desktop",
    "origin_0029.jld2"
)

res = load(file)

for k in sort(collect(keys(res)))

    println(k, " => ", typeof(res[k]))

    if res[k] isa AbstractArray
        println("    Dimensions: ", size(res[k]))
    else
        println("    Value: ", res[k])
    end

end

@show haskey(res, "theta_history")
@show haskey(res, "h_history")
@show haskey(res, "h_sv_history")
@show haskey(res, "sigma_e_history")

# Model specification
p1 = res["p"]
s1 = res["season"]

INTERCEPT = true
startcol = 2
model_type = :SAR

ztrans = res["ztrans"]

nPerGroup_fit = res["nPerGroup"]

# Historical observation volatility
sigma_e_history = res["sigma_e_post"]

T_all = size(sigma_e_history, 1)
nDraws = size(sigma_e_history, 2)

# Monthly timestamps
timestamp_train = collect(
    Date(res["train_start"]):Month(1):Date(res["train_end"])
)

@assert length(timestamp_train) == T_all

T_group = div(T_all, nPerGroup_fit)

idx_group = [
    (g - 1) * nPerGroup_fit + 1 +
    fld(nPerGroup_fit - 1, 2)
    for g in 1:T_group
]

time_group = timestamp_train[idx_group]

xindex_group = collect(1:T_group)

@show p1
@show s1
@show nPerGroup_fit
@show T_group
@show nDraws
@show first(timestamp_train)
@show last(timestamp_train)

Plots.reset_defaults()

default(
    background_color = :white,
    background_color_subplot = :white,
    framestyle = :axes,
    grid = false,
    xaxis = true,
    yaxis = true,
    size = (850, 450),
    dpi = 300,
    linewidth = 2.2,
    tickfontsize = 18,
    xguidefontsize = 20,
    yguidefontsize = 20,
    legendfontsize = 12,
    legend = :topleft,
    margin = 5Plots.mm
)

tick_years = 1980:5:2020

tick_dates = [
    Date(y, 1, 1) for y in tick_years
]

tick_positions = [
    argmin(abs.(Dates.value.(time_group .- dt)))
    for dt in tick_dates
]

xticks_custom = (
    tick_positions,
    string.(year.(tick_dates))
)

sigma_history_3d = reshape(
    sigma_e_history,
    T_all,
    1,
    nDraws
)

summarize_and_plot_t(
    sigma_history_3d;
    prefix = latexstring("\\sigma_{e,t}"),
    xindex = xindex_group,
    xticks = xticks_custom
)

plot!(
    xlims = (1, T_group),
    xticks = xticks_custom,
    xtickfontsize = 16,
    ytickfontsize = 18
)

display(Plots.current())

hstar_history = 2 .* log.(sigma_e_history)

hstar_history_3d = reshape(
    hstar_history,
    T_all,
    1,
    nDraws
)

summarize_and_plot_t(
    hstar_history_3d;
    prefix = latexstring("h_t^*"),
    xindex = xindex_group,
    xticks = xticks_custom
)

plot!(
    xlims = (1, T_group),
    xticks = xticks_custom,
    xtickfontsize = 16,
    ytickfontsize = 18
)

display(Plots.current())


idx_zoom = findall(
    timestamp_train .>= Date(2015, 1, 1)
)

time_zoom = timestamp_train[idx_zoom]

xindex_zoom = collect(1:length(idx_zoom))

tick_dates_zoom = [
    Date(y, 1, 1) for y in 2015:2020
]

tick_positions_zoom = [
    argmin(abs.(Dates.value.(time_zoom .- dt)))
    for dt in tick_dates_zoom
]

xticks_zoom = (
    tick_positions_zoom,
    string.(year.(tick_dates_zoom))
)

summarize_and_plot_t(
    sigma_history_3d[idx_zoom, :, :];
    prefix = latexstring("\\sigma_{e,t}"),
    xindex = xindex_zoom,
    xticks = xticks_zoom
)

plot!(
    xlims = (1, length(idx_zoom)),
    xticks = xticks_zoom,
    title = "Observation volatility: 2015–2020"
)

display(Plots.current())


theta_history = res["theta_history"]

@assert size(theta_history, 1) == T_group
@assert size(theta_history, 2) == 1 + sum(p1)
@assert size(theta_history, 3) == nDraws

@show size(theta_history)

summarize_and_plot_t(
    theta_history[:, 1:1, :];
    prefix = "Intercept",
    xindex = xindex_group,
    xticks = xticks_custom
)

plot!(
    xlims = (1, T_group),
    xticks = xticks_custom,
    xtickfontsize = 16,
    ytickfontsize = 18
)

display(Plots.current())


p_reg = p1[1]

trans_AR_reg = transform_theta(
    theta_history[
        :,
        startcol:(startcol + p_reg - 1),
        :
    ];
    ztrans = ztrans,
    negative_signs = true
)

for j in 1:p_reg

    summarize_and_plot_t(
        trans_AR_reg[:, j:j, :];
        ylim = (-1, 1),
        prefix = latexstring("\\phi_{$j,t}"),
        xindex = xindex_group,
        xticks = xticks_custom
    )

    plot!(
        xlims = (1, T_group),
        xticks = xticks_custom,
        xtickfontsize = 16,
        ytickfontsize = 18
    )

    display(Plots.current())

end


seasonal_startcol = startcol + p1[1]

for k in 2:length(p1)

    p_seas = p1[k]
    s = s1[k]

    cols = seasonal_startcol:(
        seasonal_startcol + p_seas - 1
    )

    trans_AR_seas = transform_theta(
        theta_history[:, cols, :];
        ztrans = ztrans,
        negative_signs = true
    )

    for j in 1:p_seas

        summarize_and_plot_t(
            trans_AR_seas[:, j:j, :];
            prefix = latexstring("\\Phi_{$j,t}^{($s)}"),
            xindex = xindex_group,
            xticks = xticks_custom
        )

        plot!(
            xlims = (1, T_group),
            xticks = xticks_custom,
            xtickfontsize = 16,
            ytickfontsize = 18
        )

        display(Plots.current())

    end

    seasonal_startcol += p_seas

end