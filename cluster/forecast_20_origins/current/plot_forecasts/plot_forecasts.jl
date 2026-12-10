# ============================================================
# FORECAST COMPARISON AT SELECTED ORIGINS
# ============================================================

using Plots, DataFrames

selected_origins = [22, 35, 51]

palette_base = [
    colors[3],       # DSP, g=1
    colors[11],      # DSP, g=168
    colors[12]       # Gaussian, g=1
]

forecast_labels = [
    "DSP, g=1",
    "DSP, g=168",
    "Gaussian, g=1"
]

forecast_styles = [:solid, :solid, :solid]

function plot_forecast_origin(
    origin;
    show_intervals = false,
    level = 95,
    legend = :topleft,
    ylims = :auto,
    xlabel = "Forecast horizon (hours)"
)

    d_origin = all_scores[
        all_scores.origin_id .== origin, :
    ]

    @assert nrow(d_origin) == length(models) * H

    p = plot(
        xlabel = xlabel,
        ylabel = "Demand (MW)",
        title = "Origin $origin",

        xticks = 24:24:H,
        xlims = (1, H),
        ylims = ylims,

        xtickfontsize = 18,
        ytickfontsize = 18,
        xguidefontsize = 20,
        yguidefontsize = 20,
        titlefontsize = 18,

        legend = legend,
        legendfontsize = 13,
        foreground_color_legend = nothing,
        background_color_legend = nothing,

        size = (1000, 450),
        dpi = 300,
        background_color = :white,
        background_color_subplot = :white,
        grid = false,
        framestyle = :axes,

        left_margin = 5Plots.mm,
        right_margin = 5Plots.mm,
        bottom_margin = 5Plots.mm,
        top_margin = 5Plots.mm
    )

   # --------------------------------------------------------
    # Predictive intervals: shading + solid boundaries
    # --------------------------------------------------------

    if show_intervals

        for (i, m) in enumerate(models)

            d = sort(
                d_origin[d_origin.Model .== m, :],
                :horizon
            )

            lower = d[!, Symbol("lower", level)]
            upper = d[!, Symbol("upper", level)]

            # Shaded predictive interval
            plot!(
                p,
                d.horizon,
                lower;
                fillrange = upper,
                fillalpha = 0.15,
                fillcolor = palette_base[i],
                linealpha = 0,
                label = ""
            )

            # Lower boundary
            plot!(
                p,
                d.horizon,
                lower;
                color = palette_base[i],
                linestyle = :solid,
                linewidth = 0.8,
                linealpha = 0.85,
                label = ""
            )

            # Upper boundary
            plot!(
                p,
                d.horizon,
                upper;
                color = palette_base[i],
                linestyle = :solid,
                linewidth = 0.8,
                linealpha = 0.85,
                label = ""
            )

        end

    end

    # --------------------------------------------------------
    # Actual observations
    # --------------------------------------------------------

    d_actual = sort(
        d_origin[d_origin.Model .== models[1], :],
        :horizon
    )

    plot!(
        p,
        d_actual.horizon,
        d_actual.actual;
        color = :black,
        linewidth = 2.5,
        linestyle = :solid,
        label = "Observed"
    )

    # --------------------------------------------------------
    # Median forecasts
    # --------------------------------------------------------

    for (i, m) in enumerate(models)

        d = sort(
            d_origin[d_origin.Model .== m, :],
            :horizon
        )

        @assert d.horizon == collect(1:H)

        plot!(
            p,
            d.horizon,
            d.median;
            color = palette_base[i],
            linewidth = 2.2,
            linestyle = forecast_styles[i],
            label = forecast_labels[i]
        )

    end

    return p

end

p21 = plot_forecast_origin(21)

p36 = plot_forecast_origin(36)

p52 = plot_forecast_origin(52)

display(p21)
display(p36)
display(p52)

savefig(p21, joinpath(outdir, "Forecast_origin21.pdf"))
savefig(p36, joinpath(outdir, "Forecast_origin36.pdf"))
savefig(p52, joinpath(outdir, "Forecast_origin52.pdf"))

# Common y-axis limits

d_selected = all_scores[
    in.(all_scores.origin_id, Ref(selected_origins)), :
]

ymin = min(
    minimum(d_selected.actual),
    minimum(d_selected.median)
)

ymax = max(
    maximum(d_selected.actual),
    maximum(d_selected.median)
)

padding = 0.05 * (ymax - ymin)

common_ylims = (
    ymin - padding,
    ymax + padding
)

# Individual panels

p21 = plot_forecast_origin(
    21;
    legend = :topleft,
    ylims = common_ylims,
    xlabel = ""
)

p36 = plot_forecast_origin(
    36;
    legend = false,
    ylims = common_ylims,
    xlabel = ""
)

p52 = plot_forecast_origin(
    52;
    legend = false,
    ylims = common_ylims
)

# Combined figure

p_combined = plot(
    p21, p36, p52;
    layout = (3, 1),
    size = (1100, 1200),
    dpi = 300
)

display(p_combined)

savefig(
    p_combined,
    joinpath(outdir, "Forecast_comparison_three_origins.pdf")
)

p21_PI = plot_forecast_origin(
    21;
    show_intervals = true,
    level = 95
)

p36_PI = plot_forecast_origin(
    36;
    show_intervals = true,
    level = 95
)

p52_PI = plot_forecast_origin(
    52;
    show_intervals = true,
    level = 95
)

display(p21_PI)
display(p36_PI)
display(p52_PI)

p_combined_PI = plot(
    p21_PI, p36_PI, p52_PI;
    layout = (3, 1),
    size = (1100, 1200),
    dpi = 300
)

savefig(
    p_combined_PI,
    joinpath(outdir, "Forecast_comparison_three_origins_PI95.pdf")
)

colors