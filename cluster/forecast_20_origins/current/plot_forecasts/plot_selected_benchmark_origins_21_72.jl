# ============================================================
# FORECAST COMPARISON AT SELECTED ORIGINS
# OVERLAID FORECASTS FOR TV-SAR, PROPHET AND MSARIMA
# ============================================================

using Plots, DataFrames

# ------------------------------------------------------------
# 1. Selected origins and models
# ------------------------------------------------------------

selected_origins = [23, 25, 54]
#selected_origins = [58, 39, 28]

origin_titles = Dict(
    58 => "Easy period (origin 58)",
    39 => "Moderately difficult period (origin 39)",
    28 => "Difficult period (origin 28)"
)

selected_models = [
    "TV-SAR(2,3,3)",
    "Prophet(4,3,10)",
    only(filter(m -> startswith(m, "MSARIMA"), models))
]

plot_labels = [
    "TV-SAR(2,3,3)",
    "Prophet(4,3,10)",
    "MSARIMA"
]

palette_selected = [
    colors[3],    # TV-SAR
    colors[2],   # Prophet
    colors[1]    # MSARIMA
]

line_styles = [:solid, :solid, :solid]

@assert length(selected_models) == length(plot_labels) ==
        length(palette_selected) == length(line_styles)

# ------------------------------------------------------------
# 2. Plot defaults
# ------------------------------------------------------------

default(
    background_color = :white,
    background_color_subplot = :white,
    grid = false,
    linewidth = 2.2,
    dpi = 300,
    xtickfontsize = 22,
    ytickfontsize = 22,
    xguidefontsize = 22,
    yguidefontsize = 22,
    legendfontsize = 16,
    margin = 5Plots.mm,
    framestyle = :axes
)

# ------------------------------------------------------------
# 3. Common y-axis limits
# ------------------------------------------------------------

function compute_common_ylims(origins; include_intervals=false, level=95)

    d = all_scores[
        in.(all_scores.origin_id, Ref(origins)) .&
        in.(all_scores.Model, Ref(selected_models)),
        :
    ]

    vals = vcat(d.actual, d.median)

    if include_intervals
        vals = vcat(
            vals,
            d[!, Symbol("lower", level)],
            d[!, Symbol("upper", level)]
        )
    end

    ymin, ymax = extrema(vals)
    padding = 0.05 * (ymax - ymin)

    return (ymin - padding, ymax + padding)

end

common_ylims_median = compute_common_ylims(
    selected_origins;
    include_intervals = false
)

common_ylims_PI = compute_common_ylims(
    selected_origins;
    include_intervals = true,
    level = 95
)

# ------------------------------------------------------------
# 4. Plot one selected origin
# ------------------------------------------------------------

function plot_forecast_origin_overlay(
    origin;
    show_intervals = false,
    level = 95,
    legend = :topleft,
    ylims = :auto,
    xlabel = "Forecast horizon (hours)"
)

    d_origin = all_scores[
        (all_scores.origin_id .== origin) .&
        in.(all_scores.Model, Ref(selected_models)),
        :
    ]

    @assert nrow(d_origin) == length(selected_models) * H

    p = plot(
        xlabel = xlabel,
        ylabel = "Demand (MW)",
        title = origin_titles[origin],

        xticks = 24:24:H,
        xlims = (1, H),
        ylims = ylims,
        yformatter = :plain,

        xtickfontsize = 22,
        ytickfontsize = 22,
        xguidefontsize = 22,
        yguidefontsize = 22,
        legendfontsize = 16,
        titlefontsize = 20,

        legend = legend,
        foreground_color_legend = nothing,
        background_color_legend = nothing,

        size = (1000, 350),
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
    # Actual observations
    # --------------------------------------------------------

    d_actual = sort(
        d_origin[d_origin.Model .== selected_models[1], :],
        :horizon
    )

    plot!(
        p,
        d_actual.horizon,
        d_actual.actual;
        color = :black,
        linewidth = 2.6,
        linestyle = :solid,
        label = "Observed"
    )

    # --------------------------------------------------------
    # Forecasts
    # --------------------------------------------------------

    for (i, m) in enumerate(selected_models)

        d = sort(
            d_origin[d_origin.Model .== m, :],
            :horizon
        )

        @assert d.horizon == collect(1:H)

        # 95% predictive interval boundaries
        if show_intervals

            lower = d[!, Symbol("lower", level)]
            upper = d[!, Symbol("upper", level)]

            plot!(
                p,
                d.horizon,
                lower;
                color = palette_selected[i],
                linestyle = :solid,
                linewidth = 1.0,
                linealpha = 0.9,
                label = ""
            )

            plot!(
                p,
                d.horizon,
                upper;
                color = palette_selected[i],
                linestyle = :solid,
                linewidth = 1.0,
                linealpha = 0.9,
                label = ""
            )

        end

        # Median forecast
        plot!(
            p,
            d.horizon,
            d.median;
            color = palette_selected[i],
            linewidth = 2.2,
            linestyle = line_styles[i],
            label = plot_labels[i]
        )

    end

    return p

end

# ------------------------------------------------------------
# 5. FIGURE 1: MEDIAN FORECASTS ONLY
# ------------------------------------------------------------

p58_med = plot_forecast_origin_overlay(
    58;
    show_intervals = false,
    legend = :topleft,
    ylims = common_ylims_median,
    xlabel = ""
)

p39_med = plot_forecast_origin_overlay(
    39;
    show_intervals = false,
    legend = false,
    ylims = common_ylims_median,
    xlabel = ""
)

p28_med = plot_forecast_origin_overlay(
    28;
    show_intervals = false,
    legend = false,
    ylims = common_ylims_median,
    xlabel = "Forecast horizon (hours)"
)

p_combined_median = plot(
    p58_med, p39_med, p28_med;
    layout = (3, 1),
    size = (1100, 1200),
    dpi = 300
)

display(p_combined_median)

savefig(
    p_combined_median,
    joinpath(outdir, "Forecast_comparison_selected_origins_medians.pdf")
)

# ------------------------------------------------------------
# 6. FIGURE 2: MEDIANS + 95% PREDICTIVE INTERVALS
# ------------------------------------------------------------

p58_pi = plot_forecast_origin_overlay(
    58;
    show_intervals = true,
    level = 95,
    legend = :topleft,
    ylims = common_ylims_PI,
    xlabel = ""
)

p39_pi = plot_forecast_origin_overlay(
    39;
    show_intervals = true,
    level = 95,
    legend = false,
    ylims = common_ylims_PI,
    xlabel = ""
)

p28_pi = plot_forecast_origin_overlay(
    28;
    show_intervals = true,
    level = 95,
    legend = false,
    ylims = common_ylims_PI,
    xlabel = "Forecast horizon (hours)"
)

p_combined_pi = plot(
    p58_pi, p39_pi, p28_pi;
    layout = (3, 1),
    size = (1100, 1200),
    dpi = 300
)

display(p_combined_pi)

savefig(
    p_combined_pi,
    joinpath(outdir, "Forecast_comparison_selected_origins_PI95.pdf")
)

println("\nSelected-origin forecast plots saved to: ", outdir)

# ============================================================
# 7. FIGURE 3: TV-SAR VS PROPHET ONLY
# ============================================================

selected_models_tp = [
    "TV-SAR(2,3,3)",
    "Prophet(4,3,10)"
]

plot_labels_tp = [
    "TV-SAR(2,3,3)",
    "Prophet(4,3,10)"
]

palette_tp = [
    colors[3],    # TV-SAR
    colors[2]    # Prophet
]

line_styles_tp = [:solid, :solid]

function compute_common_ylims_tp(origins; include_intervals=false, level=95)

    d = all_scores[
        in.(all_scores.origin_id, Ref(origins)) .&
        in.(all_scores.Model, Ref(selected_models_tp)),
        :
    ]

    vals = vcat(d.actual, d.median)

    if include_intervals
        vals = vcat(
            vals,
            d[!, Symbol("lower", level)],
            d[!, Symbol("upper", level)]
        )
    end

    ymin, ymax = extrema(vals)
    padding = 0.05 * (ymax - ymin)

    return (ymin - padding, ymax + padding)

end

function plot_forecast_origin_overlay_tp(
    origin;
    show_intervals = false,
    level = 95,
    legend = :topleft,
    ylims = :auto,
    xlabel = "Forecast horizon (hours)"
)

    d_origin = all_scores[
        (all_scores.origin_id .== origin) .&
        in.(all_scores.Model, Ref(selected_models_tp)),
        :
    ]

    @assert nrow(d_origin) == length(selected_models_tp) * H

    p = plot(
        xlabel = xlabel,
        ylabel = "Demand (MW)",
        title = origin_titles[origin],

        xticks = 24:24:H,
        xlims = (1, H),
        ylims = ylims,
        yformatter = :plain,

     
        xtickfontsize = 22,
        ytickfontsize = 22,
        xguidefontsize = 22,
        yguidefontsize = 22,
        legendfontsize = 16,
        titlefontsize = 20,

        legend = legend,
        foreground_color_legend = nothing,
        background_color_legend = nothing,

        size = (1000, 350),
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

    # Observed
    d_actual = sort(
        d_origin[d_origin.Model .== selected_models_tp[1], :],
        :horizon
    )

    plot!(
        p,
        d_actual.horizon,
        d_actual.actual;
        color = :black,
        linewidth = 2.6,
        linestyle = :solid,
        label = "Observed"
    )

    # Forecasts
    for (i, m) in enumerate(selected_models_tp)

        d = sort(
            d_origin[d_origin.Model .== m, :],
            :horizon
        )

        @assert d.horizon == collect(1:H)

        if show_intervals

            lower = d[!, Symbol("lower", level)]
            upper = d[!, Symbol("upper", level)]

            plot!(
                p,
                d.horizon,
                lower;
                color = palette_tp[i],
                linestyle = :solid,
                linewidth = 1.0,
                linealpha = 0.9,
                label = ""
            )

            plot!(
                p,
                d.horizon,
                upper;
                color = palette_tp[i],
                linestyle = :solid,
                linewidth = 1.0,
                linealpha = 0.9,
                label = ""
            )

        end

        plot!(
            p,
            d.horizon,
            d.median;
            color = palette_tp[i],
            linewidth = 2.2,
            linestyle = line_styles_tp[i],
            label = plot_labels_tp[i]
        )

    end

    return p

end

# Common y-limits for TV-SAR + Prophet only
common_ylims_median_tp = compute_common_ylims_tp(
    selected_origins;
    include_intervals = false
)

common_ylims_PI_tp = compute_common_ylims_tp(
    selected_origins;
    include_intervals = true,
    level = 95
)

# 7.1 Medians only
p58_tp_med = plot_forecast_origin_overlay_tp(
    58;
    show_intervals = false,
    legend = :topleft,
    ylims = common_ylims_median_tp,
    xlabel = ""
)

p39_tp_med = plot_forecast_origin_overlay_tp(
    39;
    show_intervals = false,
    legend = false,
    ylims = common_ylims_median_tp,
    xlabel = ""
)

p28_tp_med = plot_forecast_origin_overlay_tp(
    28;
    show_intervals = false,
    legend = false,
    ylims = common_ylims_median_tp,
    xlabel = "Forecast horizon (hours)"
)

p_combined_tp_med = plot(
    p58_tp_med, p39_tp_med, p28_tp_med;
    layout = (3, 1),
    size = (1100, 1200),
    dpi = 300
)

display(p_combined_tp_med)

savefig(
    p_combined_tp_med,
    joinpath(outdir, "Forecast_comparison_selected_origins_TVSAR_Prophet_medians.pdf")
)

# 7.2 Medians + 95% predictive intervals
p58_tp_pi = plot_forecast_origin_overlay_tp(
    58;
    show_intervals = true,
    level = 95,
    legend = :topleft,
    ylims = common_ylims_PI_tp,
    xlabel = ""
)

p39_tp_pi = plot_forecast_origin_overlay_tp(
    39;
    show_intervals = true,
    level = 95,
    legend = false,
    ylims = common_ylims_PI_tp,
    xlabel = ""
)

p28_tp_pi = plot_forecast_origin_overlay_tp(
    28;
    show_intervals = true,
    level = 95,
    legend = false,
    ylims = common_ylims_PI_tp,
    xlabel = "Forecast horizon (hours)"
)

p_combined_tp_pi = plot(
    p58_tp_pi, p39_tp_pi, p28_tp_pi;
    layout = (3, 1),
    size = (1100, 1200),
    dpi = 300
)

display(p_combined_tp_pi)

savefig(
    p_combined_tp_pi,
    joinpath(outdir, "Forecast_comparison_selected_origins_TVSAR_Prophet_PI95.pdf")
)