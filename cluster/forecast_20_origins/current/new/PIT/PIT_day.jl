using DataFrames, Statistics, Plots, CSV

# ============================================================
# 1. SETTINGS
# ============================================================

models_pit = [
    "TV-SAR(2,3,3), DSP, g=1",
    "TV-SAR(2,3,3), DSP, g=168",
    "TV-SAR(2,3,3), Gaussian, g=1"
]

labels_pit = [
    "DSP, g=1",
    "DSP, g=168",
    "Gaussian, g=1"
]

palette_pit = [
    colors[3],
    colors[14],
    colors[15]
]

# Assign forecast day
all_pit.forecast_day = cld.(all_pit.horizon, 24)

# ============================================================
# 2. PIT HISTOGRAMS BY FORECAST DAY
# ============================================================

pit_day_plots = []

for day in 1:7

    h_start = (day - 1) * 24 + 1
    h_end = day * 24

    for (j, model) in enumerate(models_pit)

        d = all_pit[
            (all_pit.Model .== model) .&
            (all_pit.forecast_day .== day), :
        ]

        @assert nrow(d) == 32 * 24

        p = histogram(
            d.PIT_unfiltered;
            bins = 0:0.1:1,
            normalize = :pdf,
            color = palette_pit[j],
            alpha = 0.8,
            linecolor = :white,
            label = false,
            title = day == 1 ? labels_pit[j] : "",
            xlabel = day == 7 ? "PIT" : "",
            ylabel = j == 1 ? "h = $h_start – $h_end" : "",
            xlims = (0, 1),
            xticks = 0:0.2:1,
            widen = false,
            grid = false,
            tickfontsize = 9,
            guidefontsize = 10,
            titlefontsize = 12
        )

        hline!(
            p, [1.0];
            color = :black,
            linestyle = :dash,
            linewidth = 1.5,
            label = false
        )

        push!(pit_day_plots, p)

    end
end

# Common vertical axis limits
ymax_pit_day = maximum(
    ylims(p)[2] for p in pit_day_plots
)

for p in pit_day_plots
    ylims!(p, (0, ymax_pit_day * 1.05))
end

p_pit_by_day = plot(
    pit_day_plots...;
    layout = (7, 3),
    size = (1100, 1500),
    margin = 3Plots.mm
)

display(p_pit_by_day)

savefig(
    p_pit_by_day,
    joinpath(outdir, "PIT_by_forecast_day.pdf")
)