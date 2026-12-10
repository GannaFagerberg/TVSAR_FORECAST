# ============================================================
# GLOBAL PIT HISTOGRAMS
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

pit_plots = []

for (j, model) in enumerate(models_pit)

    d_pit = all_pit[all_pit.Model .== model, :]

    p = histogram(
        d_pit.PIT_unfiltered;
        bins = 0:0.05:1,
        normalize = :pdf,
        color = palette_pit[j],
        alpha = 0.8,
        linecolor = :white,
        label = false,
        title = labels_pit[j],
        xlabel = "PIT",
        ylabel = "Density",
        xlims = (0, 1),
        xticks = 0:0.2:1,
        widen = false,
        grid = false
    )

    hline!(
        p, [1.0];
        color = :black,
        linestyle = :dash,
        linewidth = 1.5,
        label = false
    )

    push!(pit_plots, p)

end

# Common vertical axis across all three panels
ymax_pit = maximum(ylims(p)[2] for p in pit_plots)

for p in pit_plots
    ylims!(p, (0, ymax_pit * 1.05))
end

p_global_pit = plot(
    pit_plots...;
    layout = (1, 3),
    size = (1100, 350),
    margin = 4Plots.mm
)

display(p_global_pit)

savefig(
    p_global_pit,
    joinpath(outdir, "PIT_global_unfiltered.pdf")
)


pit_summary = combine(
    groupby(all_pit, :Model),

    :PIT_unfiltered => mean => :Mean_PIT,
    :PIT_unfiltered => var => :Var_PIT,

    :PIT_unfiltered =>
        (x -> mean(x .< 0.025)) => :Lower025,

    :PIT_unfiltered =>
        (x -> mean(x .> 0.975)) => :Upper975,

    :PIT_unfiltered =>
        (x -> mean(x .< 0.05)) => :Lower05,

    :PIT_unfiltered =>
        (x -> mean(x .> 0.95)) => :Upper95,

    :PIT_unfiltered =>
        (x -> mean(0.25 .<= x .<= 0.75)) => :Central50
)

display(pit_summary)