using JLD2
using Dates
using Statistics
using StatsBase
using Plots
using LaTeXStrings
using Printf

# ============================================================
# DIRECTORY AND SELECTED ORIGINS
# ============================================================

results_dir = raw"C:\Users\Anna Fagerberg\Desktop\results\ESTIMATION"

DIR = joinpath(results_dir, "SAR233")

selected_origins = [1, 7, 12, 18, 24, 29, 35, 41, 46, 52]

ztrans = "partials"

# Credible interval
cred_level = 0.95
α = (1 - cred_level) / 2

# ============================================================
# PLOTTING SETTINGS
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
    legend = false,
    margin = 5Plots.mm
)

# Same colour for all origins
line_color = colors[1]
band_color = colors[1]

# Transparency
band_alpha = 0.07
line_alpha = 0.8

# ============================================================
# STORAGE FOR POSTERIOR SUMMARIES
# ============================================================

results = Dict{Int, Any}()

for origin in selected_origins

    file = joinpath(
        DIR,
        @sprintf("origin_%04d.jld2", origin)
    )

    println("Processing origin: ", origin)

    res = load(file)

    # --------------------------------------------------------
    # Historical posterior trajectories
    # --------------------------------------------------------

    theta_history = res["theta_history"]

    p1 = res["p1"]
    s1 = res["season"]

    startcol = 2
    nPerGroup_fit = res["nPerGroup"]

    T_group = size(theta_history, 1)
    nDraws = size(theta_history, 3)
    nStates = size(theta_history, 2)

    @assert res["origin_id"] == origin
    @assert nStates == 1 + sum(p1)
    @assert all(isfinite, theta_history)

    # --------------------------------------------------------
    # Transform historical latent states
    # --------------------------------------------------------

    theta_trans = similar(theta_history)

    # Intercept: no transformation
    theta_trans[:, 1:1, :] .= theta_history[:, 1:1, :]

    # --------------------------------------------------------
    # Regular AR block
    # --------------------------------------------------------

    p_reg = p1[1]

    cols = startcol:(startcol + p_reg - 1)

    theta_trans[:, cols, :] .= transform_theta(
        theta_history[:, cols, :],
        ztrans = ztrans,
        negative_signs = true
    )

    # --------------------------------------------------------
    # Seasonal AR blocks
    # --------------------------------------------------------

    seasonal_startcol = startcol + p_reg

    for k in 2:length(s1)

        p_seas = p1[k]

        cols = seasonal_startcol:(
            seasonal_startcol + p_seas - 1
        )

        theta_trans[:, cols, :] .= transform_theta(
            theta_history[:, cols, :],
            ztrans = ztrans,
            negative_signs = true
        )

        seasonal_startcol += p_seas

    end

    @assert all(isfinite, theta_trans)

    # --------------------------------------------------------
    # Posterior summaries
    # --------------------------------------------------------

    posterior_median = [
        median(theta_trans[t, j, :])
        for t in 1:T_group, j in 1:nStates
    ]

    posterior_lower = [
        quantile(theta_trans[t, j, :], α)
        for t in 1:T_group, j in 1:nStates
    ]

    posterior_upper = [
        quantile(theta_trans[t, j, :], 1 - α)
        for t in 1:T_group, j in 1:nStates
    ]

    # --------------------------------------------------------
    # Retain posterior summaries
    # --------------------------------------------------------

    results[origin] = (
        median = posterior_median,
        lower = posterior_lower,
        upper = posterior_upper,
        train_start = res["train_start"],
        train_end = res["train_end"],
        p1 = p1,
        s1 = s1,
        nPerGroup = nPerGroup_fit
    )

end

println("All selected origins processed.")

# ============================================================
# MODEL SPECIFICATION
# ============================================================

p1 = results[first(selected_origins)].p1
s1 = results[first(selected_origins)].s1

INTERCEPT = true
startcol = 2
model_type = :SAR

nPerGroup_fit = results[first(selected_origins)].nPerGroup

T_group = size(
    results[first(selected_origins)].median, 1
)

# Verify consistency across origins
for origin in selected_origins

    @assert results[origin].p1 == p1
    @assert results[origin].s1 == s1
    @assert results[origin].nPerGroup == nPerGroup_fit
    @assert size(results[origin].median, 1) == T_group

end

# ============================================================
# COMMON GROUP INDEX
# ============================================================

# Relative position within each estimation window.
# Calendar dates are deliberately disregarded.

xindex_group = collect(1:T_group)

xlims_common = (1, T_group)

# ============================================================
# OVERLAY PLOTTING FUNCTION
# ============================================================

function plot_overlay(j; prefix = "", ylim = :auto)

    p = plot(
        ylabel = prefix,
        ylims = ylim,
        xlims = xlims_common,
        xticks = false,
        xlabel = "",
        legend = false
    )

    # --------------------------------------------------------
    # First overlay all posterior credible bands
    # --------------------------------------------------------

    for origin in selected_origins

        r = results[origin]

        med = r.median[:, j]
        low = r.lower[:, j]
        upp = r.upper[:, j]

        plot!(
            p,
            xindex_group,
            med;
            ribbon = (
                med .- low,
                upp .- med
            ),
            color = line_color,
            fillcolor = band_color,
            fillalpha = band_alpha,
            linealpha = 0.0,
            label = false
        )

    end

    # --------------------------------------------------------
    # Then overlay all posterior median trajectories
    # --------------------------------------------------------

    for origin in selected_origins

        r = results[origin]

        plot!(
            p,
            xindex_group,
            r.median[:, j];
            color = line_color,
            linewidth = 2.2,
            linealpha = line_alpha,
            label = false
        )

    end

    display(p)

    return p

end

# ============================================================
# INTERCEPT
# ============================================================

p_intercept = plot_overlay(
    1;
    prefix = "Intercept",
    ylim = (-0.015, 0.05)
)

# ============================================================
# REGULAR AR BLOCK
# ============================================================

p_reg = p1[1]

p_regular = Plots.Plot[]

for j in 1:p_reg

    p = plot_overlay(
        startcol + j - 1;
        prefix = latexstring("\\phi_{$j,t}"),
        ylim = (-1, 2)
    )

    push!(p_regular, p)

end

# ============================================================
# SEASONAL AR BLOCKS
# ============================================================

seasonal_startcol = startcol + p1[1]

p_seasonal = Plots.Plot[]

for k in 2:length(s1)

    p_seas = p1[k]
    s = s1[k]

    for j in 1:p_seas

        p = plot_overlay(
            seasonal_startcol + j - 1;
            prefix = latexstring("\\Phi_{$j,t}^{($s)}"),
            ylim = (-1, 1)
        )

        push!(p_seasonal, p)

    end

    seasonal_startcol += p_seas

end

# ============================================================
# PRINT ESTIMATION DATES FOR FIGURE CAPTION
# ============================================================

println("\nSelected estimation windows:\n")

for origin in selected_origins

    r = results[origin]

    println(
        "Origin ",
        lpad(origin, 2),
        ": ",
        Date(r.train_start),
        " -- ",
        Date(r.train_end)
    )

end