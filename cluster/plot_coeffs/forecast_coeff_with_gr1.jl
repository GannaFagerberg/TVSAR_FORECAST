using Statistics, Plots

function plot_coefficient_bands(coeff, k, j, ylabel_text)

    # coeff: H × K × N
    # k: coefficient index
    # j: selected extreme trajectory

    H, K, N = size(coeff)

    @assert 1 <= k <= K
    @assert 1 <= j <= N

    horizons = 1:H

    # ========================================================
    # POINTWISE QUANTILES
    # ========================================================

    q025 = [quantile(vec(coeff[h, k, :]), 0.025) for h in horizons]
    q05  = [quantile(vec(coeff[h, k, :]), 0.05)  for h in horizons]
    q10  = [quantile(vec(coeff[h, k, :]), 0.10)  for h in horizons]

    med  = [median(vec(coeff[h, k, :])) for h in horizons]

    q90  = [quantile(vec(coeff[h, k, :]), 0.90)  for h in horizons]
    q95  = [quantile(vec(coeff[h, k, :]), 0.95)  for h in horizons]
    q975 = [quantile(vec(coeff[h, k, :]), 0.975) for h in horizons]

    # ========================================================
    # VALIDATE INTERVALS
    # ========================================================

    @assert all(q025 .<= med) && all(med .<= q975)
    @assert all(q05  .<= med) && all(med .<= q95)
    @assert all(q10  .<= med) && all(med .<= q90)

    # ========================================================
    # PLOT 95% CREDIBLE INTERVAL
    # ========================================================

    p = plot(
        horizons,
        q025;
        ribbon = (zeros(H), q975 .- q025),
        fillalpha = 0.15,
        color = :blue,
        linewidth = 0,
        label = "95%",
        ylabel = ylabel_text,
        grid = false,
        framestyle = :axes,
        background_color = :white
    )

    # ========================================================
    # 90% CREDIBLE INTERVAL
    # ========================================================

    plot!(
        p,
        horizons,
        q05;
        ribbon = (zeros(H), q95 .- q05),
        fillalpha = 0.25,
        color = :blue,
        linewidth = 0,
        label = "90%"
    )

    # ========================================================
    # 80% CREDIBLE INTERVAL
    # ========================================================

    plot!(
        p,
        horizons,
        q10;
        ribbon = (zeros(H), q90 .- q10),
        fillalpha = 0.35,
        color = :blue,
        linewidth = 0,
        label = "80%"
    )

    # ========================================================
    # POSTERIOR MEDIAN
    # ========================================================

    plot!(
        p,
        horizons,
        med;
        color = :blue,
        linewidth = 2,
        label = "Median"
    )

    # ========================================================
    # SELECTED EXTREME TRAJECTORY
    # ========================================================

    plot!(
        p,
        horizons,
        vec(coeff[:, k, j]);
        color = :red,
        linewidth = 2,
        label = "Extreme trajectory"
    )

    return p
end

labels = [
    L"\beta_t",
    L"\phi_{1,t}",
    L"\Phi_{1,t}^{(24)}",
    L"\Phi_{2,t}^{(24)}",
    L"\Phi_{1,t}^{(168)}",
    L"\Phi_{2,t}^{(168)}",
    L"\Phi_{3,t}^{(168)}"
]

panels = [
    plot_coefficient_bands(coeff, k, j, labels[k])
    for k in 1:7
]

p_all = plot(
    panels...;
    layout = (7, 1),
    size = (950, 1400),
    link = :x,
    legend = false,
    margin = 5Plots.mm
)

display(p_all)