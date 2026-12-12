seasonal_mean_post = seasonal_SV ? SAR_res[end-1] : SAR_res[end]

β_mean_post = seasonal_mean_post.β_post
α_mean_post = seasonal_mean_post.α_post
coef_post   = seasonal_mean_post.coef_post

@show size(SAR_res[1])
@show size(β_mean_post)
@show size(α_mean_post)
@show size(coef_post)

B_mean = reference_mean_basis(1:length(Y), period_mean, K_mean)

m_hat = B_mean * vec(mean(coef_post; dims=2))

plot(timestamp_train, x_train; label="Observed data", alpha=0.4)
plot!(timestamp_train, m_hat; label="Deterministic mean", lw=3)

plot(timestamp_train, x_train .- m_hat; label="Deviations from deterministic mean")

#include(raw"C:\Users\Anna Fagerberg\JuliaPackages\TVSAR_FORECAST\test\test_reference_mean.jl")


@show cfg.seasonal_mean
@show modelSettings.seasonal_mean
@show algoSettings.INTERCEPT
@show size(SAR_res[1])
@show length(SAR_res)
@show typeof(SAR_res[end])


B_mean = reference_mean_basis(1:length(Y), period_mean, K_mean)

m_draws = B_mean * coef_post

m_hat = vec(mean(m_draws; dims=2))

m_lower = [quantile(row, 0.025) for row in eachrow(m_draws)]
m_upper = [quantile(row, 0.975) for row in eachrow(m_draws)]

plot(timestamp_train, x_train; label="Observed data", alpha=0.25)

plot!(timestamp_train, m_hat;
    ribbon=(m_hat .- m_lower, m_upper .- m_hat),
    label="Deterministic mean",
    lw=2, fillalpha=0.25)


    m_draws_MW = exp.((m_draws .+ train_mean) .* sd)

m_median_MW = [median(row) for row in eachrow(m_draws_MW)]
m_lower_MW  = [quantile(row, 0.025) for row in eachrow(m_draws_MW)]
m_upper_MW  = [quantile(row, 0.975) for row in eachrow(m_draws_MW)]

plot(timestamp_train, y_train; label="Observed demand", alpha=0.2, ylabel="Demand (MW)")

plot!(timestamp_train, m_median_MW;
    ribbon=(m_median_MW .- m_lower_MW, m_upper_MW .- m_median_MW),
    label="Deterministic reference demand",
    lw=2, fillalpha=0.25)

B_year = reference_mean_basis(1:period_mean, period_mean, K_mean)

m_year = B_year * coef_post

peak_to_trough = vec(maximum(m_year; dims=1) .- minimum(m_year; dims=1))

relative_increase = 100 .* expm1.(sd .* peak_to_trough)

@show quantile(peak_to_trough, [0.025, 0.5, 0.975])
@show quantile(relative_increase, [0.025, 0.5, 0.975])