using LinearAlgebra, Statistics, Plots

# ------------------------------------------------------------
# Transformation and deterministic detrending
# ------------------------------------------------------------

deterministic_trend = true

logy = log.(y_train)

T_train = length(y_train)
H       = length(y_test)

# Time index — measured in years
t_train = collect(0:(T_train - 1)) ./ 12.0
t_test  = collect(T_train:(T_train + H - 1)) ./ 12.0

# ------------------------------------------------------------
# Estimate deterministic linear trend on training data only
# ------------------------------------------------------------

X_train = hcat(ones(T_train), t_train)
X_test  = hcat(ones(H), t_test)

β_trend = X_train \ logy

if deterministic_trend
    trend_train = X_train * β_trend
    trend_test  = X_test  * β_trend
else
    trend_train = zeros(T_train)
    trend_test  = zeros(H)
end

# ------------------------------------------------------------
# Remove deterministic trend
# ------------------------------------------------------------

logy_detrended = logy .- trend_train

y_test_raw = copy(y_test)

logy_test_detrended = log.(y_test_raw) .- trend_test

plot(logy_detrended)

x=logy_detrended
y_test_centered =  logy_test_detrended

# ------------------------------------------------------------
# Centering and scaling
# ------------------------------------------------------------

# Keep the original scaling for comparability
#sd = maximum(logy)
sd = 1
 train_mean = 0

train_mean = median(logy_detrended[1:30])

x = (logy_detrended .- train_mean) ./ sd

y_test_centered = (
    logy_test_detrended .- train_mean
) ./ sd

# ------------------------------------------------------------
# Diagnostics
# ------------------------------------------------------------

@show β_trend
@show train_mean
@show sd

@show extrema(logy)
@show extrema(logy_detrended)
@show extrema(x)
@show extrema(y_test_centered)

@show std(logy)
@show std(logy_detrended)

annual_growth = 100 * expm1(β_trend[2])

@show annual_growth

plot(β_trend)

plot(time_train, x, label = "Detrended log VMT")
hline!([0.0], label = false, linestyle = :dash)



using Plots

p = plot(
    time_train, logy,
    label = "Training observations",
    color = :steelblue,
    linewidth = 1.5,
    ylabel = "Log VMT",
    xlabel = "Year",
    title = "Vehicle miles traveled — deterministic trend",
    legend = :topleft,
    size = (1100, 450)
)

plot!(
    p, time_train, trend_train,
    label = "Estimated linear trend",
    color = :red,
    linewidth = 2.5
)

plot!(
    p, time_test, log.(y_test),
    label = "Test observations",
    color = :black,
    linewidth = 1.5
)

plot!(
    p, time_test, trend_test,
    label = "Extrapolated trend",
    color = :red,
    linestyle = :dash,
    linewidth = 2.5
)

vline!(
    p, [last(time_train)],
    label = "End of training sample",
    color = :gray,
    linestyle = :dash
)

display(p)