θ_terminal = SAR_res[1][end, :, :]

σ_student_post = SAR_res[3]

λ_student_post = SAR_res[9]

μ_T_post = SAR_res[end-1]
Σ_T_post = SAR_res[end]

θ_terminal = SAR_res[1][end, :, :]

σ_student_post = SAR_res[3]

λ_student_post = SAR_res[9]

μ_T_post = SAR_res[end-1]
Σ_T_post = SAR_res[end]

@show size(σ_student_post)
@show size(λ_student_post)
@show size(μ_T_post)
@show size(Σ_T_post)

@show extrema(σ_student_post)
@show extrema(λ_student_post)

@show quantile(
    σ_student_post,
    [0.025, 0.25, 0.5, 0.75, 0.975]
)

σₑ_student_post = sqrt.(
    reshape(σ_student_post.^2, 1, :) ./
    λ_student_post
)

σₑ_student_median = vec(
    median(σₑ_student_post; dims = 2)
)

plot(
    timestamp_train,
    σₑ_student_median;
    label = "Student-t observation SD",
    linewidth = 2,
    yscale = :log10,
    title = "Posterior measurement noise",
    ylabel = "Observation SD"
)

λ_median = vec(
    median(λ_student_post; dims = 2)
)

plot(
    timestamp_train,
    λ_median;
    label = "Posterior median precision",
    linewidth = 2,
    yscale = :log10,
    title = "Student-t local precisions"
)

hline!([1.0]; label = "Reference", linestyle = :dash)

regime_A = θ_terminal[1, :] .< -0.2

@show count(regime_A)
@show mean(regime_A)

@show sum(
    regime_A[2:end] .!= regime_A[1:end-1]
)

histogram(
    θ_terminal[1, :];
    bins = 50,
    label = false,
    title = "Terminal intercept posterior"
)



θ_terminal = SAR_res[1][end, :, :]

@show mean(θ_terminal[1, :] .< -0.2)

@show quantile(θ_terminal[1, :],
    [0.025, 0.25, 0.5, 0.75, 0.975])

@show quantile(SAR_res[3],
    [0.025, 0.25, 0.5, 0.75, 0.975])

@show quantile(SAR_res[9][end, :],
    [0.025, 0.25, 0.5, 0.75, 0.975])