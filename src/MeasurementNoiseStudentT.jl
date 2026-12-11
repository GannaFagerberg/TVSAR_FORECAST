function init_student_t_noise(σₑ, T_all::Integer)

    @assert T_all > 0

    σ0 = σₑ isa Real ?
        Float64(σₑ) :
        Float64(first(σₑ))

    @assert isfinite(σ0) && σ0 > 0

    σ² = σ0^2

    @assert isfinite(σ²) && σ² > 0

    λ = ones(Float64, T_all)

    return σ², λ, fill(σ0, T_all, 1)
end

function update_student_t_precisions!(
    λ, residuals, σ²::Real, ν::Real;
    rng = Random.default_rng()
)

    @assert length(λ) == length(residuals)
    @assert isfinite(ν) && ν > 0
    @assert isfinite(σ²) && σ² > 0
    @assert all(isfinite, residuals)

    shape = (ν + 1) / 2

    #for t in 1:length(λ)
        #rate = (ν + residuals[t]^2 / σ²) / 2
        #@assert isfinite(rate) && rate > 0
        #λ[t] = rand(rng, Gamma(shape, inv(rate)))
        #@assert isfinite(λ[t]) && λ[t] > 0
    #end

    for t in 1:length(λ)

    rate = (ν + residuals[t]^2 / σ²) / 2

    if !isfinite(rate) || rate <= 0

        @show t
        @show ν
        @show σ²
        @show residuals[t]
        @show residuals[t]^2
        @show residuals[t]^2 / σ²
        @show extrema(residuals)
        @show extrema(λ)
        @show rate

        error("Invalid Student-t posterior rate.")
    end

    @assert isfinite(rate) && rate > 0

    λ[t] = rand(rng, Gamma(shape, inv(rate)))

    @assert isfinite(λ[t]) && λ[t] > 0

end

    return λ
end

function update_student_t_scale(
    residuals, λ, α₀::Real, β₀::Real;
    rng = Random.default_rng()
)

    @assert length(residuals) == length(λ)

    @assert isfinite(α₀) && α₀ > 0
    @assert isfinite(β₀) && β₀ > 0

    @assert all(isfinite, residuals)
    @assert all(x -> isfinite(x) && x > 0, λ)

    αpost = α₀ + length(residuals) / 2

    βpost = β₀ + 0.5 * sum(
        t -> λ[t] * residuals[t]^2,
        1:length(λ)
    )

    @assert isfinite(βpost) && βpost > 0

    σ² = rand(
        rng,
        InverseGamma(αpost, βpost)
    )

    @assert isfinite(σ²) && σ² > 0

    return σ²
end

function update_student_t_noise!(
    σₑ, λ, residuals, σ²::Real, ν::Real,
    α₀::Real, β₀::Real;
    rng = Random.default_rng()
)

    @assert length(σₑ) ==
            length(λ) ==
            length(residuals)

    # 1. Update local precisions

    update_student_t_precisions!(
        λ, residuals, σ², ν;
        rng = rng
    )

    # 2. Update common measurement scale

    σ² = update_student_t_scale(
        residuals, λ, α₀, β₀;
        rng = rng
    )

    # 3. Update conditional measurement SDs

    for t in 1:length(λ)

        σₑ[t] = sqrt(σ² / λ[t])

        @assert isfinite(σₑ[t]) && σₑ[t] > 0

    end

    return σ²
end

function draw_student_t_noise_sd(σ²::Real, ν::Real)

    λ = rand(Gamma(ν / 2, 2 / ν))

    return sqrt(σ² / λ)

end