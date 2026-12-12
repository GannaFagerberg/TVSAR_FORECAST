using LinearAlgebra
using Random

function update_mean_seasonality!(
    α_mean,
    Y,
    cond_mean,
    F_mean,
    σₑ;
    prior_sd = 0.1
)

    N = length(Y)
    p = length(α_mean)

    @assert length(cond_mean) == N
    @assert length(σₑ) == N
    @assert size(F_mean) == (N, p)
    @assert prior_sd > 0

    p == 0 && return α_mean

    # Posterior precision matrix
    Q = Matrix{Float64}(LinearAlgebra.I, p, p)
    Q ./= prior_sd^2

    # Posterior information vector
    b = zeros(Float64, p)

    @inbounds for t in 1:N

        σ = σₑ[t]

        @assert isfinite(σ) && σ > 0

        w = inv(σ^2)

        # Residual excluding deterministic mean seasonality
        r = Y[t] - cond_mean[t]

        for j in 1:p

            fj = F_mean[t, j]

            b[j] += w * fj * r

            for k in j:p
                Q[j, k] += w * fj * F_mean[t, k]
            end

        end

    end

    # Cholesky decomposition of posterior precision
    C = cholesky(Symmetric(Q, :U))

    # Sample Fourier coefficients
    α_mean .= (C \ b) + (C.U \ randn(p))

    return α_mean

end

