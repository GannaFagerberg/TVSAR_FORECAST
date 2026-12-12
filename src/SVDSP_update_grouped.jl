
############################################################
# SVDSP_update_grouped.jl
#
# Grouped stochastic volatility with DSP innovations
#
# - Original-scale residuals retained in the likelihood
# - Common observation variance within each group
# - Precision-weighted Gaussian likelihood aggregation
# - Grouped log-volatility RW1
# - Grouped DSP innovation variance
# - Preallocated intermediate workspace
#
# Dependencies from SVDSP_update.jl:
#
#   UpdateMixAlloc
#   Update_h_RW1_FFBS
#   update_dsp_sv_h
#
############################################################


############################################################
# 1. Workspace
############################################################

struct GroupedSVDSPWorkspace

    # Original observation scale
    ystar::Vector{Float64}
    h_expanded::Vector{Float64}

    # Grouped observation scale
    z_group::Vector{Float64}
    var_group::Vector{Float64}
    zero_mean::Vector{Float64}

    # Grouped state innovations
    precision::Vector{Float64}
    omega::Vector{Float64}

end


function GroupedSVDSPWorkspace(
    T_all::Int,
    T::Int
)

    @assert T_all >= T > 0

    return GroupedSVDSPWorkspace(
        zeros(T_all),  # ystar
        zeros(T_all),  # h_expanded
        zeros(T),      # z_group
        zeros(T),      # var_group
        zeros(T),      # zero_mean
        zeros(T),      # precision
        zeros(T)       # omega
    )

end


############################################################
# 2. Construct log-squared residuals and expand volatility
############################################################

function prepare_grouped_sv_residuals!(
    ystar,
    h_expanded,
    errors,
    hstar,
    g::Int;
    offsetSV = eps()
)

    T_all = length(errors)
    T     = length(hstar) - 1

    @assert g >= 1
    @assert T_all == T * g
    @assert length(ystar) == T_all
    @assert length(h_expanded) == T_all
    @assert isfinite(offsetSV) && offsetSV > 0

    sqrt_offset = sqrt(offsetSV)

    @inbounds for b in 1:T

        first_idx = (b - 1) * g + 1
        last_idx  = b * g

        hb = hstar[b + 1]

        @assert isfinite(hb)

        for t in first_idx:last_idx

            e = errors[t]

            @assert isfinite(e) "Nonfinite residual at t=$t"

            # Numerically stable log(e² + offsetSV)
            ystar[t] = 2.0 * log(hypot(e, sqrt_offset))

            # All observations in group b share hstar[b+1]
            h_expanded[t] = hb

        end

    end

    return nothing

end


############################################################
# 3. Aggregate Gaussian likelihood within each group
#
# Conditional on mixture allocations:
#
# ystar[t] = hstar[b+1] + m[s[t]] + e[t]
#
# e[t] ~ N(0, v[s[t]])
#
# W_b = sum(1 / v[s[t]])
#
# z_b = sum((ystar[t] - m[s[t]]) / v[s[t]]) / W_b
#
# var_b = 1 / W_b
############################################################

function aggregate_grouped_sv_likelihood!(
    z_group,
    var_group,
    ystar,
    s,
    m,
    v,
    g::Int
)

    T     = length(z_group)
    T_all = length(ystar)

    @assert g >= 1
    @assert T_all == T * g
    @assert length(s) == T_all
    @assert length(var_group) == T
    @assert length(m) == length(v)
    @assert all(isfinite, m)
    @assert all(x -> isfinite(x) && x > 0.0, v)
    @assert all(k -> 1 <= k <= length(v), s)

    @inbounds for b in 1:T

        first_idx = (b - 1) * g + 1
        last_idx  = b * g

        Wb = 0.0
        zb = 0.0

        for t in first_idx:last_idx

            st = s[t]

            invv = 1.0 / v[st]

            Wb += invv

            zb += (ystar[t] - m[st]) * invv

        end

        @assert isfinite(Wb) && Wb > 0
        @assert isfinite(zb)

        z_group[b]   = zb / Wb
        var_group[b] = 1.0 / Wb

    end

    return nothing

end


############################################################
# 4. Construct volatility innovation precisions
#
# hstar[b+1] - hstar[b] ~ N(0, exp(h̄[b]))
############################################################

function grouped_sv_precision!(
    precision,
    h̄
)

    @assert length(precision) == length(h̄)

    @inbounds for b in eachindex(h̄)

        @assert isfinite(h̄[b])

        precision[b] = exp(-h̄[b])

        @assert isfinite(precision[b])
        @assert precision[b] > 0

    end

    return nothing

end


############################################################
# 5. Compute grouped volatility innovations
############################################################

function grouped_sv_innovations!(
    omega,
    hstar
)

    T = length(omega)

    @assert length(hstar) == T + 1

    @inbounds for b in 1:T

        omega[b] = hstar[b + 1] - hstar[b]

    end

    return nothing

end


############################################################
# 6. Main grouped SVDSP Gibbs update
############################################################

############################################################
# Grouped DSP for observational volatility
#
# h̄, μ̄ : GROUPED log-variance scale
# ϕ̄     : ORIGINAL time scale
#
# Reuses the existing grouped coefficient-state DSP sampler.
############################################################

function update_dsp_sv_h_grouped(
    omega, S, H, H̃, ξ, ϕ, μ,
    ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
    mixLogχ²₁, m, v, postDist;
    g::Int,
    σ²ₙ = 1.0,
    prop_sd = 0.05
)

    T = length(omega)

    @assert T > 0
    @assert g >= 1
    @assert length(H) == T
    @assert length(H̃) == T
    @assert length(ξ) == T
    @assert length(S) == T

    ########################################################
    # Single-column matrices
    ########################################################

    omega_mat = reshape(omega, T, 1)

    S_mat  = reshape(S, T, 1)
    H_mat  = reshape(H, T, 1)
    H̃_mat = reshape(H̃, T, 1)
    ξ_mat  = reshape(ξ, T, 1)

    ########################################################
    # Scalar DSP parameters
    ########################################################

    ϕ_vec   = [Float64(ϕ)]
    μ_vec   = [Float64(μ)]
    σ²ₙ_vec = [Float64(σ²ₙ)]

    ########################################################
    # Workspace for grouped persistence update
    ########################################################

    zprev_buf = zeros(T - 1)
    zcurr_buf = zeros(T - 1)

    prop_sd_phi = [Float64(prop_sd)]
    acc_phi     = zeros(Int, 1)

    phi_eff = ϕ^g

    Dᵩ = BandedMatrix(
        -1 => fill(-phi_eff, T - 1),
         0 => ones(T)
    )

    ########################################################
    # Grouped DSP update
    ########################################################

    update_dsp_grouped!(
        omega_mat,
        S_mat,
        H_mat,
        H̃_mat,
        ξ_mat,
        ϕ_vec,
        μ_vec,
        σ²ₙ_vec,
        ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀,
        mixLogχ²₁,
        m, v,
        postDist,
        Dᵩ;
        g = g,
        zprev_buf = zprev_buf,
        zcurr_buf = zcurr_buf,
        prop_sd_phi = prop_sd_phi,
        acc_phi = acc_phi,
        offset = eps(),
        updateσₙ = false,
        α = 0.5,
        β = 0.5,
        INTERCEPT = false
    )

    ########################################################
    # Return updated DSP process
    ########################################################

    return vec(H_mat),
           vec(H̃_mat),
           vec(S_mat),
           vec(ξ_mat),
           ϕ_vec[1],
           μ_vec[1]

end

function UpdateErrorVolatility_DSP_grouped(
    errors,
    h̄,
    hstar,
    h̃,
    ξ̄,
    ϕ̄,
    μ̄,
    ϕ̄₀,
    κ̄₀,
    m̄₀,
    σ̄₀,
    ν̄₀,
    ψ̄₀,
    mixLogχ²₁,
    postDist,
    m,
    v,
    Ssv,
    σ02,
    ws::GroupedSVDSPWorkspace;
    g::Int,
    σ̄²ₙ = 1.0,
    offsetSV = eps(),
    f_sv = nothing
)

    ########################################################
    # Dimensions and input checks
    ########################################################

    T_all = length(errors)
    T     = length(h̄)

    @assert T > 0
    @assert g >= 1

    @assert T_all == T * g

    @assert length(hstar) == T + 1
    @assert length(h̃) == T
    @assert length(ξ̄) == T
    @assert length(Ssv) == T

    @assert size(postDist, 1) == T

    @assert length(m) == length(v)

    @assert isfinite(σ02) && σ02 > 0
    @assert isfinite(σ̄²ₙ) && σ̄²ₙ > 0
    @assert isfinite(offsetSV) && offsetSV > 0


    ########################################################
    # Retrieve preallocated workspace
    ########################################################

    ystar      = ws.ystar
    h_expanded = ws.h_expanded

    z_group    = ws.z_group
    var_group  = ws.var_group
    zero_mean  = ws.zero_mean

    precision  = ws.precision
    omega      = ws.omega


    ########################################################
    # Step 1:
    # Construct original-scale log-squared residuals
    ########################################################

    prepare_grouped_sv_residuals!(
        ystar,
        h_expanded,
        errors,
        hstar,
        g;
        offsetSV = offsetSV
    )

    # Remove deterministic seasonal log-variance
    if !isnothing(f_sv)
        @assert length(f_sv) == T_all
        ystar .-= f_sv
    end


    ########################################################
    # Step 2:
    # Sample mixture allocations for all observations
    ########################################################

    s̄ = UpdateMixAlloc(
        ystar,
        h_expanded,
        mixLogχ²₁
    )

    @assert length(s̄) == T_all


    ########################################################
    # Step 3:
    # Aggregate conditional Gaussian likelihood
    ########################################################

    aggregate_grouped_sv_likelihood!(
        z_group,
        var_group,
        ystar,
        s̄,
        m,
        v,
        g
    )


    ########################################################
    # Step 4:
    # Construct grouped volatility innovation precisions
    ########################################################

    grouped_sv_precision!(
        precision,
        h̄
    )


    ########################################################
    # Step 5:
    # Sample grouped log observational variance using FFBS
    #
    # hstar = (h*_0, h*_1, ..., h*_T)
    ########################################################

    hstar = try

        Update_h_RW1_FFBS(
            z_group,
            zero_mean,
            var_group,
            precision;
            σ²ₙ = 1.0,
            m̄₀ = log(σ02),
            σ̄₀ = 0.5
        )

    catch err

        @error "Grouped SVDSP FFBS update failed" exception=err

        @show T_all
        @show T
        @show g

        @show extrema(errors)
        @show extrema(ystar)
        @show extrema(h̄)
        @show extrema(precision)

        @show extrema(z_group)
        @show extrema(var_group)

        @show extrema(hstar)
        @show ϕ̄
        @show μ̄
        @show σ02

        rethrow()

    end


    ########################################################
    # Step 6:
    # Compute grouped log-volatility innovations
    ########################################################

    grouped_sv_innovations!(
        omega,
        hstar
    )


    ############################################################
# Step 7:
# Update grouped DSP governing volatility innovations
#
# h̄ and μ̄ are on the grouped log-variance scale.
# ϕ̄ is estimated on the original time scale.
############################################################

h̄, h̃, Ssv, ξ̄, ϕ̄, μ̄ =
    update_dsp_sv_h_grouped(
        omega,
        Ssv,
        h̄,
        h̃,
        ξ̄,
        ϕ̄,
        μ̄,
        ϕ̄₀,
        κ̄₀,
        m̄₀,
        σ̄₀,
        ν̄₀,
        ψ̄₀,
        mixLogχ²₁,
        vec(m),
        vec(v),
        postDist;
        g = g,
        σ²ₙ = σ̄²ₙ,
        prop_sd = 0.05
    )

    ########################################################
    # Return updated volatility states and parameters
    #
    # Same return order as UpdateErrorVolatility_DSP
    ########################################################

    return hstar, h̄, h̃, Ssv, ξ̄, ϕ̄, μ̄

end


