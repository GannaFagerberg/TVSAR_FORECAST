


# ==========================================================
# Forecasting from posterior (MultiSAR with SV / SVDSP)
# ==========================================================

# Forecasting from posterior (MultiSAR with SV / SVDSP)
@inline true_f(x) = exp(min(x, 700.0))

function PredLocalMultiSAR_SV_gr(nPredPerIter, yTest, zₜall_orig, pFit, season, statTrans, θₜpost, Hₜpost, ϕpost, σ²ₙpost, μpost, σₑₜpost, ϕ̃post, μ̃post, h̃post, σ̄²ₙpost, forecastHorizons; state_var_type::Symbol = :DSP, obs_var_type::Symbol = :SV, g_fc::Int = 1, INTERCEPT::Bool = true, H_freeze::Bool = false, STATE_fixed::Bool = false, SV_freeze::Bool = false, INTERCEPT_freeze::Bool = false, use_fourier::Bool = false, intercept_dynamics::Union{Symbol,Nothing}, startcol::Int, p_threshold::Float64 = 0.99, scaling::Bool = false, S_T = nothing, δ_state::Float64 = 0.0, δ_sv::Float64 = 0.0, ν_student::Float64 = 5.0, seasonal_sv_post = nothing, seasonal_mean_post = nothing)
    @show H_freeze
    @show STATE_fixed
    @show SV_freeze
    @show INTERCEPT_freeze
    @show g_fc
    # 1. Dimensions and validation
    @assert g_fc >= 1
    @assert nPredPerIter >= 1
    @assert δ_state >= 0.0
    @assert δ_sv >= 0.0
    @assert state_var_type in (:DSP, :static)
    @assert obs_var_type in (:SV, :SVDSP, :static, :StudentT)
    @assert obs_var_type != :StudentT || (isfinite(ν_student) && ν_student > 0)
    _, nIter = size(θₜpost)
    nInnov = size(Hₜpost, 1)
    @assert size(Hₜpost, 2) == nIter
    @assert length(σₑₜpost) == nIter
    @assert all(isfinite, σₑₜpost)
    @assert all(>(0), σₑₜpost)
    if state_var_type == :DSP
        @assert size(ϕpost) == size(Hₜpost)
        @assert size(μpost) == size(Hₜpost)
        @assert all(isfinite, ϕpost)
        @assert all(abs.(ϕpost) .< 1.0)
    elseif state_var_type == :static
        @assert all(isfinite, Hₜpost)
        @assert all(Hₜpost .>= 0.0)
    end
    if obs_var_type == :SVDSP && !SV_freeze
        @assert length(ϕ̃post) == nIter
        @assert length(μ̃post) == nIter
        @assert length(h̃post) == nIter
        @assert all(isfinite, ϕ̃post)
        @assert all(abs.(ϕ̃post) .< 1.0)
    elseif obs_var_type == :SV && !SV_freeze
        @assert length(ϕ̃post) == nIter
        @assert length(μ̃post) == nIter
        @assert length(σ̄²ₙpost) == nIter
        @assert all(isfinite, σ̄²ₙpost)
        @assert all(σ̄²ₙpost .>= 0.0)
    end
    # 2. Fisher scaling
    if scaling && !STATE_fixed
        S_T === nothing && error("scaling=true requires S_T.")
        size(S_T) == (nInnov, nInnov) || error("S_T must have size ($nInnov, $nInnov).")
    end
    # 3. Forecast storage
    activeLags = FindActiveLagsMultiSAR(pFit, season)
    forecastHorizons = forecastHorizons[ (forecastHorizons .>= 1) .& (forecastHorizons .<= length(yTest)) ]
    isempty(forecastHorizons) && error("No valid forecast horizons.")
    @assert issorted(forecastHorizons)
    @assert allunique(forecastHorizons)
    nh = length(forecastHorizons)
    maxHorizon = maximum(forecastHorizons)
    # Optional deterministic measurement log-volatility seasonality.
    seasonal_SV = !isnothing(seasonal_sv_post)
    f_sv_future = nothing
    if seasonal_SV
        @assert obs_var_type in (:SV, :SVDSP)
        @assert size(seasonal_sv_post.γ_post) == (2 * seasonal_sv_post.K, nIter)
        @assert length(seasonal_sv_post.h_terminal_post) == nIter
        @assert all(isfinite, seasonal_sv_post.γ_post)
        @assert all(isfinite, seasonal_sv_post.h_terminal_post)
        @assert all(isapprox.(σₑₜpost, exp.(seasonal_sv_post.h_terminal_post ./ 2)))
        N_train = seasonal_sv_post.T_all
        F_future = build_sv_fourier(maxHorizon,seasonal_sv_post.period,seasonal_sv_post.K;first_t = N_train + 1)
        f_sv_future = F_future * seasonal_sv_post.γ_post
        @show extrema(vec(median( exp.(f_sv_future ./ 2); dims=2 )))
    end
    # Deterministic mean: additive forcing or reference-level model.
    seasonal_mean = !isnothing(seasonal_mean_post)
    reference_mean = seasonal_mean && get(seasonal_mean_post, :mean_type, :additive) === :reference_mean
    f_mean_future = nothing
    m_history = nothing
    if seasonal_mean
        mp = seasonal_mean_post
        @assert mp.T_all > 0 && mp.period > 0 && mp.K >= 0
        @assert size(mp.α_post) == (2 * mp.K, nIter) && all(isfinite, mp.α_post)
        if seasonal_SV
            @assert mp.T_all == seasonal_sv_post.T_all
        end
        if reference_mean
            @assert !INTERCEPT "Reference-mean forecasting requires INTERCEPT=false."
            @assert size(mp.coef_post) == (1 + 2 * mp.K, nIter) && all(isfinite, mp.coef_post)
            @assert size(θₜpost, 1) == nInnov == sum(pFit)
            @assert get(mp, :basis, :sin_cos) === :sin_cos
            L = length(zₜall_orig)
            @assert L >= maximum(activeLags) && L <= mp.T_all "Supply actual observed lag history, newest first."
            t_end = get(mp, :first_time, 1) + mp.T_all - 1
            m_history = reference_mean_basis(t_end:-1:(t_end-L+1), mp.period, mp.K) * mp.coef_post
            f_mean_future = reference_mean_basis((t_end+1):(t_end+maxHorizon), mp.period, mp.K) * mp.coef_post
            @assert all(isfinite, m_history)
        else
            F_mean_future = build_sv_fourier(maxHorizon, mp.period, mp.K; first_t=mp.T_all+1)
            f_mean_future = F_mean_future * mp.α_post
        end
        @assert all(isfinite, f_mean_future)
        @show size(f_mean_future)
        @show extrema(vec(median(f_mean_future; dims=2)))
    end
    @show seasonal_mean
    LPS = zeros(nh)
    MAE = fill(NaN, nh)
    yPreds = fill( NaN, maxHorizon, nIter * nPredPerIter )
    # 4. SAR cache and workspaces
    cache = build_sarma_cache( pFit, season, activeLags; T = Float64 )
    ϕ̃reg = zeros(Float64, length(activeLags))
    ν_std = zeros(Float64, nInnov)
    Δθ = zeros(Float64, nInnov)
    # 5. Posterior predictive simulations
    for i in 1:nIter, j in 1:nPredPerIter
        # Initialize coefficient states and lag history
        zₜall = copy(zₜall_orig)
        if reference_mean
            @views zₜall .-= m_history[:, i]
        end
        θ = copy(@view θₜpost[:, i])
        # 6. Initialize state innovation variances
        if state_var_type == :DSP
            h = copy(@view Hₜpost[:, i])
            μ = copy(@view μpost[:, i])
            ϕ = copy(@view ϕpost[:, i])
            σθ = similar(h)
            # Effective grouped persistence
            phi_eff_state = ϕ .^ g_fc
            # Grouped DSP innovation scaling
            cg_state = [ grouped_Z_scale(phi_k, g_fc) for phi_k in ϕ ]
        elseif state_var_type == :static
            Hvar = @view Hₜpost[:, i]
            σθ = sqrt.(Hvar)
        end
        # 7. Initialize observational variance
        σₑₜ = σₑₜpost[i]
        # Standard stochastic volatility
        if obs_var_type == :SV && !SV_freeze
            h̃ = 2.0 * log(σₑₜpost[i])
            μ̃ = μ̃post[i]
            phi_sv = ϕ̃post[i]
            ϕ̃ = phi_sv^g_fc
            σ̄²ₙ = σ̄²ₙpost[i] *gaussian_sv_group_factor(phi_sv, g_fc)
        # DSP stochastic volatility
        elseif obs_var_type == :SVDSP && !SV_freeze
            hstar = 2.0 * log(σₑₜpost[i])
            h̃ = h̃post[i]
            μ̃ = μ̃post[i]
            ϕ̃ = ϕ̃post[i]
            # Effective grouped persistence
            phi_eff_sv = ϕ̃^g_fc
            # Grouped DSP innovation scaling
            cg_sv = grouped_Z_scale(ϕ̃, g_fc)
        end
        # Predictive trajectory index
        count = 0
        col = j + (i - 1) * nPredPerIter
        # 8. Forecast horizon loop
        for hor in 1:maxHorizon
            new_group = (hor - 1) % g_fc == 0
            # 9. Update coefficient states
            if new_group
                if state_var_type == :DSP && !STATE_fixed
                    if !H_freeze
                        @inbounds for k in eachindex(h)
                            σₙk = 1.0
                            ξ = rand( PolyaGammaPSWSampler( 1, 0.0 ) )
                            η = ( cg_state[k] * σₙk / sqrt(ξ + δ_state) ) * randn()
                            h[k] = μ[k] + phi_eff_state[k] * (h[k] - μ[k]) + η
                        end
                    end
                    # State innovation standard deviations
                    @inbounds for k in eachindex(h)
                        σθ[k] = true_f(h[k] / 2)
                    end
                end
                # Evolve coefficient states
                if !STATE_fixed
                    randn!(ν_std)
                    @inbounds for k in eachindex(ν_std)
                        ν_std[k] *= σθ[k]
                    end
                    if scaling
                        mul!(Δθ, S_T, ν_std)
                    else
                        copyto!(Δθ, ν_std)
                    end
                    # Local linear trend intercept
                    if INTERCEPT && intercept_dynamics === :ll
                        if !INTERCEPT_freeze
                            θ[1] += θ[2]
                        end
                        k_start = INTERCEPT_freeze ? 2 : 1
                        @inbounds for k in k_start:length(Δθ)
                            θ[k + 1] += Δθ[k]
                        end
                    # Random-walk coefficient states
                    else
                        k_start = INTERCEPT && INTERCEPT_freeze ? 2 : 1
                        @inbounds for k in k_start:length(Δθ)
                            θ[k] += Δθ[k]
                        end
                    end
                end
                # Transform latent states to stable SAR
                θ_reg = INTERCEPT ? view(θ, startcol:length(θ)) : θ
                MultiSARMAtoReg_cached!( ϕ̃reg, θ_reg, cache; threshold = p_threshold, ztrans = statTrans, negative_signs = true )
            end
            # 10. Observational volatility evolution
            # Static or frozen measurement variance
            if obs_var_type == :StudentT
                λ = rand(Gamma(ν_student / 2, 2 / ν_student))
                σₑₜ = σₑₜpost[i] / sqrt(λ)
            elseif SV_freeze || obs_var_type == :static
                σₑₜ = σₑₜpost[i]
            # Update ONLY at forecasting group boundaries.
            elseif new_group
                # Standard stochastic volatility
                if obs_var_type == :SV
                    h̃ = μ̃ + ϕ̃ * (h̃ - μ̃) + sqrt(σ̄²ₙ) * randn()
                    σₑₜ = true_f(h̃ / 2)
                # DSP stochastic volatility
                elseif obs_var_type == :SVDSP
                    ξ_sv = rand( PolyaGammaPSWSampler( 1, 0.0 ) )
                    η_sv = ( cg_sv / sqrt(ξ_sv + δ_sv) ) * randn()
                    # Evolve grouped DSP log-innovation
                    h̃ = μ̃ + phi_eff_sv * (h̃ - μ̃) + η_sv
                    # Evolve log observational variance
                    hstar += true_f(h̃ / 2) * randn()
                    # Individual measurement SD
                    σₑₜ = true_f(hstar / 2)
                end
            end
            # 11. Conditional predictive mean
            pred_mean = 0.0
            @inbounds @simd for k in eachindex(activeLags)
                pred_mean += zₜall[activeLags[k]] * ϕ̃reg[k]
            end
            if INTERCEPT
                pred_mean += θ[1]
            end
            # Add future mean to the conditional prediction (raw transformed scale).
            if seasonal_mean
                pred_mean += f_mean_future[hor, i]
            end
            # 12. Predictive simulation
            σ_pred = seasonal_SV ? σₑₜ * exp(f_sv_future[hor, i] / 2) : σₑₜ
            predDist = Normal(pred_mean, σ_pred)
            yPred = rand(predDist)
            yPreds[hor, col] = yPred
            # 13. Predictive density contribution
            if hor ∈ forecastHorizons
                count += 1
                LPS[count] += pdf( predDist, yTest[hor] )
            end
            # 14. Update lag history
            @inbounds begin
                for k in length(zₜall):-1:2
                    zₜall[k] = zₜall[k - 1]
                end
                zₜall[1] = reference_mean ? yPred - f_mean_future[hor, i] : yPred
            end
        end
    end
    # 15. Forecast evaluation
    LPS .= log.( LPS ./ (nIter * nPredPerIter) )
    medianPred = vec( median(yPreds; dims = 2) )
    MAE .= abs.( medianPred[forecastHorizons] .- yTest[forecastHorizons] )
    return yPreds, LPS, MAE
end


function PredLocalMultiSAR_SV_gr_with_fourier_as_an_intercept(
    nPredPerIter,
    yTest,
    zₜall_orig,
    pFit,
    season,
    statTrans,
    θₜpost,
    Hₜpost,
    ϕpost,
    σ²ₙpost,
    μpost,
    σₑₜpost,
    ϕ̃post,
    μ̃post,
    h̃post,
    σ̄²ₙpost,
    forecastHorizons;
    state_var_type::Symbol = :DSP,
    obs_var_type::Symbol = :SV,
    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    SV_freeze::Bool = false,
    INTERCEPT_freeze::Bool = false,
    use_fourier::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    scaling::Bool = false,
    S_T = nothing,
    δ_state::Float64 = 0.0,
    δ_sv::Float64 = 0.0,
    ν_student::Float64 = 5.0,
    seasonal_sv_post = nothing,
    seasonal_mean_post = nothing
)

    @show H_freeze
    @show STATE_fixed
    @show SV_freeze
    @show INTERCEPT_freeze
    @show g_fc

    ########################################################
    # 1. Dimensions and validation
    ########################################################
    @assert g_fc >= 1
    @assert nPredPerIter >= 1
    @assert δ_state >= 0.0
    @assert δ_sv >= 0.0
    @assert state_var_type in (:DSP, :static)
    @assert obs_var_type in (:SV, :SVDSP, :static, :StudentT)
    @assert obs_var_type != :StudentT || (isfinite(ν_student) && ν_student > 0)
    _, nIter = size(θₜpost)
    nInnov = size(Hₜpost, 1)
    @assert size(Hₜpost, 2) == nIter
    @assert length(σₑₜpost) == nIter
    @assert all(isfinite, σₑₜpost)
    @assert all(>(0), σₑₜpost)
    if state_var_type == :DSP
        @assert size(ϕpost) == size(Hₜpost)
        @assert size(μpost) == size(Hₜpost)
        @assert all(isfinite, ϕpost)
        @assert all(abs.(ϕpost) .< 1.0)
    elseif state_var_type == :static
        @assert all(isfinite, Hₜpost)
        @assert all(Hₜpost .>= 0.0)
    end
    if obs_var_type == :SVDSP && !SV_freeze
        @assert length(ϕ̃post) == nIter
        @assert length(μ̃post) == nIter
        @assert length(h̃post) == nIter
        @assert all(isfinite, ϕ̃post)
        @assert all(abs.(ϕ̃post) .< 1.0)
    elseif obs_var_type == :SV && !SV_freeze
        @assert length(ϕ̃post) == nIter
        @assert length(μ̃post) == nIter
        @assert length(σ̄²ₙpost) == nIter
        @assert all(isfinite, σ̄²ₙpost)
        @assert all(σ̄²ₙpost .>= 0.0)
    end
    ########################################################
    # 2. Fisher scaling
    ########################################################
    if scaling && !STATE_fixed
        S_T === nothing &&
            error("scaling=true requires S_T.")
        size(S_T) == (nInnov, nInnov) ||
            error("S_T must have size ($nInnov, $nInnov).")
    end
    ########################################################
    # 3. Forecast storage
    ########################################################
    activeLags = FindActiveLagsMultiSAR(pFit, season)
    forecastHorizons = forecastHorizons[
        (forecastHorizons .>= 1) .&
        (forecastHorizons .<= length(yTest))
    ]
    isempty(forecastHorizons) &&
        error("No valid forecast horizons.")
    @assert issorted(forecastHorizons)
    @assert allunique(forecastHorizons)
    nh = length(forecastHorizons)
    maxHorizon = maximum(forecastHorizons)

    # Optional deterministic measurement log-volatility seasonality.
    seasonal_SV = !isnothing(seasonal_sv_post)
    f_sv_future = nothing
    if seasonal_SV
        @assert obs_var_type in (:SV, :SVDSP)
        @assert size(seasonal_sv_post.γ_post) == (2 * seasonal_sv_post.K, nIter)
        @assert length(seasonal_sv_post.h_terminal_post) == nIter
        @assert all(isfinite, seasonal_sv_post.γ_post)
        @assert all(isfinite, seasonal_sv_post.h_terminal_post)
        @assert all(isapprox.(σₑₜpost, exp.(seasonal_sv_post.h_terminal_post ./ 2)))
        N_train = seasonal_sv_post.T_all
        F_future = build_sv_fourier(maxHorizon,seasonal_sv_post.period,seasonal_sv_post.K;first_t = N_train + 1)
        f_sv_future = F_future * seasonal_sv_post.γ_post

        @show extrema(vec(median(
            exp.(f_sv_future ./ 2); dims=2
        )))
    end
    # Optional deterministic mean seasonality on the original time grid.
    seasonal_mean = !isnothing(seasonal_mean_post)
    f_mean_future = nothing
    if seasonal_mean
        mp = seasonal_mean_post
        @assert mp.T_all > 0
        @assert mp.period > 0
        @assert mp.K >= 0
        @assert size(mp.α_post) == (2 * mp.K, nIter)
        @assert all(isfinite, mp.α_post)
        if seasonal_SV
            @assert mp.T_all == seasonal_sv_post.T_all
        end
        F_mean_future = build_sv_fourier(
            maxHorizon, mp.period, mp.K; first_t = mp.T_all + 1
        )
        f_mean_future = F_mean_future * mp.α_post
        @assert all(isfinite, f_mean_future)
        @show size(f_mean_future)
        @show extrema(vec(median(f_mean_future; dims=2)))
    end
    @show seasonal_mean
    LPS = zeros(nh)
    MAE = fill(NaN, nh)
    yPreds = fill(
        NaN,
        maxHorizon,
        nIter * nPredPerIter
    )
    ########################################################
    # 4. SAR cache and workspaces
    ########################################################
    cache = build_sarma_cache(
        pFit,
        season,
        activeLags;
        T = Float64
    )
    ϕ̃reg = zeros(Float64, length(activeLags))
    ν_std = zeros(Float64, nInnov)
    Δθ = zeros(Float64, nInnov)
    ########################################################
    # 5. Posterior predictive simulations
    ########################################################
    for i in 1:nIter, j in 1:nPredPerIter
        ####################################################
        # Initialize coefficient states and lag history
        ####################################################
        zₜall = copy(zₜall_orig)
        θ = copy(@view θₜpost[:, i])
        ####################################################
        # 6. Initialize state innovation variances
        #
        # Hₜpost and μpost are already converted to the
        # FORECASTING grouped scale.
        #
        # ϕpost remains on the ORIGINAL time scale.
        ####################################################
        if state_var_type == :DSP
            h = copy(@view Hₜpost[:, i])
            μ = copy(@view μpost[:, i])
            ϕ = copy(@view ϕpost[:, i])
            σθ = similar(h)
            # Effective grouped persistence
            phi_eff_state = ϕ .^ g_fc
            # Grouped DSP innovation scaling
            cg_state = [
                grouped_Z_scale(phi_k, g_fc)
                for phi_k in ϕ
            ]
        elseif state_var_type == :static
            # Hₜpost already contains the static state
            # innovation variance on forecasting scale.
            Hvar = @view Hₜpost[:, i]
            σθ = sqrt.(Hvar)
        end
        ####################################################
        # 7. Initialize observational variance
        #
        # σₑₜpost is always the individual-observation SD.
        # It must NOT be multiplied by sqrt(g_fc).
        ####################################################
        σₑₜ = σₑₜpost[i]
        # Standard stochastic volatility
        
        if obs_var_type == :SV && !SV_freeze
            h̃ = 2.0 * log(σₑₜpost[i])
            μ̃ = μ̃post[i]
            # Original-frequency persistence
            phi_sv = ϕ̃post[i]
            # Effective forecasting persistence
            ϕ̃ = phi_sv^g_fc
            # Effective forecasting innovation variance
            σ̄²ₙ = σ̄²ₙpost[i] *gaussian_sv_group_factor(phi_sv, g_fc)

        # DSP stochastic volatility
        elseif obs_var_type == :SVDSP && !SV_freeze
            # Log measurement variance
            hstar = 2.0 * log(σₑₜpost[i])
            # DSP log-innovation variance:
            # FORECASTING grouped scale
            h̃ = h̃post[i]
            # DSP long-run mean:
            # FORECASTING grouped scale
            μ̃ = μ̃post[i]
            # DSP persistence:
            # ORIGINAL time scale
            ϕ̃ = ϕ̃post[i]
            # Effective grouped persistence
            phi_eff_sv = ϕ̃^g_fc
            # Grouped DSP innovation scaling
            cg_sv = grouped_Z_scale(ϕ̃, g_fc)
        end
        ####################################################
        # Predictive trajectory index
        ####################################################
        count = 0
        col = j + (i - 1) * nPredPerIter
        ####################################################
        # 8. Forecast horizon loop
        ####################################################
        for hor in 1:maxHorizon
            ################################################
            # Identify forecasting group boundary
            #
            # g_fc = 1:
            #   update at every observation
            #
            # g_fc = 5:
            #   update at 1, 6, 11, 16, ...
            #
            # g_fc = 10:
            #   update at 1, 11, 21, ...
            ################################################
            new_group = (hor - 1) % g_fc == 0
            ################################################
            # 9. Update coefficient states
            ################################################
            if new_group
                ############################################
                # DSP state innovation variances
                ############################################
                if state_var_type == :DSP && !STATE_fixed
                    if !H_freeze
                        @inbounds for k in eachindex(h)
                            # Fixed original-scale DSP
                            # innovation scale
                            σₙk = 1.0
                            ξ = rand(
                                PolyaGammaPSWSampler(
                                    1,
                                    0.0
                                )
                            )
                            η = (
                                cg_state[k] *
                                σₙk /
                                sqrt(ξ + δ_state)
                            ) * randn()
                            h[k] = μ[k] +
                                   phi_eff_state[k] *
                                   (h[k] - μ[k]) +
                                   η
                        end
                    end
                    ########################################
                    # State innovation standard deviations
                    ########################################
                    @inbounds for k in eachindex(h)
                        σθ[k] = true_f(h[k] / 2)
                    end
                end
                ############################################
                # Evolve coefficient states
                ############################################
                if !STATE_fixed
                    randn!(ν_std)
                    @inbounds for k in eachindex(ν_std)
                        ν_std[k] *= σθ[k]
                    end
                    ########################################
                    # Optional Fisher scaling
                    ########################################
                    if scaling
                        mul!(Δθ, S_T, ν_std)
                    else
                        copyto!(Δθ, ν_std)
                    end
                    ########################################
                    # Local linear trend intercept
                    ########################################
                    if INTERCEPT &&
                       intercept_dynamics === :ll
                        if !INTERCEPT_freeze
                            θ[1] += θ[2]
                        end
                        k_start = INTERCEPT_freeze ? 2 : 1
                        @inbounds for k in k_start:length(Δθ)
                            θ[k + 1] += Δθ[k]
                        end
                    ########################################
                    # Random-walk coefficient states
                    ########################################
                    else
                        k_start =
                            INTERCEPT && INTERCEPT_freeze ?
                            2 : 1
                        @inbounds for k in k_start:length(Δθ)
                            θ[k] += Δθ[k]
                        end
                    end
                end
                ############################################
                # Transform latent states to stable SAR
                # coefficients
                ############################################
                θ_reg = INTERCEPT ?
                    view(θ, startcol:length(θ)) : θ
                MultiSARMAtoReg_cached!(
                    ϕ̃reg,
                    θ_reg,
                    cache;
                    threshold = p_threshold,
                    ztrans = statTrans,
                    negative_signs = true
                )
            end
            ################################################
            # 10. Observational volatility evolution
            ################################################
            # Static or frozen measurement variance
            #
            # No group-size adjustment.
         if obs_var_type == :StudentT
            λ = rand(Gamma(ν_student / 2, 2 / ν_student))
            σₑₜ = σₑₜpost[i] / sqrt(λ)
            elseif SV_freeze || obs_var_type == :static
                σₑₜ = σₑₜpost[i]
            # Time-varying observational volatility
            #
            # Update ONLY at forecasting group boundaries.
            elseif new_group
                ############################################
                # Standard stochastic volatility
                ############################################
                if obs_var_type == :SV
                    # ϕ̃ and σ̄²ₙ must already be on the
                    # forecasting transition scale.
                    h̃ = μ̃ +
                         ϕ̃ * (h̃ - μ̃) +
                         sqrt(σ̄²ₙ) * randn()
                    σₑₜ = true_f(h̃ / 2)
                ############################################
                # DSP stochastic volatility
                ############################################
                elseif obs_var_type == :SVDSP
                    ξ_sv = rand(
                        PolyaGammaPSWSampler(
                            1,
                            0.0
                        )
                    )
                    η_sv = (
                        cg_sv /
                        sqrt(ξ_sv + δ_sv)
                    ) * randn()
                    ########################################
                    # Evolve grouped DSP log-innovation
                    # variance
                    ########################################
                    h̃ = μ̃ +
                         phi_eff_sv * (h̃ - μ̃) +
                         η_sv
                    ########################################
                    # Evolve log observational variance
                    ########################################
                    hstar += true_f(h̃ / 2) * randn()
                    ########################################
                    # Individual measurement SD
                    ########################################
                    σₑₜ = true_f(hstar / 2)
                end
            end
            # Between forecasting group boundaries:
            #
            # θ, ϕ̃reg and σₑₜ remain unchanged.
            ################################################
            # 11. Conditional predictive mean
            #
            # Evaluated at EVERY individual forecast horizon.
            ################################################
            pred_mean = 0.0
            @inbounds @simd for k in eachindex(activeLags)
                pred_mean +=
                    zₜall[activeLags[k]] * ϕ̃reg[k]
            end
            if INTERCEPT
                pred_mean += θ[1]
            end
            # Add the static Fourier mean at every individual horizon.
            if seasonal_mean
                pred_mean += f_mean_future[hor, i]
            end
            ################################################
            # 12. Predictive simulation
            #
            # Generate individual observations, NOT grouped
            # observations.
            ################################################
            # Keep σₑₜ stochastic; apply seasonality only to the
            # observation SD, at every horizon (also when SV is frozen).
            σ_pred = seasonal_SV ?
                σₑₜ * exp(f_sv_future[hor, i] / 2) : σₑₜ
            predDist = Normal(pred_mean, σ_pred)
            yPred = rand(predDist)
            yPreds[hor, col] = yPred
            ################################################
            # 13. Predictive density contribution
            ################################################
            if hor ∈ forecastHorizons
                count += 1
                LPS[count] += pdf(
                    predDist,
                    yTest[hor]
                )
            end
            ################################################
            # 14. Update lag history
            #
            # At EVERY individual forecast horizon.
            ################################################
            @inbounds begin
                for k in length(zₜall):-1:2
                    zₜall[k] = zₜall[k - 1]
                end
                zₜall[1] = yPred
            end
        end
    end
    ########################################################
    # 15. Forecast evaluation
    ########################################################
    LPS .= log.(
        LPS ./ (nIter * nPredPerIter)
    )
    medianPred = vec(
        median(yPreds; dims = 2)
    )
    MAE .= abs.(
        medianPred[forecastHorizons] .-
        yTest[forecastHorizons]
    )
    return yPreds, LPS, MAE
end


function PredLocalMultiSAR_SV_gr_orig(
    nPredPerIter,
    yTest,
    zₜall_orig,
    pFit,
    season,
    statTrans,
    θₜpost,
    Hₜpost,
    ϕpost,
    σ²ₙpost,
    μpost,
    σₑₜpost,
    ϕ̃post,
    μ̃post,
    h̃post,
    σ̄²ₙpost,
    forecastHorizons;
    state_var_type::Symbol = :DSP,
    obs_var_type::Symbol = :SV,
    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    SV_freeze::Bool = false,
    INTERCEPT_freeze::Bool = false,
    use_fourier::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    scaling::Bool = false,
    S_T = nothing,
    δ_state::Float64 = 0.0,
    δ_sv::Float64 = 0.0,
    ν_student::Float64 = 5.0
)

    @show H_freeze
    @show STATE_fixed
    @show SV_freeze
    @show INTERCEPT_freeze
    @show g_fc

    ########################################################
    # 1. Dimensions and validation
    ########################################################
    @assert g_fc >= 1
    @assert nPredPerIter >= 1
    @assert δ_state >= 0.0
    @assert δ_sv >= 0.0
    @assert state_var_type in (:DSP, :static)
    @assert obs_var_type in (:SV, :SVDSP, :static, :StudentT)
    @assert obs_var_type != :StudentT || (isfinite(ν_student) && ν_student > 0)
    _, nIter = size(θₜpost)
    nInnov = size(Hₜpost, 1)
    @assert size(Hₜpost, 2) == nIter
    @assert length(σₑₜpost) == nIter
    @assert all(isfinite, σₑₜpost)
    @assert all(>(0), σₑₜpost)
    if state_var_type == :DSP
        @assert size(ϕpost) == size(Hₜpost)
        @assert size(μpost) == size(Hₜpost)
        @assert all(isfinite, ϕpost)
        @assert all(abs.(ϕpost) .< 1.0)
    elseif state_var_type == :static
        @assert all(isfinite, Hₜpost)
        @assert all(Hₜpost .>= 0.0)
    end
    if obs_var_type == :SVDSP && !SV_freeze
        @assert length(ϕ̃post) == nIter
        @assert length(μ̃post) == nIter
        @assert length(h̃post) == nIter
        @assert all(isfinite, ϕ̃post)
        @assert all(abs.(ϕ̃post) .< 1.0)
    elseif obs_var_type == :SV && !SV_freeze
        @assert length(ϕ̃post) == nIter
        @assert length(μ̃post) == nIter
        @assert length(σ̄²ₙpost) == nIter
        @assert all(isfinite, σ̄²ₙpost)
        @assert all(σ̄²ₙpost .>= 0.0)
    end
    ########################################################
    # 2. Fisher scaling
    ########################################################
    if scaling && !STATE_fixed
        S_T === nothing &&
            error("scaling=true requires S_T.")
        size(S_T) == (nInnov, nInnov) ||
            error("S_T must have size ($nInnov, $nInnov).")
    end
    ########################################################
    # 3. Forecast storage
    ########################################################
    activeLags = FindActiveLagsMultiSAR(pFit, season)
    forecastHorizons = forecastHorizons[
        (forecastHorizons .>= 1) .&
        (forecastHorizons .<= length(yTest))
    ]
    isempty(forecastHorizons) &&
        error("No valid forecast horizons.")
    @assert issorted(forecastHorizons)
    @assert allunique(forecastHorizons)
    nh = length(forecastHorizons)
    maxHorizon = maximum(forecastHorizons)
    LPS = zeros(nh)
    MAE = fill(NaN, nh)
    yPreds = fill(
        NaN,
        maxHorizon,
        nIter * nPredPerIter
    )
    ########################################################
    # 4. SAR cache and workspaces
    ########################################################
    cache = build_sarma_cache(
        pFit,
        season,
        activeLags;
        T = Float64
    )
    ϕ̃reg = zeros(Float64, length(activeLags))
    ν_std = zeros(Float64, nInnov)
    Δθ = zeros(Float64, nInnov)
    ########################################################
    # 5. Posterior predictive simulations
    ########################################################
    for i in 1:nIter, j in 1:nPredPerIter
        ####################################################
        # Initialize coefficient states and lag history
        ####################################################
        zₜall = copy(zₜall_orig)
        θ = copy(@view θₜpost[:, i])
        ####################################################
        # 6. Initialize state innovation variances
        #
        # Hₜpost and μpost are already converted to the
        # FORECASTING grouped scale.
        #
        # ϕpost remains on the ORIGINAL time scale.
        ####################################################
        if state_var_type == :DSP
            h = copy(@view Hₜpost[:, i])
            μ = copy(@view μpost[:, i])
            ϕ = copy(@view ϕpost[:, i])
            σθ = similar(h)
            # Effective grouped persistence
            phi_eff_state = ϕ .^ g_fc
            # Grouped DSP innovation scaling
            cg_state = [
                grouped_Z_scale(phi_k, g_fc)
                for phi_k in ϕ
            ]
        elseif state_var_type == :static
            # Hₜpost already contains the static state
            # innovation variance on forecasting scale.
            Hvar = @view Hₜpost[:, i]
            σθ = sqrt.(Hvar)
        end
        ####################################################
        # 7. Initialize observational variance
        #
        # σₑₜpost is always the individual-observation SD.
        # It must NOT be multiplied by sqrt(g_fc).
        ####################################################
        σₑₜ = σₑₜpost[i]
        # Standard stochastic volatility
        
        if obs_var_type == :SV && !SV_freeze
            h̃ = 2.0 * log(σₑₜpost[i])
            μ̃ = μ̃post[i]
            # Original-frequency persistence
            phi_sv = ϕ̃post[i]
            # Effective forecasting persistence
            ϕ̃ = phi_sv^g_fc
            # Effective forecasting innovation variance
            σ̄²ₙ = σ̄²ₙpost[i] *gaussian_sv_group_factor(phi_sv, g_fc)

        # DSP stochastic volatility
        elseif obs_var_type == :SVDSP && !SV_freeze
            # Log measurement variance
            hstar = 2.0 * log(σₑₜpost[i])
            # DSP log-innovation variance:
            # FORECASTING grouped scale
            h̃ = h̃post[i]
            # DSP long-run mean:
            # FORECASTING grouped scale
            μ̃ = μ̃post[i]
            # DSP persistence:
            # ORIGINAL time scale
            ϕ̃ = ϕ̃post[i]
            # Effective grouped persistence
            phi_eff_sv = ϕ̃^g_fc
            # Grouped DSP innovation scaling
            cg_sv = grouped_Z_scale(ϕ̃, g_fc)
        end
        ####################################################
        # Predictive trajectory index
        ####################################################
        count = 0
        col = j + (i - 1) * nPredPerIter
        ####################################################
        # 8. Forecast horizon loop
        ####################################################
        for hor in 1:maxHorizon
            ################################################
            # Identify forecasting group boundary
            #
            # g_fc = 1:
            #   update at every observation
            #
            # g_fc = 5:
            #   update at 1, 6, 11, 16, ...
            #
            # g_fc = 10:
            #   update at 1, 11, 21, ...
            ################################################
            new_group = (hor - 1) % g_fc == 0
            ################################################
            # 9. Update coefficient states
            ################################################
            if new_group
                ############################################
                # DSP state innovation variances
                ############################################
                if state_var_type == :DSP && !STATE_fixed
                    if !H_freeze
                        @inbounds for k in eachindex(h)
                            # Fixed original-scale DSP
                            # innovation scale
                            σₙk = 1.0
                            ξ = rand(
                                PolyaGammaPSWSampler(
                                    1,
                                    0.0
                                )
                            )
                            η = (
                                cg_state[k] *
                                σₙk /
                                sqrt(ξ + δ_state)
                            ) * randn()
                            h[k] = μ[k] +
                                   phi_eff_state[k] *
                                   (h[k] - μ[k]) +
                                   η
                        end
                    end
                    ########################################
                    # State innovation standard deviations
                    ########################################
                    @inbounds for k in eachindex(h)
                        σθ[k] = true_f(h[k] / 2)
                    end
                end
                ############################################
                # Evolve coefficient states
                ############################################
                if !STATE_fixed
                    randn!(ν_std)
                    @inbounds for k in eachindex(ν_std)
                        ν_std[k] *= σθ[k]
                    end
                    ########################################
                    # Optional Fisher scaling
                    ########################################
                    if scaling
                        mul!(Δθ, S_T, ν_std)
                    else
                        copyto!(Δθ, ν_std)
                    end
                    ########################################
                    # Local linear trend intercept
                    ########################################
                    if INTERCEPT &&
                       intercept_dynamics === :ll
                        if !INTERCEPT_freeze
                            θ[1] += θ[2]
                        end
                        k_start = INTERCEPT_freeze ? 2 : 1
                        @inbounds for k in k_start:length(Δθ)
                            θ[k + 1] += Δθ[k]
                        end
                    ########################################
                    # Random-walk coefficient states
                    ########################################
                    else
                        k_start =
                            INTERCEPT && INTERCEPT_freeze ?
                            2 : 1
                        @inbounds for k in k_start:length(Δθ)
                            θ[k] += Δθ[k]
                        end
                    end
                end
                ############################################
                # Transform latent states to stable SAR
                # coefficients
                ############################################
                θ_reg = INTERCEPT ?
                    view(θ, startcol:length(θ)) : θ
                MultiSARMAtoReg_cached!(
                    ϕ̃reg,
                    θ_reg,
                    cache;
                    threshold = p_threshold,
                    ztrans = statTrans,
                    negative_signs = true
                )
            end
            ################################################
            # 10. Observational volatility evolution
            ################################################
            # Static or frozen measurement variance
            #
            # No group-size adjustment.
         if obs_var_type == :StudentT
            λ = rand(Gamma(ν_student / 2, 2 / ν_student))
            σₑₜ = σₑₜpost[i] / sqrt(λ)
            elseif SV_freeze || obs_var_type == :static
                σₑₜ = σₑₜpost[i]
            # Time-varying observational volatility
            #
            # Update ONLY at forecasting group boundaries.
            elseif new_group
                ############################################
                # Standard stochastic volatility
                ############################################
                if obs_var_type == :SV
                    # ϕ̃ and σ̄²ₙ must already be on the
                    # forecasting transition scale.
                    h̃ = μ̃ +
                         ϕ̃ * (h̃ - μ̃) +
                         sqrt(σ̄²ₙ) * randn()
                    σₑₜ = true_f(h̃ / 2)
                ############################################
                # DSP stochastic volatility
                ############################################
                elseif obs_var_type == :SVDSP
                    ξ_sv = rand(
                        PolyaGammaPSWSampler(
                            1,
                            0.0
                        )
                    )
                    η_sv = (
                        cg_sv /
                        sqrt(ξ_sv + δ_sv)
                    ) * randn()
                    ########################################
                    # Evolve grouped DSP log-innovation
                    # variance
                    ########################################
                    h̃ = μ̃ +
                         phi_eff_sv * (h̃ - μ̃) +
                         η_sv
                    ########################################
                    # Evolve log observational variance
                    ########################################
                    hstar += true_f(h̃ / 2) * randn()
                    ########################################
                    # Individual measurement SD
                    ########################################
                    σₑₜ = true_f(hstar / 2)
                end
            end
            # Between forecasting group boundaries:
            #
            # θ, ϕ̃reg and σₑₜ remain unchanged.
            ################################################
            # 11. Conditional predictive mean
            #
            # Evaluated at EVERY individual forecast horizon.
            ################################################
            pred_mean = 0.0
            @inbounds @simd for k in eachindex(activeLags)
                pred_mean +=
                    zₜall[activeLags[k]] * ϕ̃reg[k]
            end
            if INTERCEPT
                pred_mean += θ[1]
            end
            ################################################
            # 12. Predictive simulation
            #
            # Generate individual observations, NOT grouped
            # observations.
            ################################################
            predDist = Normal(pred_mean, σₑₜ)
            yPred = rand(predDist)
            yPreds[hor, col] = yPred
            ################################################
            # 13. Predictive density contribution
            ################################################
            if hor ∈ forecastHorizons
                count += 1
                LPS[count] += pdf(
                    predDist,
                    yTest[hor]
                )
            end
            ################################################
            # 14. Update lag history
            #
            # At EVERY individual forecast horizon.
            ################################################
            @inbounds begin
                for k in length(zₜall):-1:2
                    zₜall[k] = zₜall[k - 1]
                end
                zₜall[1] = yPred
            end
        end
    end
    ########################################################
    # 15. Forecast evaluation
    ########################################################
    LPS .= log.(
        LPS ./ (nIter * nPredPerIter)
    )
    medianPred = vec(
        median(yPreds; dims = 2)
    )
    MAE .= abs.(
        medianPred[forecastHorizons] .-
        yTest[forecastHorizons]
    )
    return yPreds, LPS, MAE
end




function PredLocalMultiSAR_SV_gr_cluster(
    nPredPerIter,
    yTest,
    zₜall_orig,
    pFit,
    season,
    statTrans,
    θₜpost,
    Hₜpost,
    ϕpost,
    σ²ₙpost,
    μpost,
    σₑₜpost,
    ϕ̃post,
    μ̃post,
    h̃post,
    σ̄²ₙpost,
    forecastHorizons;
    state_var_type::Symbol = :DSP,
    obs_var_type::Symbol = :SV,
    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    use_fourier::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    return_theta_paths::Bool = true
)

    # ========================================================
    # Dimensions
    # ========================================================
    _, nIter = size(θₜpost)
    activeLags = FindActiveLagsMultiSAR(pFit,season)
    # Same structure as reference function
    LPS = zeros(length(forecastHorizons))
    MAE = fill(NaN, length(forecastHorizons))
    SE  = fill(NaN, length(forecastHorizons))

    forecastHorizons = forecastHorizons[
        (forecastHorizons .>= 1) .&
        (forecastHorizons .<= length(yTest))
    ]
    isempty(forecastHorizons) &&error("No forecast horizon lies within length(yTest).")
    maxHorizon = maximum(forecastHorizons)
    yPreds = fill(
        NaN,
        maxHorizon,
        nIter * nPredPerIter
    )
    # Optional state paths aligned with yPreds[horizon, trajectory].
    # Allocate only when explicitly requested.
    theta_future = return_theta_paths ?
        Array{Float64}(undef, maxHorizon, size(θₜpost, 1), nIter * nPredPerIter) : nothing

    # ========================================================
    # Build SAR cache once
    # ========================================================
    cache = build_sarma_cache(
        pFit,
        season,
        activeLags;
        T = Float64
    )
    ϕ̃reg = zeros(Float64, length(activeLags))
    # ========================================================
    # Posterior loop
    # ========================================================
    for i in 1:nIter
        for j in 1:nPredPerIter
            # =================================================
            # Initialize forecast path
            # =================================================
            zₜall = copy(zₜall_orig)
            θ = copy(@view θₜpost[:, i])
            # =================================================
            # State-innovation variance initialization
            # =================================================
            if state_var_type == :DSP
                # H is log variance
                h = copy(@view Hₜpost[:, i])
                μ = copy(@view μpost[:, i])
                ϕ = copy(@view ϕpost[:, i])
                σθ = similar(h)
            elseif state_var_type == :static
                # H is variance
                Hvar = @view Hₜpost[:, i]
                if any(x -> x < 0.0, Hvar)
                    error("Negative state variance encountered in Hₜpost.")
                end
                σθ = sqrt.(Hvar)
            else
                error("state_var_type must be :DSP or :static")
            end
            # =================================================
            # Measurement variance initialization
            # =================================================
            σₑₜ = σₑₜpost[i]
            if obs_var_type == :SV
                h̃ = log(σₑₜpost[i]^2)
                μ̃   = μ̃post[i]
                ϕ̃   = ϕ̃post[i]
                σ̄²ₙ = σ̄²ₙpost[i]
            elseif obs_var_type == :SVDSP
                hstar = log(σₑₜpost[i]^2)
                h̃ = h̃post[i]
                μ̃ = μ̃post[i]
                ϕ̃ = ϕ̃post[i]
            elseif obs_var_type == :static
                # nothing else needed
            else
                error("obs_var_type must be :SV, :SVDSP, or :static")
            end

            # Same logic as reference function
            count = 0
            # =================================================
            # Forecast horizon loop
            # ========================================================
            for hor in 1:maxHorizon
                # =================================================
                # Update parameter states
                # =================================================
                if hor == 1 || (hor - 1) % g_fc == 0
                    # =============================================
                    # DSP evolution
                    # =============================================
                    if state_var_type == :DSP
                        if !H_freeze
                            @inbounds for k in eachindex(h)
                                phi_k   = ϕ[k]
                                phi_eff = phi_k^g_fc
                                cg_k = grouped_Z_scale(phi_k,g_fc)
                                # fixed σ²_n = 1
                                σₙk = 1.0
                                #δ_k = 1e-2
                                δ_k = 0.00
                                ξ = rand(PolyaGammaPSWSampler(1,0.0))
                                η = rand(Normal(0.0,cg_k *σₙk /sqrt(ξ + δ_k)))
                                h[k] =μ[k] +phi_eff *(h[k] - μ[k]) +η
                            end
                        end
                        # h is log variance
                        @inbounds for k in eachindex(h)
                            σθ[k] = true_f(h[k]/2)
                        end
                    end
                    # =============================================
                    # Evolve coefficient states
                    # =============================================
                    if !STATE_fixed
                        if INTERCEPT &&
                           intercept_dynamics === :ll
                            θ[1] += θ[2]
                            θ[2] +=σθ[1] * randn()
                            if length(θ) > 2
                                @inbounds for k in 3:length(θ)
                                    θ[k] +=σθ[k - 1] *randn()
                                end
                            end
                        else
                            @inbounds for k in eachindex(θ)
                                θ[k] +=σθ[k] *randn()
                            end
                        end
                    end
                    # =============================================
                    # Transform to SAR coefficients
                    # =============================================

                    if INTERCEPT
                        MultiSARMAtoReg_cached!(
                            ϕ̃reg,
                            @view(θ[startcol:end]),
                            cache;
                            threshold = p_threshold,
                            ztrans = statTrans,
                            negative_signs = true
                        )

                    else
                        MultiSARMAtoReg_cached!(
                            ϕ̃reg,
                            θ,
                            cache;
                            threshold = p_threshold,
                            ztrans = statTrans,
                            negative_signs = true
                        )
                    end
                end
                # =================================================
                # Measurement variance evolution
                # =================================================
                if obs_var_type == :SV
                    h̃ = μ̃ + ϕ̃ * (h̃ - μ̃) + sqrt(σ̄²ₙ) * randn()
                    σₑₜ = true_f(h̃ / 2)
                elseif obs_var_type == :SVDSP
                    δ_k = 0.00
                    ξ_sv = rand(PolyaGammaPSWSampler(1, 0.0))
                    η_sv = rand(Normal(0.0, 1.0 / sqrt(ξ_sv + δ_k)))
                    h̃ = μ̃ + ϕ̃ * (h̃ - μ̃) + η_sv
                    hstar += true_f(h̃ / 2) * randn()
                    σₑₜ = true_f(hstar / 2)
                elseif obs_var_type == :static
                    σₑₜ = σₑₜpost[i]
                end
                # =================================================
                # Predictive mean
                # =================================================
                pred_mean = 0.0
                @inbounds @simd for k in eachindex(activeLags)
                    pred_mean += zₜall[activeLags[k]] * ϕ̃reg[k]
                end

                if INTERCEPT
                    pred_mean += θ[1]
                end

                # =================================================
                # Predictive distribution
                # =================================================
                predDist = Normal(pred_mean,σₑₜ)
                yPred = rand(predDist)
                # =================================================
                # Store predictive draw
                # =================================================
                col =j +(i - 1) * nPredPerIter
                yPreds[hor, col] = yPred
                # Capture the *same* latent state used to produce this draw.
                # θ is on the model's latent parameterization (e.g. partials),
                # before MultiSARMAtoReg_cached! transforms AR parameters.
                if return_theta_paths
                    @views theta_future[hor, :, col] .= θ
                end
                # =================================================
                # LPS -- EXACTLY AS REFERENCE FUNCTION
                # =================================================
                if hor ∈ forecastHorizons
                    count += 1
                    LPS[count] +=pdf(predDist,yTest[hor])
                end
                # =================================================
                # Update lag history
                # =================================================
                @inbounds begin
                    for k in length(zₜall):-1:2
                        zₜall[k] = zₜall[k - 1]
                    end
                    zₜall[1] = yPred
                end
            end
        end
    end
    # ========================================================
    # LPS -- same as reference
    # ========================================================
    nh = length(forecastHorizons)
    LPS[1:nh] .=log.(LPS[1:nh] /(nIter * nPredPerIter))
    LPS[(nh + 1):end] .= NaN
    # ========================================================
    # Posterior predictive median
    # ========================================================
    medianPred =vec( median(yPreds,dims = 2))
    # =======================================================
    # Forecast errors
    # ========================================================
    errors =medianPred[forecastHorizons] .-yTest[forecastHorizons]
    # ========================================================
    # MAE contribution -- EXACTLY same as reference
    # ========================================================
    MAE[1:nh] .=abs.(errors)
    if return_theta_paths
        return yPreds, LPS, MAE, theta_future
    end
    return yPreds, LPS, MAE
end
###################################################

function PredLocalMultiSAR_SV_gr_ref_use_now(
    nPredPerIter, yTest, zₜall_orig, pFit, season, statTrans,
    θₜpost, Hₜpost, ϕpost, σ²ₙpost, μpost, σₑₜpost,
    ϕ̃post, μ̃post, h̃post, σ̄²ₙpost, forecastHorizons;
    state_var_type::Symbol = :DSP,
    obs_var_type::Symbol = :SV,
    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    SV_freeze::Bool = false,
    INTERCEPT_freeze::Bool = false,
    use_fourier::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    scaling::Bool = false,
    S_T = nothing
)

    # Dimensions and Fisher scaling
    _, nIter = size(θₜpost)
    nInnov = size(Hₜpost, 1)

    if scaling && !STATE_fixed
        S_T === nothing && error("scaling=true requires S_T.")
        size(S_T) == (nInnov, nInnov) ||
            error("S_T must have size ($nInnov, $nInnov).")
    end

    # Forecast storage and SAR cache
    activeLags = FindActiveLagsMultiSAR(pFit, season)

    forecastHorizons = forecastHorizons[
        (forecastHorizons .>= 1) .&
        (forecastHorizons .<= length(yTest))
    ]

    isempty(forecastHorizons) &&
        error("No valid forecast horizons.")

    nh = length(forecastHorizons)
    maxHorizon = maximum(forecastHorizons)

    LPS = zeros(nh)
    MAE = fill(NaN, nh)
    yPreds = fill(NaN, maxHorizon, nIter * nPredPerIter)

    cache = build_sarma_cache(pFit, season, activeLags; T = Float64)
    ϕ̃reg = zeros(Float64, length(activeLags))

    ν_std = zeros(Float64, nInnov)
    Δθ = zeros(Float64, nInnov)

    # Posterior predictive simulations
    for i in 1:nIter, j in 1:nPredPerIter

        zₜall = copy(zₜall_orig)
        θ = copy(@view θₜpost[:, i])

        # Initialize state innovation variances
        if state_var_type == :DSP
            h = copy(@view Hₜpost[:, i])
            μ = copy(@view μpost[:, i])
            ϕ = copy(@view ϕpost[:, i])
            σθ = similar(h)

        elseif state_var_type == :static
            Hvar = @view Hₜpost[:, i]
            any(x -> x < 0.0, Hvar) &&
                error("Negative state variance encountered.")
            σθ = sqrt.(Hvar)

        else
            error("state_var_type must be :DSP or :static")
        end

        # Initialize observational variance
        σₑₜ = σₑₜpost[i]

        if obs_var_type == :SV
            h̃ = log(σₑₜpost[i]^2)
            μ̃ = μ̃post[i]
            ϕ̃ = ϕ̃post[i]
            σ̄²ₙ = σ̄²ₙpost[i]

        elseif obs_var_type == :SVDSP
            hstar = log(σₑₜpost[i]^2)
            h̃ = h̃post[i]
            μ̃ = μ̃post[i]
            ϕ̃ = ϕ̃post[i]

        elseif obs_var_type != :static
            error("obs_var_type must be :SV, :SVDSP, or :static")
        end

        count = 0
        col = j + (i - 1) * nPredPerIter

        for hor in 1:maxHorizon

            # Update coefficient states at group boundaries
            if hor == 1 || (hor - 1) % g_fc == 0

                # DSP state innovation variances
                if state_var_type == :DSP && !STATE_fixed

                    if !H_freeze
                        @inbounds for k in eachindex(h)
                            phi_k = ϕ[k]
                            phi_eff = phi_k^g_fc
                            cg_k = grouped_Z_scale(phi_k, g_fc)

                            σₙk = 1.0
                            δ_k = 0.00
                            ξ = rand(PolyaGammaPSWSampler(1, 0.0))
                            η = rand(Normal(0.0, cg_k * σₙk / sqrt(ξ + δ_k)))

                            h[k] = μ[k] + phi_eff * (h[k] - μ[k]) + η
                        end
                    end

                    @inbounds for k in eachindex(h)
                        σθ[k] = true_f(h[k] / 2)
                    end
                end

                # Coefficient evolution
                # Evolve coefficient states
                if !STATE_fixed

                    randn!(ν_std)

                    @inbounds for k in eachindex(ν_std)
                        ν_std[k] *= σθ[k]
                    end

                    if scaling
                        mul!(Δθ, S_T, ν_std)
                    else
                        copyto!(Δθ, ν_std)
                    end

                    if INTERCEPT && intercept_dynamics === :ll

                        if !INTERCEPT_freeze
                            θ[1] += θ[2]
                        end

                        k_start = INTERCEPT_freeze ? 2 : 1

                        @inbounds for k in k_start:length(Δθ)
                            θ[k + 1] += Δθ[k]
                        end

                    else

                        k_start = INTERCEPT && INTERCEPT_freeze ? 2 : 1

                        @inbounds for k in k_start:length(Δθ)
                            θ[k] += Δθ[k]
                        end

                    end
                end

                # Transform latent states to SAR coefficients
                θ_reg = INTERCEPT ? view(θ, startcol:length(θ)) : θ

                MultiSARMAtoReg_cached!(
                    ϕ̃reg, θ_reg, cache;
                    threshold = p_threshold,
                    ztrans = statTrans,
                    negative_signs = true
                )
            end

            # Observational volatility evolution
            if SV_freeze || obs_var_type == :static

                σₑₜ = σₑₜpost[i]

            elseif obs_var_type == :SV

                h̃ = μ̃ + ϕ̃ * (h̃ - μ̃) + sqrt(σ̄²ₙ) * randn()
                σₑₜ = true_f(h̃ / 2)

            elseif obs_var_type == :SVDSP

                δ_k = 0.00
                ξ_sv = rand(PolyaGammaPSWSampler(1, 0.0))
                η_sv = rand(Normal(0.0, 1.0 / sqrt(ξ_sv + δ_k)))

                h̃ = μ̃ + ϕ̃ * (h̃ - μ̃) + η_sv
                hstar += true_f(h̃ / 2) * randn()
                σₑₜ = true_f(hstar / 2)

            end

            # Conditional predictive mean
            pred_mean = 0.0

            @inbounds @simd for k in eachindex(activeLags)
                pred_mean += zₜall[activeLags[k]] * ϕ̃reg[k]
            end

            if INTERCEPT
                pred_mean += θ[1]
            end

            # Predictive simulation
            predDist = Normal(pred_mean, σₑₜ)
            yPred = rand(predDist)
            yPreds[hor, col] = yPred

            # Predictive density contribution
            if hor ∈ forecastHorizons
                count += 1
                LPS[count] += pdf(predDist, yTest[hor])
            end

            # Update lag history
            @inbounds begin
                for k in length(zₜall):-1:2
                    zₜall[k] = zₜall[k - 1]
                end
                zₜall[1] = yPred
            end
        end
    end

    # Forecast evaluation
    LPS .= log.(LPS ./ (nIter * nPredPerIter))
    medianPred = vec(median(yPreds; dims = 2))
    MAE .= abs.(medianPred[forecastHorizons] .- yTest[forecastHorizons])

    return yPreds, LPS, MAE
end




####################################################

function PredLocalMultiSAR_SV_gr_ref(
    nPredPerIter,
    yTest,
    zₜall_orig,
    pFit,
    season,
    statTrans,
    θₜpost,
    Hₜpost,
    ϕpost,
    σ²ₙpost,
    μpost,
    σₑₜpost,
    ϕ̃post,
    μ̃post,
    h̃post,
    σ̄²ₙpost,
    forecastHorizons;
    state_var_type::Symbol = :DSP,
    obs_var_type::Symbol = :SV,
    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    use_fourier::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    scaling::Bool = false,
    S_T = nothing
)

    # ========================================================
    # Dimensions
    # ========================================================

    _, nIter = size(θₜpost)

    # Number of stochastic state innovations.
    #
    # RW intercept:
    #   length(H) == length(θ)
    #
    # Local-linear intercept:
    #   length(H) == length(θ) - 1,
    #   since θ[1] is updated deterministically by θ[2].
    #
    nInnov = size(Hₜpost, 1)


    # ========================================================
    # Fisher scaling at forecast origin
    # ========================================================

    if scaling && !STATE_fixed

        S_T === nothing && error("scaling=true requires the terminal scaling matrix S_T.")

        size(S_T, 1) == nInnov &&
        size(S_T, 2) == nInnov ||
            error(
                "S_T must have size ($nInnov, $nInnov), " *
                "but has size $(size(S_T))."
            )

    end

    activeLags = FindActiveLagsMultiSAR(
        pFit,
        season
    )

    # ========================================================
    # Forecast-storage arrays
    # ========================================================

    LPS = zeros(length(forecastHorizons))
    MAE = fill(NaN, length(forecastHorizons))
    SE  = fill(NaN, length(forecastHorizons))

    forecastHorizons = forecastHorizons[
        (forecastHorizons .>= 1) .&
        (forecastHorizons .<= length(yTest))
    ]

    isempty(forecastHorizons) && error("No forecast horizon lies within length(yTest).")
    maxHorizon = maximum(forecastHorizons)
    yPreds = fill(NaN,maxHorizon,nIter * nPredPerIter)

    # ========================================================
    # Build SAR cache once
    # ========================================================

    cache = build_sarma_cache( pFit,season,activeLags;T = Float64)
    ϕ̃reg = zeros(Float64, length(activeLags))

    # ========================================================
    # State-innovation buffers
    #
    # ν_std :
    #   innovation in Fisher-standardized coordinates
    #
    # Δθ :
    #   innovation mapped back to original state coordinates
    #
    # scaling = false:
    #       Δθ = ν_std
    #
    # scaling = true:
    #       Δθ = S_T * ν_std
    # ========================================================

    ν_std = zeros(Float64, nInnov)
    Δθ    = zeros(Float64, nInnov)

    # ========================================================
    # Posterior loop
    # ========================================================

    for i in 1:nIter

        for j in 1:nPredPerIter

            # =================================================
            # Initialize forecast path
            # =================================================

            zₜall = copy(zₜall_orig)
            θ = copy(@view θₜpost[:, i])

            # =================================================
            # State-innovation variance initialization
            # =================================================

            if state_var_type == :DSP

                # H is log variance
                h = copy(@view Hₜpost[:, i])
                μ = copy(@view μpost[:, i])
                ϕ = copy(@view ϕpost[:, i])
                σθ = similar(h)

            elseif state_var_type == :static

                # H is variance
                Hvar = @view Hₜpost[:, i]
                if any(x -> x < 0.0, Hvar)
                    error(
                        "Negative state variance encountered in Hₜpost."
                    )
                end
                σθ = sqrt.(Hvar)
            else
                error("state_var_type must be :DSP or :static")
            end

            # =================================================
            # Measurement variance initialization
            # =================================================

            σₑₜ = σₑₜpost[i]
            if obs_var_type == :SV
                h̃ = log(σₑₜpost[i]^2)
                μ̃   = μ̃post[i]
                ϕ̃   = ϕ̃post[i]
                σ̄²ₙ = σ̄²ₙpost[i]
            elseif obs_var_type == :SVDSP
                hstar = log(σₑₜpost[i]^2)
                h̃ = h̃post[i]
                μ̃ = μ̃post[i]
                ϕ̃ = ϕ̃post[i]
            elseif obs_var_type == :static
                # nothing else needed
            else
                error("obs_var_type must be :SV, :SVDSP, or :static")
            end
            # Same logic as reference function
            count = 0
            # =================================================
            # Forecast horizon loop
            # =================================================

            for hor in 1:maxHorizon
                # =================================================
                # Update parameter states
                # =================================================
                if hor == 1 || (hor - 1) % g_fc == 0
                    # =============================================
                    # DSP evolution
                    # =============================================
                    if state_var_type == :DSP
                        if !H_freeze
                            @inbounds for k in eachindex(h)
                                phi_k   = ϕ[k]
                                phi_eff = phi_k^g_fc
                                cg_k = grouped_Z_scale(
                                    phi_k,
                                    g_fc
                                )
                                # fixed σ²_n = 1
                                σₙk = 1.0
                                δ_k = 0.00
                                ξ = rand(PolyaGammaPSWSampler(1,0.0))
                                η = rand(Normal(0.0,cg_k *σₙk /sqrt(ξ + δ_k)))
                                h[k] =μ[k] +phi_eff *(h[k] - μ[k]) +η
                            end
                        end


                        # -----------------------------------------
                        # h is log variance in standardized
                        # innovation coordinates:
                        #
                        #     σθ[k] = exp(h[k]/2)
                        # -----------------------------------------

                        @inbounds for k in eachindex(h)
                            σθ[k] =true_f(h[k] / 2)
                        end
                    end


                    # =============================================
                    # Evolve coefficient states
                    # =============================================

                    if !STATE_fixed
                        # -----------------------------------------
                        # Draw innovation in standardized
                        # coordinates:
                        #
                        # ν_std[k] =
                        #     σθ[k] * z[k],
                        #
                        # z[k] ~ N(0,1)
                        # -----------------------------------------
                        randn!(ν_std)
                        @inbounds for k in eachindex(ν_std)
                            ν_std[k] *= σθ[k]
                        end


                        # -----------------------------------------
                        # Fisher scaling
                        #
                        # scaling = false:
                        #
                        #     Δθ = ν_std
                        #
                        # scaling = true:
                        #
                        #     Δθ = S_T * ν_std
                        #
                        # The terminal matrix S_T is kept FIXED
                        # throughout all forecast horizons.
                        # -----------------------------------------

                        if scaling
                            mul!(Δθ,S_T,ν_std)
                        else
                            copyto!(Δθ,ν_std)
                        end


                        # -----------------------------------------
                        # Update coefficient states
                        # -----------------------------------------
                        if INTERCEPT &&intercept_dynamics === :ll
                            # Local-linear intercept:
                            #
                            # θ[1] = level
                            # θ[2] = slope
                            #
                            # Level evolves deterministically:
                            #
                            # c_{t+1} = c_t + d_t
                            #
                            θ[1] += θ[2]
                            # Stochastic innovation applies to
                            #
                            #   [θ[2], θ[3], ..., θ[end]]
                            #
                            # so Δθ has length length(θ)-1.
                            #
                            @inbounds for k in eachindex(Δθ)
                                θ[k + 1] += Δθ[k]
                            end
                        else

                            # RW intercept or no intercept:
                            #
                            # stochastic innovation applies to
                            # every state component.
                            #
                            @inbounds for k in eachindex(Δθ)
                                θ[k] += Δθ[k]
                            end
                        end
                    end

                    # =============================================
                    # Transform to SAR coefficients
                    # =============================================

                    if INTERCEPT
                        MultiSARMAtoReg_cached!(
                            ϕ̃reg,
                            @view(θ[startcol:end]),
                            cache;
                            threshold = p_threshold,
                            ztrans = statTrans,
                            negative_signs = true
                        )
                    else
                        MultiSARMAtoReg_cached!(
                            ϕ̃reg,
                            θ,
                            cache;
                            threshold = p_threshold,
                            ztrans = statTrans,
                            negative_signs = true
                        )
                    end
                end


                # =================================================
                # Measurement variance evolution
                # =================================================
                if obs_var_type == :SV
                    h̃ =μ̃ +ϕ̃ * (h̃ - μ̃) +sqrt(σ̄²ₙ) * randn()
                    σₑₜ =true_f(h̃ / 2)
                elseif obs_var_type == :SVDSP
                    δ_k = 0.00
                    ξ_sv = rand(PolyaGammaPSWSampler(1,0.0))
                    η_sv = rand(Normal(0.0,1.0 /sqrt(ξ_sv + δ_k)))
                    h̃ = μ̃ +ϕ̃ * (h̃ - μ̃) +η_sv
                    hstar +=true_f(h̃ / 2) *randn()
                    σₑₜ =true_f(hstar / 2)
                elseif obs_var_type == :static
                    σₑₜ =σₑₜpost[i]
                end

                # =================================================
                # Predictive mean
                # =================================================
                pred_mean = 0.0
                @inbounds @simd for k in eachindex(activeLags)
                    pred_mean +=zₜall[activeLags[k]] *ϕ̃reg[k]
                end

                if INTERCEPT
                    pred_mean += θ[1]
                end

                # =================================================
                # Predictive distribution
                # =================================================
                predDist = Normal(pred_mean,σₑₜ)
                yPred =rand(predDist)
                # =================================================
                # Store predictive draw
                # =================================================
                col =j +(i - 1) * nPredPerIter
                yPreds[hor, col] =yPred

                # =================================================
                # LPS -- EXACTLY AS REFERENCE FUNCTION
                # =================================================

                if hor ∈ forecastHorizons
                    count += 1
                    LPS[count] +=pdf(predDist,yTest[hor])
                end

                # =================================================
                # Update lag history
                # =================================================
                @inbounds begin
                    for k in length(zₜall):-1:2
                        zₜall[k] =zₜall[k - 1]
                    end
                    zₜall[1] =yPred
                end
            end
        end
    end


    # ========================================================
    # LPS -- same as reference
    # ========================================================
    nh =length(forecastHorizons)
    LPS[1:nh] .=log.(LPS[1:nh] /(nIter * nPredPerIter))
    LPS[(nh + 1):end] .=NaN

    # ========================================================
    # Posterior predictive median
    # ========================================================
    medianPred =vec(median(yPreds,dims = 2))

    # ========================================================
    # Forecast errors
    # ========================================================

    errors = medianPred[forecastHorizons] .-yTest[forecastHorizons]

    # ========================================================
    # MAE contribution -- EXACTLY same as reference
    # ========================================================
    MAE[1:nh] .=abs.(errors)
    return yPreds, LPS, MAE
end

# ============================================================
# Safe exponential
# ============================================================

#@inline true_f(x) = exp(min(x, 700.0))

### Forecast with SMA

function PredLocalMultiSMA_gr(
    nPredPerIter,
    yTest,
    eₜall_orig,
    pFit,
    season,
    statTrans,
    θₜpost,
    Hₜpost,
    ϕpost,
    μpost,
    σₑₜpost,
    forecastHorizons;
    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    scaling::Bool = false,
    S_T = nothing
)

    # ========================================================
    # Dimensions
    # ========================================================
    _, nIter = size(θₜpost)
    nInnov = size(Hₜpost, 1)

    # ========================================================
    # Scaling
    # ========================================================

    if scaling && !STATE_fixed

        S_T === nothing && error("scaling=true requires S_T.")

        size(S_T, 1) == nInnov &&
        size(S_T, 2) == nInnov ||
            error(
                "S_T must have size ($nInnov, $nInnov), " *
                "but has size $(size(S_T))."
            )
    end


    # ========================================================
    # Active MA lags
    # ========================================================

    activeLags = FindActiveLagsMultiSAR(pFit,season)
    maxlag_ma = maximum(activeLags)
    length(eₜall_orig) >= maxlag_ma ||
        error(
            "Initial MA error vector must contain at least " *
            "$maxlag_ma errors."
        )
    # ========================================================
    # Forecast horizons
    # ========================================================
    forecastHorizons = forecastHorizons[
        (forecastHorizons .>= 1) .&
        (forecastHorizons .<= length(yTest))
    ]
    isempty(forecastHorizons) &&
        error("No valid forecast horizons.")
    maxHorizon = maximum(forecastHorizons)

    # ========================================================
    # Storage
    # ========================================================
    LPS = zeros(length(forecastHorizons))
    MAE = fill(NaN, length(forecastHorizons))
    yPreds = fill(NaN,maxHorizon,nIter * nPredPerIter)

    # ========================================================
    # MA polynomial cache
    # ========================================================
    cache = build_sarma_cache(pFit,season,activeLags;T = Float64)
    ψ̃reg = zeros(Float64, length(activeLags))

    # ========================================================
    # State innovation buffers
    # ========================================================
    ν_std = zeros(Float64, nInnov)
    Δθ    = zeros(Float64, nInnov)

    # ========================================================
    # Posterior loop
    # ========================================================

    for i in 1:nIter

        for j in 1:nPredPerIter

            # =================================================
            # Initialize forecast path
            # =================================================

            eₜall = copy(eₜall_orig)
            θ = copy(@view θₜpost[:, i])
            h = copy(@view Hₜpost[:, i])
            μ = copy(@view μpost[:, i])
            ϕ = copy(@view ϕpost[:, i])
            σθ = similar(h)
            σₑₜ = σₑₜpost[i]

            # =================================================
            # Forecast horizon
            # =================================================

            count = 0
            for hor in 1:maxHorizon

                # =================================================
                # Update parameter states
                # =================================================
                if hor == 1 || (hor - 1) % g_fc == 0

                    # =============================================
                    # DSP evolution
                    # =============================================

                    if !H_freeze

                        @inbounds for k in eachindex(h)
                            phi_k   = ϕ[k]
                            phi_eff = phi_k^g_fc
                            cg_k = grouped_Z_scale(phi_k,g_fc)
                            ξ = rand(PolyaGammaPSWSampler(1,0.0))
                            η = rand(Normal(0.0,cg_k /sqrt(ξ + 1e-4)))
                            h[k] =μ[k] +phi_eff *(h[k] - μ[k]) +η
                        end
                    end


                    # =============================================
                    # State innovation SD
                    # =============================================

                    @inbounds for k in eachindex(h)
                        σθ[k] = true_f(h[k] / 2)
                    end

                    # =============================================
                    # Evolve coefficient states
                    # =============================================

                    if !STATE_fixed

                        randn!(ν_std)

                        @inbounds for k in eachindex(ν_std)
                            ν_std[k] *= σθ[k]
                        end

                        if scaling
                            mul!(Δθ, S_T, ν_std)
                        else
                            copyto!(Δθ, ν_std)
                        end

                        # -----------------------------------------
                        # Local-linear intercept
                        # -----------------------------------------

                        if INTERCEPT &&
                           intercept_dynamics === :ll

                            θ[1] += θ[2]

                            @inbounds for k in eachindex(Δθ)
                                θ[k + 1] += Δθ[k]
                            end

                        else

                            @inbounds for k in eachindex(Δθ)
                                θ[k] += Δθ[k]
                            end
                        end
                    end


                    # =============================================
                    # Transform latent states to MA coefficients
                    # =============================================

                    if INTERCEPT

                        MultiSARMAtoReg_cached!(
                            ψ̃reg,
                            @view(θ[startcol:end]),
                            cache;
                            threshold = p_threshold,
                            ztrans = statTrans,

                            # IMPORTANT:
                            # same convention as SMA fitting
                            negative_signs = false
                        )

                    else

                        MultiSARMAtoReg_cached!(
                            ψ̃reg,
                            θ,
                            cache;
                            threshold = p_threshold,
                            ztrans = statTrans,
                            negative_signs = false
                        )
                    end
                end


                # =================================================
                # Conditional predictive mean
                #
                # y_t =
                #     c_t
                #     + ψ_1,t e_{t-1}
                #     + ...
                #     + e_t
                # =================================================

                pred_mean = 0.0

                @inbounds @simd for k in eachindex(activeLags)

                    pred_mean +=
                        eₜall[activeLags[k]] *
                        ψ̃reg[k]
                end


                if INTERCEPT
                    pred_mean += θ[1]
                end


                # =================================================
                # NEW innovation
                # =================================================
                εPred = σₑₜ * randn()
                yPred = pred_mean + εPred

                # =================================================
                # Predictive distribution
                # =================================================
                predDist = Normal(pred_mean,σₑₜ)

                # =================================================
                # Store predictive draw
                # =================================================
                col = j + (i - 1) * nPredPerIter
                yPreds[hor, col] = yPred

                # =================================================
                # LPS
                # =================================================

                if hor ∈ forecastHorizons
                    count += 1
                    LPS[count] +=pdf(predDist,yTest[hor])
                end

                # =================================================
                # Update MA ERROR history
                #
                # IMPORTANT:
                #
                # For SAR:
                #     history[1] = yPred
                #
                # For SMA:
                #     history[1] = εPred
                # =================================================

                @inbounds begin

                    for k in length(eₜall):-1:2
                        eₜall[k] = eₜall[k - 1]
                    end

                    eₜall[1] = εPred
                end

            end
        end
    end


    # ========================================================
    # LPS
    # ========================================================

    nh = length(forecastHorizons)
    LPS[1:nh] .= log.(LPS[1:nh] /(nIter * nPredPerIter))

    # ========================================================
    # Posterior predictive median
    # ========================================================

    medianPred = vec(median(yPreds;dims = 2))

    # ========================================================
    # Forecast errors
    # ========================================================

    errors =medianPred[forecastHorizons] .-yTest[forecastHorizons]
    MAE[1:nh] .= abs.(errors)

    return yPreds, LPS, MAE
end


### Forecats SARMA

function PredLocalMultiSARMA_gr(
    nPredPerIter,
    yTest,

    # Initial histories
    zₜall_orig,
    eₜall_orig,

    # AR specification
    pFit_ar,
    season_ar,

    # MA specification
    pFit_ma,
    season_ma,

    statTrans,

    # Posterior quantities
    θₜpost,
    Hₜpost,
    ϕpost,
    μpost,
    σₑₜpost,

    forecastHorizons;

    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    scaling::Bool = false,
    S_T = nothing
)

    # ========================================================
    # Dimensions
    # ========================================================

    _, nIter = size(θₜpost)

    nInnov = size(Hₜpost, 1)


    # ========================================================
    # State-vector layout
    #
    # θ =
    #
    # [ intercept |
    #   AR latent states |
    #   MA latent states ]
    # ========================================================

    nARstate = sum(pFit_ar)
    nMAstate = sum(pFit_ma)

    ar_cols = startcol : (startcol + nARstate - 1)

    ma_start = startcol + nARstate
    ma_cols = ma_start : (ma_start + nMAstate - 1)

    last(ma_cols) <= size(θₜpost, 1) ||
        error(
            "SARMA state layout inconsistent with θₜpost. " *
            "AR columns = $ar_cols, MA columns = $ma_cols, " *
            "but θ has $(size(θₜpost,1)) rows."
        )


    # ========================================================
    # Fisher scaling
    # ========================================================

    if scaling && !STATE_fixed

        S_T === nothing &&
            error(
                "scaling=true requires terminal scaling matrix S_T."
            )

        size(S_T, 1) == nInnov &&
        size(S_T, 2) == nInnov ||
            error(
                "S_T must have size ($nInnov, $nInnov), " *
                "but has size $(size(S_T))."
            )
    end


    # ========================================================
    # Active AR and MA lags
    # ========================================================

    activeLags_ar = FindActiveLagsMultiSAR(
        pFit_ar,
        season_ar
    )

    activeLags_ma = FindActiveLagsMultiSAR(
        pFit_ma,
        season_ma
    )

    maxlag_ar = maximum(activeLags_ar)
    maxlag_ma = maximum(activeLags_ma)


    length(zₜall_orig) >= maxlag_ar ||
        error(
            "zₜall_orig must contain at least $maxlag_ar observations."
        )

    length(eₜall_orig) >= maxlag_ma ||
        error(
            "eₜall_orig must contain at least $maxlag_ma innovations."
        )


    # ========================================================
    # Forecast horizons
    # ========================================================

    forecastHorizons = forecastHorizons[
        (forecastHorizons .>= 1) .&
        (forecastHorizons .<= length(yTest))
    ]

    isempty(forecastHorizons) &&
        error(
            "No forecast horizon lies within length(yTest)."
        )

    maxHorizon = maximum(forecastHorizons)
    nh         = length(forecastHorizons)


    # Map horizon -> position in LPS/MAE
    horizon_to_idx = zeros(
        Int,
        maxHorizon
    )

    for (idx, h) in enumerate(forecastHorizons)
        horizon_to_idx[h] = idx
    end


    # ========================================================
    # Forecast storage
    # ========================================================

    LPS = zeros(nh)

    MAE = fill(
        NaN,
        nh
    )

    yPreds = fill(
        NaN,
        maxHorizon,
        nIter * nPredPerIter
    )


    # ========================================================
    # Build AR and MA caches once
    # ========================================================

    cache_ar = build_sarma_cache(
        pFit_ar,
        season_ar,
        activeLags_ar;
        T = Float64
    )

    cache_ma = build_sarma_cache(
        pFit_ma,
        season_ma,
        activeLags_ma;
        T = Float64
    )


    # Expanded regular-form coefficients
    ϕ̃reg = zeros(
        Float64,
        length(activeLags_ar)
    )

    ψ̃reg = zeros(
        Float64,
        length(activeLags_ma)
    )


    # ========================================================
    # State innovation buffers
    # ========================================================

    ν_std = zeros(
        Float64,
        nInnov
    )

    Δθ = zeros(
        Float64,
        nInnov
    )


    # ========================================================
    # Posterior loop
    # ========================================================

    for i in 1:nIter

        for j in 1:nPredPerIter

            # =================================================
            # Predictive-path column
            # =================================================

            col =
                j +
                (i - 1) * nPredPerIter


            # =================================================
            # Initialize AR history
            #
            # [y_T, y_{T-1}, ...]
            # =================================================

            zₜall = copy(
                zₜall_orig
            )


            # =================================================
            # Initialize MA-error history
            #
            # [ε_T, ε_{T-1}, ...]
            # =================================================

            eₜall = copy(
                eₜall_orig
            )


            # =================================================
            # Initial coefficient state
            # =================================================

            θ = copy(
                @view θₜpost[:, i]
            )


            # =================================================
            # DSP initialization
            # ========================================================

            h = copy(
                @view Hₜpost[:, i]
            )

            μ = copy(
                @view μpost[:, i]
            )

            ϕ = copy(
                @view ϕpost[:, i]
            )

            σθ = similar(h)


            # =================================================
            # Static observation standard deviation
            # =================================================

            σₑₜ = σₑₜpost[i]


            # =================================================
            # Forecast horizon loop
            # =================================================

            for hor in 1:maxHorizon

                # =================================================
                # Evolve state at beginning of forecast group
                # =================================================

                if hor == 1 ||
                   (hor - 1) % g_fc == 0


                    # =============================================
                    # DSP log-variance evolution
                    # =============================================

                    if !H_freeze

                        @inbounds for k in eachindex(h)

                            phi_k =
                                ϕ[k]

                            phi_eff =
                                phi_k^g_fc

                            cg_k =
                                grouped_Z_scale(
                                    phi_k,
                                    g_fc
                                )

                            ξ = rand(
                                PolyaGammaPSWSampler(
                                    1,
                                    0.0
                                )
                            )

                            η = rand(
                                Normal(
                                    0.0,
                                    cg_k /
                                    sqrt(
                                        ξ +
                                        1e-4
                                    )
                                )
                            )

                            h[k] =
                                μ[k] +
                                phi_eff *
                                (
                                    h[k] -
                                    μ[k]
                                ) +
                                η
                        end
                    end


                    # =============================================
                    # Convert log variances to state SDs
                    # =============================================

                    @inbounds for k in eachindex(h)

                        σθ[k] =
                            true_f(
                                h[k] / 2
                            )
                    end


                    # =============================================
                    # Evolve coefficient states
                    # =============================================

                    if !STATE_fixed

                        randn!(
                            ν_std
                        )


                        @inbounds for k in eachindex(ν_std)

                            ν_std[k] *=
                                σθ[k]
                        end


                        # -----------------------------------------
                        # Optional Fisher scaling
                        # -----------------------------------------

                        if scaling

                            mul!(
                                Δθ,
                                S_T,
                                ν_std
                            )

                        else

                            copyto!(
                                Δθ,
                                ν_std
                            )
                        end


                        # -----------------------------------------
                        # Update coefficient state
                        # -----------------------------------------

                        if INTERCEPT &&
                           intercept_dynamics === :ll

                            # deterministic level evolution
                            θ[1] += θ[2]

                            # stochastic innovations apply from
                            # slope onward
                            @inbounds for k in eachindex(Δθ)

                                θ[k + 1] +=
                                    Δθ[k]
                            end

                        else

                            @inbounds for k in eachindex(Δθ)

                                θ[k] +=
                                    Δθ[k]
                            end
                        end
                    end


                    # =============================================
                    # Expand AR coefficients
                    # =============================================

                    MultiSARMAtoReg_cached!(
                        ϕ̃reg,
                        @view(θ[ar_cols]),
                        cache_ar;
                        threshold =
                            p_threshold,
                        ztrans =
                            statTrans,
                        negative_signs =
                            true
                    )


                    # =============================================
                    # Expand MA coefficients
                    # =============================================

                    MultiSARMAtoReg_cached!(
                        ψ̃reg,
                        @view(θ[ma_cols]),
                        cache_ma;
                        threshold =
                            p_threshold,
                        ztrans =
                            statTrans,
                        negative_signs =
                            false
                    )
                end


                # =================================================
                # SARMA predictive mean
                # =================================================

                pred_mean = 0.0


                # -------------------------------------------------
                # AR contribution
                # -------------------------------------------------

                @inbounds @simd for k in eachindex(
                    activeLags_ar
                )

                    pred_mean +=
                        zₜall[
                            activeLags_ar[k]
                        ] *
                        ϕ̃reg[k]
                end


                # -------------------------------------------------
                # MA contribution
                # -------------------------------------------------

                @inbounds @simd for k in eachindex(
                    activeLags_ma
                )

                    pred_mean +=
                        eₜall[
                            activeLags_ma[k]
                        ] *
                        ψ̃reg[k]
                end


                # -------------------------------------------------
                # Intercept
                # -------------------------------------------------

                if INTERCEPT

                    pred_mean +=
                        θ[1]
                end


                # =================================================
                # New future innovation
                # =================================================

                εPred =
                    σₑₜ *
                    randn()


                # =================================================
                # New forecast observation
                # =================================================

                yPred =
                    pred_mean +
                    εPred


                # =================================================
                # Store predictive draw
                # =================================================

                yPreds[
                    hor,
                    col
                ] = yPred


                # =================================================
                # LPS
                # =================================================

                idx =
                    horizon_to_idx[
                        hor
                    ]

                if idx != 0

                    predDist =
                        Normal(
                            pred_mean,
                            σₑₜ
                        )

                    LPS[idx] +=
                        pdf(
                            predDist,
                            yTest[hor]
                        )
                end


                # =================================================
                # Update AR history
                #
                # [yPred, y_t, y_{t-1}, ...]
                # =================================================

                @inbounds begin

                    for k in length(zₜall):-1:2

                        zₜall[k] =
                            zₜall[k - 1]
                    end

                    zₜall[1] =
                        yPred
                end


                # =================================================
                # Update MA-error history
                #
                # [εPred, ε_t, ε_{t-1}, ...]
                # =================================================

                @inbounds begin

                    for k in length(eₜall):-1:2

                        eₜall[k] =
                            eₜall[k - 1]
                    end

                    eₜall[1] =
                        εPred
                end
            end
        end
    end


    # ========================================================
    # Log predictive score
    # ========================================================

    LPS .= log.(
        LPS /
        (
            nIter *
            nPredPerIter
        )
    )


    # ========================================================
    # Posterior predictive median
    # ========================================================

    medianPred =
        vec(
            median(
                yPreds;
                dims = 2
            )
        )


    # ========================================================
    # Absolute forecast errors
    # ========================================================

    errors =
        medianPred[
            forecastHorizons
        ] .-
        yTest[
            forecastHorizons
        ]

    MAE .= abs.(
        errors
    )


    return yPreds, LPS, MAE
end

#using PolyaGammaSamplers

# Uses the same package helpers as PredLocalMultiSAR_SV_gr.
# Requires LinearAlgebra, Statistics, Distributions and the existing DSP helpers.
function PredLocalMultiSAR_EKF_gr(
    nPredPerIter, yTest, zₜall_orig, pFit, season, statTrans,
    μ_T_post, Σ_T_post, Hₜpost, ϕpost, σ²ₙpost, μpost, σₑₜpost,
    ϕ̃post, μ̃post, h̃post, σ̄²ₙpost, forecastHorizons;
    state_var_type::Symbol = :DSP,
    obs_var_type::Symbol = :SV,
    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    SV_freeze::Bool = false,
    INTERCEPT_freeze::Bool = false,
    use_fourier::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    scaling::Bool = false,
    S_T = nothing,
    δ_state::Float64 = 0.0,
    δ_sv::Float64 = 0.0
)
    # 1. Dimensions and validation
    @assert g_fc >= 1 && nPredPerIter >= 1
    @assert δ_state >= 0 && δ_sv >= 0
    @assert state_var_type in (:DSP, :static)
    @assert obs_var_type in (:SV, :SVDSP, :static)
    @assert !use_fourier "Fourier terms are not implemented in this EKF."
    @assert 0 < p_threshold < 1

    n, nIter = size(μ_T_post)
    @assert nIter > 0
    @assert size(Σ_T_post) == (n, n, nIter)
    @assert all(isfinite, μ_T_post) && all(isfinite, Σ_T_post)
    LL = INTERCEPT && intercept_dynamics === :ll
    @assert startcol == (INTERCEPT ? (LL ? 3 : 2) : 1)
    nInnov = n - Int(LL)
    @assert size(Hₜpost) == (nInnov, nIter)
    @assert all(isfinite, Hₜpost)
    @assert length(σₑₜpost) == nIter
    @assert all(isfinite, σₑₜpost) && all(>(0), σₑₜpost)
    if state_var_type == :DSP
        @assert size(ϕpost) == size(μpost) == size(Hₜpost)
        @assert all(isfinite, μpost) && all(abs.(ϕpost) .< 1.0)
    else
        @assert all(Hₜpost .>= 0)
    end
    if obs_var_type in (:SV, :SVDSP) && !SV_freeze
        @assert length(μ̃post) == length(ϕ̃post) == nIter
        @assert all(isfinite, μ̃post) && all(abs.(ϕ̃post) .< 1.0)
        if obs_var_type == :SV
            @assert length(σ̄²ₙpost) == nIter
            @assert all(isfinite, σ̄²ₙpost) && all(σ̄²ₙpost .>= 0)
        else
            @assert length(h̃post) == nIter && all(isfinite, h̃post)
        end
    end
    if scaling && !STATE_fixed
        @assert S_T !== nothing "Supply the actual terminal Fisher scaling matrix."
        @assert size(S_T) == (nInnov, nInnov)
        @assert all(isfinite, S_T)
    end

    # 2. State transition and innovation loading
    A = Matrix{Float64}(LinearAlgebra.I, n, n)
    if LL && !STATE_fixed && !INTERCEPT_freeze
        A[1, 2] = 1.0
    end
    G = zeros(n, nInnov)
    for k in 1:nInnov
        G[k + Int(LL), k] = 1.0
    end
    # Freeze intercept (and slope for LL), AFTER Fisher scaling.
    if INTERCEPT && INTERCEPT_freeze
        G[1:(LL ? 2 : 1), :] .= 0.0
    end
    if scaling && !STATE_fixed
        G = G * S_T
    end
    I_n = Matrix{Float64}(LinearAlgebra.I, n, n)

    # 3. Forecast storage and observation workspaces
    activeLags = FindActiveLagsMultiSAR(pFit, season)
    @assert length(zₜall_orig) >= maximum(activeLags)
    forecastHorizons = sort(unique(filter(h -> 1 <= h <= length(yTest), forecastHorizons)))
    isempty(forecastHorizons) && error("No valid forecast horizons.")
    maxHorizon = maximum(forecastHorizons)
    NPred = nIter * nPredPerIter

   yPreds = fill(NaN, maxHorizon, NPred)
    logLPS = fill(-Inf, maxHorizon)

    # Numerical diagnostics
    n_invalid = 0
    n_zero_R = 0

    invalid_trajectory = falses(NPred)
    invalid_horizon = zeros(Int, NPred)

    n_valid_LPS = zeros(Int, maxHorizon)

    cache = build_sarma_cache(pFit, season, activeLags; T=Float64)
    nreg = length(activeLags)
    npar = n - startcol + 1
    reg_terms = zeros(nreg)
    Jg = zeros(nreg, npar)
    C̄ = zeros(1, n)
    J = view(C̄, 1, :)
    x = zeros(nreg)
    Cargs = [x]

    # 4. Posterior mixture: each trajectory starts from its conditional filter
    for i in 1:nIter, j in 1:nPredPerIter
        col = (i - 1) * nPredPerIter + j
        zₜall = copy(zₜall_orig)
        θ = copy(@view μ_T_post[:, i])
        P = Matrix(@view Σ_T_post[:, :, i])
        P = (P + P') / 2
        # No zeroing of P: integrate terminal uncertainty even if states are frozen.
        if state_var_type == :DSP
            h = copy(@view Hₜpost[:, i])
            μ = @view μpost[:, i]
            ϕ = @view ϕpost[:, i]
            phi_eff_state = ϕ .^ g_fc
            cg_state = [grouped_Z_scale(phi_k, g_fc) for phi_k in ϕ]
            σθ = similar(h)
        else
            σθ = sqrt.(@view Hₜpost[:, i])
        end
        σₑₜ = σₑₜpost[i]
        if obs_var_type == :SV && !SV_freeze
            h̃ = 2.0 * log(σₑₜ)
            μ̃, ϕ̃, σ̄²ₙ = μ̃post[i], ϕ̃post[i], σ̄²ₙpost[i]
        elseif obs_var_type == :SVDSP && !SV_freeze
            hstar = 2.0 * log(σₑₜ)
            h̃ = h̃post[i]
            μ̃, ϕ̃ = μ̃post[i], ϕ̃post[i]
            phi_eff_sv = ϕ̃^g_fc
            cg_sv = grouped_Z_scale(ϕ̃, g_fc)
        end

        for hor in 1:maxHorizon
            new_group = (hor - 1) % g_fc == 0

            # 5. State prediction at forecasting group boundaries
            if new_group && !STATE_fixed
                if state_var_type == :DSP
                    if !H_freeze
                        for k in eachindex(h)
                            ξ = rand(PolyaGammaPSWSampler(1, 0.0))
                            η = cg_state[k] / sqrt(ξ + δ_state) * randn()
                            h[k] = μ[k] + phi_eff_state[k] * (h[k] - μ[k]) + η
                        end
                    end
                    σθ .= true_f.(h ./ 2)
                end
                # Q = G Diagonal(σθ.^2) G'. Form via square-root loading.
                LQ = G .* reshape(σθ, 1, :)
                θ = A * θ
                P = A * P * A' + LQ * LQ'
                P = (P + P') / 2
            end

            # 6. Observation volatility: same as simulation function
            if SV_freeze || obs_var_type == :static
                σₑₜ = σₑₜpost[i]
            elseif new_group
                if obs_var_type == :SV
                    # Standard SV inputs must already be on forecasting scale.
                    h̃ = μ̃ + ϕ̃ * (h̃ - μ̃) + sqrt(σ̄²ₙ) * randn()
                    σₑₜ = true_f(h̃ / 2)
                elseif obs_var_type == :SVDSP
                    ξ_sv = rand(PolyaGammaPSWSampler(1, 0.0))
                    η_sv = cg_sv / sqrt(ξ_sv + δ_sv) * randn()
                    h̃ = μ̃ + phi_eff_sv * (h̃ - μ̃) + η_sv
                    hstar += true_f(h̃ / 2) * randn()
                    σₑₜ = true_f(hstar / 2)
                end
            end

            # 7. Nonlinear observation mean and EKF Jacobian at every horizon
            x .= view(zₜall, activeLags)
            # Match the clipping convention of the previous EKF implementation.
            if statTrans == "partials"
                clamp_partials!(θ, startcol, p_threshold)
            end
            θ_work = view(θ, startcol:n)
            MultiSARMAtoReg_cached!(reg_terms, θ_work, cache;
                threshold=p_threshold, ztrans=statTrans, negative_signs=true)
            pred_mean = dot(x, reg_terms) + (INTERCEPT ? θ[1] : 0.0)
            fill!(C̄, 0.0)
            jacobian_C_fast!(C̄, reg_terms, Jg, θ, Cargs, cache;
                INTERCEPT=INTERCEPT, ztrans=statTrans,
                startcol=startcol, negative_signs=true)

        # ==========================================================
        # 8. Integrate coefficient states in the predictive Gaussian
        # ==========================================================

        PJ = P * J

        R = σₑₜ^2

        S = dot(J, PJ) + R

        # ----------------------------------------------------------
        # Numerical diagnostics
        # ----------------------------------------------------------

        if R == 0.0
            n_zero_R += 1
        end

        # ----------------------------------------------------------
        # Check predictive distribution
        # ----------------------------------------------------------

        if !isfinite(pred_mean) ||
        !isfinite(R) ||
        R < 0.0 ||
        !isfinite(S) ||
        S <= 0.0 ||
        !all(isfinite, P) ||
        !all(isfinite, PJ)

            n_invalid += 1

            invalid_trajectory[col] = true
            invalid_horizon[col] = hor

            # Report the first five numerical failures
            if n_invalid <= 5

                @warn "Invalid EKF predictive distribution" i j hor S R

                @show σₑₜ
                @show extrema(P)
                @show extrema(θ)

                if !STATE_fixed || state_var_type == :static
                    @show extrema(σθ)
                end

                if obs_var_type == :SVDSP && !SV_freeze
                    @show hstar h̃
                end

            end

            # Terminate only this trajectory.
            # Previous horizons remain available for LPS.
            yPreds[hor:end, col] .= NaN

            break

        end

        # ----------------------------------------------------------
        # Conditional Gaussian predictive distribution
        # ----------------------------------------------------------

        predDist = Normal(pred_mean, sqrt(S))

        # ----------------------------------------------------------
        # Log predictive density contribution
        # ----------------------------------------------------------

        if hor in forecastHorizons

            lp = logpdf(predDist, yTest[hor])

            if !isnan(lp)

                old = logLPS[hor]

                if old == -Inf

                    logLPS[hor] = lp

                elseif lp != -Inf

                    a = max(old, lp)

                    logLPS[hor] =
                        a + log1p(exp(min(old, lp) - a))

                end

                n_valid_LPS[hor] += 1

            end

        end

        # ----------------------------------------------------------
        # Simulate future observation
        # ----------------------------------------------------------

        yPred = rand(predDist)

        if !isfinite(yPred)

            n_invalid += 1

            invalid_trajectory[col] = true
            invalid_horizon[col] = hor

            yPreds[hor:end, col] .= NaN

            break

        end

        yPreds[hor, col] = yPred

        # ==========================================================
        # 9. EKF update conditional on simulated observation
        # ==========================================================

        K = PJ / S

        θ += K * (yPred - pred_mean)

        if statTrans == "partials"

            clamp_partials!(
                θ,
                startcol,
                p_threshold
            )

        end

        # ----------------------------------------------------------
        # Joseph covariance update
        # ----------------------------------------------------------

        B = I_n - K * J'

        P = B * P * B' + R * (K * K')

        P = (P + P') / 2

        # ----------------------------------------------------------
        # Validate updated filtering distribution
        # ----------------------------------------------------------

        if !all(isfinite, θ) || !all(isfinite, P)

            n_invalid += 1

            invalid_trajectory[col] = true
            invalid_horizon[col] = hor

            if n_invalid <= 5
                @warn "Invalid EKF posterior update" i j hor
            end

            # The current observation was generated successfully,
            # but subsequent forecasts cannot be propagated.

            yPreds[hor+1:end, col] .= NaN

            break

        end

        # ==========================================================
        # 10. Update lag history
        # ==========================================================

        for k in length(zₜall):-1:2

            zₜall[k] = zₜall[k - 1]

        end

        zₜall[1] = yPred

        end
    end

        # ==========================================================
        # 11. Forecast evaluation
        # ==========================================================

        # ----------------------------------------------------------
        # Log predictive score
        # ----------------------------------------------------------

        # Retain the original number of predictive trajectories
        # in the mixture denominator.
        #
        # Numerically unavailable density contributions are
        # effectively treated as zero.

        LPS = logLPS[forecastHorizons] .- log(NPred)

        # Alternative diagnostic:
        # LPS conditional on successful density evaluation

        LPS_valid = [
            n_valid_LPS[h] > 0 ?
                logLPS[h] - log(n_valid_LPS[h]) :
                NaN
            for h in forecastHorizons
        ]

        # ----------------------------------------------------------
        # Identify complete, numerically valid trajectories
        # ----------------------------------------------------------

        valid_complete = .!invalid_trajectory .&
            vec(all(isfinite, yPreds; dims=1))

        n_complete = count(valid_complete)

        @assert n_complete > 0 "No valid predictive trajectories."

        # Mark all numerically failed trajectories as invalid
        # for your external forecast evaluation script.

        yPreds[:, .!valid_complete] .= NaN

        # ----------------------------------------------------------
        # Predictive median based on complete trajectories
        # ----------------------------------------------------------

        medianPred = vec(
            median(
                yPreds[:, valid_complete];
                dims = 2
            )
        )

        MAE = abs.(
            medianPred[forecastHorizons] .-
            yTest[forecastHorizons]
        )

        # ==========================================================
        # 12. Numerical diagnostics
        # ==========================================================

        println("\nEKF forecasting diagnostics")
        println("------------------------------------------")

        @show NPred
        @show n_complete
        @show n_invalid
        @show n_zero_R

        invalid_pct = 100 * count(!, valid_complete) / NPred

        @show invalid_pct

        @show n_valid_LPS[forecastHorizons]

        @show NPred .- n_valid_LPS[forecastHorizons]

        @show mean(LPS)
        @show mean(LPS_valid)

        if any(invalid_trajectory)

            println("\nNumerical failures by forecast horizon:")

            for h in 1:maxHorizon

                n_failed_h = count(==(h), invalid_horizon)

                if n_failed_h > 0

                    println(
                        "Horizon ", h,
                        ": ", n_failed_h,
                        " failed trajectories"
                    )

                end

            end

        end

        return yPreds, LPS, MAE
end



function PredLocalMultiSAR_EKF_gr_test(
    nPredPerIter, yTest, zₜall_orig, pFit, season, statTrans,
    θₜpost, Hₜpost, ϕpost, σ²ₙpost, μpost, σₑₜpost,
    ϕ̃post, μ̃post, h̃post, σ̄²ₙpost, forecastHorizons;
    state_var_type::Symbol = :DSP,
    obs_var_type::Symbol = :static,
    g_fc::Int = 1,
    INTERCEPT::Bool = true,
    H_freeze::Bool = false,
    STATE_fixed::Bool = false,
    use_fourier::Bool = false,
    intercept_dynamics::Union{Symbol,Nothing},
    startcol::Int,
    p_threshold::Float64 = 0.99,
    δ_k::Float64 = 0.0
)

    # Dimensions and forecast storage
    n, nIter = size(θₜpost)
    NPred = nIter * nPredPerIter
    activeLags = FindActiveLagsMultiSAR(pFit, season)
    nreg = length(activeLags)
    npar = INTERCEPT ? n - startcol + 1 : n

    forecastHorizons = sort(unique(filter(h -> 1 <= h <= length(yTest), forecastHorizons)))
    maxHorizon = maximum(forecastHorizons)

    yPreds = zeros(maxHorizon, NPred)
    LPS = zeros(maxHorizon)

    # SAR transformation and Jacobian buffers
    cache = build_sarma_cache(pFit, season, activeLags; T=Float64)
    reg_terms = zeros(nreg)
    Jg = zeros(nreg, npar)
    C̄ = zeros(1, n)
    J = view(C̄, 1, :)
    x = zeros(nreg)
    Cargs = [x]

    # State transition matrix: RW or local linear intercept
    A = Matrix{Float64}(LinearAlgebra.I, n, n)
    LL = INTERCEPT && intercept_dynamics === :ll
    if LL
        A[1, 2] = 1.0
    end

    # Posterior draws and predictive trajectories
    for i in 1:nIter, j in 1:nPredPerIter

        col = (i - 1) * nPredPerIter + j
        zₜall = copy(zₜall_orig)

        # Condition on sampled terminal state: initial covariance is zero
        θ = copy(θₜpost[:, i])
        P = zeros(n, n)

        # State innovation variance initialization
        if state_var_type == :DSP
            h = copy(Hₜpost[:, i])
            μ = view(μpost, :, i)
            ϕ = view(ϕpost, :, i)
            σθ = similar(h)
        elseif state_var_type == :static
            σθ = sqrt.(Hₜpost[:, i])
        else
            error("Unknown state_var_type")
        end

        # Observation variance initialization
        σₑₜ = σₑₜpost[i]

        if obs_var_type == :SV
            h̃ = log(σₑₜ^2)
            μ̃, ϕ̃, σ̄²ₙ = μ̃post[i], ϕ̃post[i], σ̄²ₙpost[i]
        elseif obs_var_type == :SVDSP
            hstar, h̃ = log(σₑₜ^2), h̃post[i]
            μ̃, ϕ̃ = μ̃post[i], ϕ̃post[i]
        end

        # Recursive forecasting
        for hor in 1:maxHorizon

            # State prediction at group boundaries
            if (hor - 1) % g_fc == 0

                # Simulate DSP log innovation variances
                if state_var_type == :DSP
                    if !H_freeze
                        for k in eachindex(h)
                            ξ = rand(PolyaGammaPSWSampler(1, 0.0))
                            cg = grouped_Z_scale(ϕ[k], g_fc)
                            h[k] = μ[k] + ϕ[k]^g_fc * (h[k] - μ[k]) +
                                   cg * randn() / sqrt(ξ + δ_k)
                        end
                    end
                    σθ .= true_f.(h ./ 2)
                end

                # EKF state prediction instead of state simulation
                if !STATE_fixed
                    if LL
                        θ = A * θ
                        P = A * P * A' + Diagonal([0.0; σθ.^2])
                    else
                        P += Diagonal(σθ.^2)
                    end
                end
            end

            # Observation variance evolution
            if obs_var_type == :SV
                h̃ = μ̃ + ϕ̃ * (h̃ - μ̃) + sqrt(σ̄²ₙ) * randn()
                σₑₜ = true_f(h̃ / 2)
            elseif obs_var_type == :SVDSP
                ξ_sv = rand(PolyaGammaPSWSampler(1, 0.0))
                h̃ = μ̃ + ϕ̃ * (h̃ - μ̃) + randn() / sqrt(ξ_sv + δ_k)
                hstar += true_f(h̃ / 2) * randn()
                σₑₜ = true_f(hstar / 2)
            elseif obs_var_type == :static
                σₑₜ = σₑₜpost[i]
            else
                error("Unknown obs_var_type")
            end

            # Lagged observations, including simulated future observations
            x .= view(zₜall, activeLags)

            # Clip predicted state mean
            clamp_partials!(θ, startcol, p_threshold)

            # Transform state mean to stable SAR coefficients
            θ_work = INTERCEPT ? view(θ, startcol:n) : θ

            MultiSARMAtoReg_cached!(reg_terms, θ_work, cache;
                threshold=p_threshold, ztrans=statTrans, negative_signs=true)

            # Nonlinear predictive mean
            pred_mean = dot(x, reg_terms) + (INTERCEPT ? θ[1] : 0.0)

            # Analytical Jacobian
            fill!(C̄, 0.0)
            jacobian_C_fast!(C̄, reg_terms, Jg, θ, Cargs, cache,
                INTERCEPT=INTERCEPT, ztrans=statTrans,
                startcol=startcol, negative_signs=true)

            # Predictive variance: state uncertainty + observation noise
            PJ = P * J
            R = σₑₜ^2
            S = dot(J, PJ) + R

            # Approximate conditional Gaussian predictive distribution
            predDist = Normal(pred_mean, sqrt(S))

            # Evaluate density at actual observation and simulate future y
            LPS[hor] += pdf(predDist, yTest[hor])
            yPred = rand(predDist)
            yPreds[hor, col] = yPred

            # EKF update conditional on simulated observation
            K = PJ / S
            θ += K * (yPred - pred_mean)

            # Clip updated state mean, as during estimation
            clamp_partials!(θ, startcol, p_threshold)

            # Joseph covariance update for numerical stability
            B = LinearAlgebra.I - K * J'
            P = B * P * B' + R * (K * K')
            P = (P + P') / 2

            # Recursive lag update
            for k in length(zₜall):-1:2
                zₜall[k] = zₜall[k - 1]
            end
            zₜall[1] = yPred
        end
    end

    # Log marginal predictive densities
    LPS = log.(LPS[forecastHorizons] ./ NPred)

    # Posterior predictive median and absolute errors
    medianPred = vec(median(yPreds; dims=2))
    MAE = abs.(medianPred[forecastHorizons] .- yTest[forecastHorizons])

    return yPreds, LPS, MAE
end