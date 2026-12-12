# Deterministic reference mean for TV-SAR. Load after Gibbs.jl in TVSAR_FORECAST.
# The disabled branch delegates to the original sampler without changing its inputs or RNG.

# B_t = (1, sin(2πt/P), cos(2πt/P), ..., sin(2πKt/P), cos(2πKt/P)).
# t = 1 is the first modeled observation; nonpositive t are presample times.
function reference_mean_basis(times, period::Real, K::Integer)
    @assert isfinite(period) && period > 0 && K >= 0
    B = ones(Float64, length(times), 1 + 2*K)
    @inbounds for (i,t) in enumerate(times), k in 1:K
        B[i,2*k] = sinpi(2.0*k*t/period)
        B[i,2*k+1] = cospi(2.0*k*t/period)
    end
    return B
end

# D_t = B_t - Σ_j a_{j,t} B_{t-l_j}. Coefficients are constant within each group.
# Use harmonic shift identities to avoid a T_all × nlag × K array.
function reference_mean_design!(D, B, a_group, sinlag, coslag, g::Int, p::Int)
    K = size(sinlag,2)
    @assert size(D,1) == size(a_group,2)*g && size(D,2) == 1+2*K
    @inbounds for b in axes(a_group,2)
        lo, hi = (b-1)*g+1, b*g
        a0 = 1.0
        for j in axes(a_group,1)
            a0 -= a_group[j,b]
        end
        for t in lo:hi
            D[t,1] = a0
        end
        for k in 1:K
            ac, ashift = 1.0, 0.0
            for j in axes(a_group,1)
                ac -= a_group[j,b]*coslag[j,k]
                ashift += a_group[j,b]*sinlag[j,k]
            end
            for t in lo:hi
                s, c = B[p+t,2*k], B[p+t,2*k+1]
                D[t,2*k] = ac*s + ashift*c
                D[t,2*k+1] = ac*c - ashift*s
            end
        end
    end
    return D
end

# Accumulate Gaussian sufficient statistics using diagonal observation variances.
function reference_mean_precision!(Q,rhs,D,r,σ²)
    q = length(rhs)
    @inbounds for t in eachindex(r)
        w = inv(σ² isa Real ? σ² : σ²[t])
        wr = w*r[t]
        for k in 1:q
            dk = D[t,k]
            rhs[k] += dk*wr
            for j in 1:k
                Q[j,k] += D[t,j]*dk*w
            end
        end
    end
    return nothing
end

# Gaussian conditional for level and harmonics, including the presample density
# when the presample is sampled. Q uses upper-triangular storage.
function draw_reference_mean!(coef,Q,rhs,D,r0,σ²,prior_prec; Bpre=nothing,xpre=nothing,σy=1.0)
    fill!(Q,0.0)
    fill!(rhs,0.0)
    q = length(coef)
    @inbounds for k in 1:q
        Q[k,k] = prior_prec[k]
    end
    reference_mean_precision!(Q,rhs,D,r0,σ²)
    if !isnothing(Bpre)
        reference_mean_precision!(Q,rhs,Bpre,xpre,σy)
    end
    F = cholesky!(Symmetric(Q,:U))
    coef .= F \ rhs
    coef .+= F.U \ randn(q)
    return coef
end

# Raw presample conditional, using the existing sparse workspace structure.
# u[i] = x_{1-i}; prior N(m_pre, σy I), i.e. zero-centered presample deviations.
# m_pre is in chronological order, t=1-p,...,0.
# UP includes the CHOLMOD permutation, unlike U alone.
function draw_reference_presample!(ws,Y,a,lags,c,σ²,σy,m_pre)
    Q, posmap, rhs, idxs, coefs = ws.Q, ws.posmap, ws.b, ws.idxs, ws.coefs
    p = length(ws.u)
    @assert length(Y)==p && length(c)==p && length(σ²)==p && length(m_pre)==p && size(a)==(length(lags),p)
    fill!(Q.nzval,0.0)
    fill!(rhs,0.0)
    @inbounds for j in 1:p
        Q.nzval[posmap[(j,j)]] = inv(σy)
        rhs[j] = m_pre[p-j+1]/σy
    end
    @inbounds for t in 1:p
        w = inv(σ²[t])
        r = Y[t]-c[t]
        n = 0
        for j in eachindex(lags)
            tl = t-lags[j]
            aj = a[j,t]
            if tl >= 1
                r -= aj*Y[tl]
            else
                n += 1
                idxs[n] = 1-tl
                coefs[n] = aj
            end
        end
        for j in 1:n
            ij, aj = idxs[j], coefs[j]
            rhs[ij] += w*aj*r
            for k in j:n
                ik, ak = idxs[k], coefs[k]
                Q.nzval[posmap[(min(ij,ik),max(ij,ik))]] += w*aj*ak
            end
        end
    end
    F = cholesky(Symmetric(Q,:U))
    ws.u .= F \ rhs
    randn!(ws.z)
    ws.u .+= F.UP \ ws.z
    return ws.u
end

# Refresh all centered responses AND lagged observations, not just the first row.
function reference_mean_regressors!(yg, Cargs, Y, Zraw, mean_ext, lags, p::Int, g::Int)
    @inbounds for b in eachindex(yg), j in 1:g
        t = (b-1)*g+j
        yg[b][j] = Y[t] - mean_ext[p+t]
        for k in eachindex(lags)
            Cargs[b][j][k] = Zraw[t,k] - mean_ext[p+t-lags[k]]
        end
    end
    return nothing
end

# The original Gibbs sampler remains untouched. For the new model the constant is
# part of the deterministic reference mean, not an additional conditional intercept.
function GibbsSamplerTVSAR_reference_mean(y_g, Y, priorSettings, modelSettings, algoSettings; save_filtering::Bool=false, ν_student::Float64=5.0)
    if !get(modelSettings,:seasonal_mean,false)
        return GibbsSamplerTVSARMA_full(y_g,Y,priorSettings,modelSettings,algoSettings; save_filtering=save_filtering,ν_student=ν_student)
    end

    # Settings (same positional interface as the original sampler).
    ϕ₀, κ₀, m₀, σ₀, ν₀, ψ₀, μ₀, Σ₀, σₑ, alpha_sigma, beta_sigma, alpha_sigma_hat, α_ukf, β_ukf, κ_ukf, x_mean, sd = priorSettings
    nBurn, nIter, INTERCEPT, resid_label, method_label, model_type, SAR_conditional, obs_var_type, state_var_type, ma_regressor_type, clipped_partials, p_threshold, presample_AR, presample_MA, scaling, FisherInfo, normalization, fixed_scaling, nCalibScale, freeze_iter, thin_factor = algoSettings
    nPerGroup, s1, p1, s2, p2, p_max, nLags, iterations, Cargs_input, Z_input, activeLags_ma, activeLags_ar, cache_ma, cache_ar, ztrans, updateσₙ, nMixComp, α, β, ϕ̄₀, κ̄₀, m̄₀, σ̄₀, ν̄₀, ψ̄₀, ϕ̄v, μ̄v, σ̄²ₙ, intercept_dynamics, T_use = modelSettings
    @assert model_type == :SAR "Reference-mean sampler supports only SAR."
    @assert !INTERCEPT "Set INTERCEPT=false: the constant β_mean is estimated jointly with the Fourier coefficients."
    @assert scaling == :none "Reference-mean Fisher scaling has not been implemented."
    @assert !save_filtering "Reference-mean terminal EKF storage is not implemented yet; use save_filtering=false."
    @assert SAR_conditional || presample_AR == :posterior "Use posterior presample sampling for the reference mean."
    @assert obs_var_type in (:static,:SV,:SVDSP,:StudentT) && state_var_type in (:DSP,:static)
    @assert nPerGroup > 0 && thin_factor > 0 && nBurn >= 0 && nIter-nBurn >= thin_factor
    @assert method_label == :iekf && iterations == 1 "First reference-mean version uses the validated sequential EKF (one iteration)."

    T = length(y_g)
    T_all = length(Y)
    p = maximum(activeLags_ar)
    kl = length(activeLags_ar)
    @assert T>0 && T*nPerGroup == T_all && all(length(y)==nPerGroup for y in y_g)
    @assert all(isfinite,Y) && all(isfinite,Z_input) && length(unique(activeLags_ar))==kl && all(>(0),activeLags_ar)
    @assert p == p_max[1] && size(Z_input) == (T_all,kl) && nLags == sum(p1) == length(μ₀)
    @assert SAR_conditional || T_all >= p
    @assert size(Σ₀) == (nLags,nLags) && length(σₑ)==T_all && all(isfinite,σₑ) && all(>(0),σₑ)
    nThin = div(nIter-nBurn,thin_factor)
    thin_idx = 0

    # Reference-mean prior and Fourier buffers (independent, zero-centered priors).
    period_mean = get(modelSettings,:period_mean,364)
    K_mean = get(modelSettings,:K_mean,2)
    σ₀_mean_fourier = get(modelSettings,:σ₀_mean_fourier,0.1)
    σ₀_mean_level = get(modelSettings,:σ₀_mean_level,1.0)
    @assert K_mean isa Integer && K_mean >= 1 && isfinite(period_mean) && period_mean > 2*K_mean
    @assert isfinite(σ₀_mean_fourier) && σ₀_mean_fourier > 0 && isfinite(σ₀_mean_level) && σ₀_mean_level > 0
    q = 1+2*K_mean
    B_mean = reference_mean_basis(1-p:T_all,period_mean,K_mean)
    sinlag = [sinpi(2.0*k*l/period_mean) for l in activeLags_ar, k in 1:K_mean]
    coslag = [cospi(2.0*k*l/period_mean) for l in activeLags_ar, k in 1:K_mean]
    mean_coef = zeros(q)
    mean_coef_post = zeros(q,nThin)
    mean_ext = zeros(p+T_all)
    D_mean = zeros(T_all,q)
    Q_mean = zeros(q,q)
    rhs_mean = zeros(q)
    prior_prec = fill(inv(σ₀_mean_fourier^2),q)
    prior_prec[1] = inv(σ₀_mean_level^2)
    r0 = zeros(T_all)
    det_effect = zeros(T_all)
    residuals = zeros(T_all)
    # Separate raw regressors from centered filter inputs; never mutate the caller's data.
    Zraw = Matrix{Float64}(Z_input)
    yg_centered = [zeros(nPerGroup) for b in 1:T]
    Cargs_centered = [[zeros(kl) for j in 1:nPerGroup] for b in 1:T]
    Σₑ_g = [zeros(nPerGroup) for b in 1:T]

    # Independent Gaussian prior for presample deviations, centered at the reference mean.
    # Retain the baseline variance convention; include this density in the mean update.
    σy = var(view(Y,1:min(30,T_all)))
    σy_override = get(modelSettings,:reference_presample_variance,nothing)
    if !isnothing(σy_override)
        σy = Float64(σy_override)
    end
    @assert SAR_conditional || (isfinite(σy) && σy>0) "Specify a positive reference_presample_variance if the initial sample has zero variance."
    ws_presample = SAR_conditional ? nothing : build_presample_workspace(p,activeLags_ar)
    init_y = zeros(p)  # chronological t=1-p,...,0, on the raw transformed data scale
    if !SAR_conditional
        @inbounds for t in 1:p, j in 1:kl
            tl = t-activeLags_ar[j]
            if tl <= 0
                init_y[p+tl] = Zraw[t,j]
            end
        end
    end

    # Original DSP setup, now for AR coefficient states only.
    ω, m, v = SetUpLogChi2Mixture(nMixComp,1)
    mixLogχ²₁ = prepare_logchi2_mix10(ω,m,v)
    postDist = zeros(T,nMixComp)
    μ = fill(m₀,nLags)
    H = fill(m₀,T,nLags)
    H̃ = H .- m₀
    ξ = ones(T,nLags)
    ϕ = fill(ϕ₀,nLags)
    S = zeros(Int,T,nLags)
    σ²ₙ = ones(nLags)
    Dᵩ = BandedMatrix(-1=>repeat([-ϕ[1]],T-1),0=>Ones(T))
    zprev_buf, zcurr_buf = zeros(T-1), zeros(T-1)
    prop_sd_phi, acc_phi = fill(0.05,nLags), zeros(Int,nLags)
    static_var = state_var_type == :static ? exp.(H[1,:]) : zeros(nLags)
    A = Matrix{Float64}(LinearAlgebra.I,nLags,nLags)
    B = zeros(nLags)
    U = zeros(T,1)
    ws = IEKFWorkspace(nLags,nPerGroup,kl,sum(p1); T=Float64)
    ϕ_mat = zeros(kl,T)
    ϕ_expanded = zeros(kl,T_all)

    # Original observation-noise and seasonal-volatility initialization.
    σₑ = reshape(copy(σₑ),:,1)
    if obs_var_type == :StudentT
        σ²_student, λ_student, σₑ = init_student_t_noise(σₑ,T_all)
        λ_student .= 1.0
        σₑ .= reshape(sqrt.(σ²_student ./ λ_student),:,1)
    end
    σₑ² = similar(σₑ)
    σ0 = σₑ[1]
    seasonal_SV = get(modelSettings,:seasonal_SV,false)
    period_SV = get(modelSettings,:period_SV,364)
    K_SV = seasonal_SV ? get(modelSettings,:K_SV,1) : 0
    σ₀_SV_fourier = get(modelSettings,:σ₀_SV_fourier,1.0)
    @assert !seasonal_SV || obs_var_type in (:SV,:SVDSP)
    @assert K_SV>=0 && period_SV>0 && σ₀_SV_fourier>0
    @assert !(seasonal_SV && obs_var_type==:SVDSP && nPerGroup==1) "Ungrouped seasonal SVDSP is not implemented in the baseline."
    F_sv = build_sv_fourier(T_all,period_SV,K_SV)
    γ_sv, f_sv = zeros(2*K_SV), zeros(T_all)
    if obs_var_type in (:SV,:SVDSP)
        T_sv = nPerGroup > 1 ? T : T_all
        h̄ = fill(Float64(m̄₀),T_sv)
        h̃ = h̄ .- m̄₀
        hstar = fill(Float64(m̄₀),T_sv+1)
        ξ̄ = ones(T_sv)
        postDistsv, Ssv = zeros(T_sv,nMixComp), zeros(Int,T_sv)
        σₑ_g = zeros(T_sv)
        ws_svdsp = obs_var_type==:SVDSP && nPerGroup>1 ? GroupedSVDSPWorkspace(T_all,T) : nothing
        μ̃post, ϕ̃post, h̃post = zeros(T_sv,nThin), zeros(T_sv,nThin), zeros(T_sv,nThin)
        σ̄²ₙpost = zeros(T_sv,nThin)
        γ_sv_post, h_sv_terminal_post = zeros(2*K_SV,nThin), zeros(nThin)
    end

    # Posterior storage: preserve the baseline tuple layout and append reference mean metadata.
    θpost, Hpost = zeros(T,nLags,nThin), zeros(T,nLags,nThin)
    ϕpost, μpost = zeros(nLags,nThin), zeros(nLags,nThin)
    σₑpost = obs_var_type in (:SV,:SVDSP) ? zeros(T,nThin) : zeros(nThin)
    λ_student_post = obs_var_type==:StudentT ? zeros(T_all,nThin) : nothing
    static_state_var = zeros(nLags,nThin)
    y_mx = zeros(p,1,nThin)
    cond_mean_post = zeros(T_all)
    intercept_true = zeros(nThin,T)  # compatibility slot for conditional SV/SVDSP

    for i in 1:nIter
        # 1. FFBS conditional on the current reference mean and raw presample.
        mul!(mean_ext,B_mean,mean_coef)
        reference_mean_regressors!(yg_centered,Cargs_centered,Y,Zraw,mean_ext,activeLags_ar,p,nPerGroup)
        @. σₑ² = σₑ*σₑ
        @assert all(isfinite,σₑ²) && all(>(0),σₑ²) "Invalid measurement variances."
        @inbounds for b in 1:T, j in 1:nPerGroup
            Σₑ_g[b][j] = σₑ²[(b-1)*nPerGroup+j]
        end
        Σₙ = state_var_type==:DSP ? LogVol2Covs(H) : Vol2Covs(static_var)
        state = FFBSx(U,yg_centered,A,B,Cargs_centered,Σₑ_g,Σₙ,μ₀,Σ₀,iterations,α_ukf,β_ukf,κ_ukf,ws; resid_check=resid_label,mode=method_label,startcol=1,INTERCEPT=false,negative_signs=true,cache=cache_ar,ztrans=ztrans,clipped_partials=clipped_partials,p_threshold=p_threshold,intercept_dynamics=intercept_dynamics,scaled=false,return_filtering=false)

        # 2. State innovation variance: original DSP/static updates.
        omega = diff(state,dims=1)
        if state_var_type == :DSP
            if nPerGroup == 1
                update_dsp!(omega,S,H,H̃,ξ,ϕ,μ,σ²ₙ,ϕ₀,κ₀,m₀,σ₀,ν₀,ψ₀,mixLogχ²₁,m,v,postDist,Dᵩ; offset=eps(),updateσₙ=updateσₙ,α=α,β=β)
            else
                update_dsp_grouped!(omega,S,H,H̃,ξ,ϕ,μ,σ²ₙ,ϕ₀,κ₀,m₀,σ₀,ν₀,ψ₀,mixLogχ²₁,m,v,postDist,Dᵩ; g=nPerGroup,zprev_buf=zprev_buf,zcurr_buf=zcurr_buf,prop_sd_phi=prop_sd_phi,acc_phi=acc_phi,updateσₙ=updateσₙ,α=α,β=β,INTERCEPT=false)
            end
        else
            static_var .= compute_noise_SARMA(alpha_sigma+size(omega,1)/2,beta_sigma,omega)
        end
        @views @inbounds for b in 1:T
            MultiSARMAtoReg_cached!(ϕ_mat[:,b],state[b+1,:],cache_ar; ztrans=ztrans,negative_signs=true)
        end
        expand_grouped_states_fast!(ϕ_expanded,ϕ_mat,nPerGroup,T_all)

        # 3. Effective Fourier regression and raw presample conditional.
        reference_mean_design!(D_mean,B_mean,ϕ_mat,sinlag,coslag,nPerGroup,p)
        if !SAR_conditional
            mul!(det_effect,D_mean,mean_coef)
            # y_t = D_t*coef + Σ_j a_{j,t} y_{t-l_j} + ε_t.
            # Same Gaussian precision construction, with permutation-aware sparse sampling.
            u = draw_reference_presample!(ws_presample,view(Y,1:p),view(ϕ_expanded,:,1:p),activeLags_ar,view(det_effect,1:p),view(σₑ²,1:p),σy,view(mean_ext,1:p))
            @inbounds for j in 1:p
                init_y[p-j+1] = u[j]
            end
            @inbounds for t in 1:p, j in 1:kl
                tl = t-activeLags_ar[j]
                if tl <= 0
                    Zraw[t,j] = init_y[p+tl]
                end
            end
        end

        # 4. Draw deterministic level and harmonics jointly, on the reference-mean scale.
        @inbounds for t in 1:T_all
            z = Y[t]
            for j in 1:kl
                z -= ϕ_expanded[j,t]*Zraw[t,j]
            end
            r0[t] = z
        end
        if SAR_conditional
            draw_reference_mean!(mean_coef,Q_mean,rhs_mean,D_mean,r0,σₑ²,prior_prec)
        else
            draw_reference_mean!(mean_coef,Q_mean,rhs_mean,D_mean,r0,σₑ²,prior_prec; Bpre=view(B_mean,1:p,:),xpre=init_y,σy=σy)
        end
        mul!(det_effect,D_mean,mean_coef)
        @. residuals = r0-det_effect

        # 5. Observation noise: same update functions as in the original sampler.
        if obs_var_type == :SV
            h̄, ϕ̄v, μ̄v, σ̄²ₙ = UpdateErrorVolatility_Gaussian_grouped!(residuals,h̄,ϕ̄v,μ̄v,σ̄²ₙ,ϕ̄₀,κ̄₀,m̄₀,σ̄₀,ν̄₀,ψ̄₀,mixLogχ²₁,m,v; g=nPerGroup,offsetSV=eps(),f_sv=seasonal_SV ? f_sv : nothing)
            if seasonal_SV
                update_sv_seasonality!(γ_sv,residuals,h̄,F_sv,mixLogχ²₁,m,v; g=nPerGroup,prior_sd=σ₀_SV_fourier,offsetSV=eps())
                compute_sv_seasonality!(f_sv,F_sv,γ_sv)
                expand_seasonal_sv_sd!(σₑ,h̄,f_sv,nPerGroup)
            else
                expand_gaussian_sv_sd!(σₑ,h̄,nPerGroup)
            end
        elseif obs_var_type == :SVDSP
            if nPerGroup > 1
                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v = UpdateErrorVolatility_DSP_grouped(residuals,h̄,hstar,h̃,ξ̄,ϕ̄v,μ̄v,ϕ̄₀,κ̄₀,m̄₀,σ̄₀,ν̄₀,ψ̄₀,mixLogχ²₁,postDistsv,m,v,Ssv,σ0^2,ws_svdsp; g=nPerGroup,σ̄²ₙ=1.0,offsetSV=eps(),f_sv=seasonal_SV ? f_sv : nothing)
                if seasonal_SV
                    h_sv = view(hstar,2:length(hstar))
                    update_sv_seasonality!(γ_sv,residuals,h_sv,F_sv,mixLogχ²₁,m,v; g=nPerGroup,prior_sd=σ₀_SV_fourier,offsetSV=eps())
                    compute_sv_seasonality!(f_sv,F_sv,γ_sv)
                    expand_seasonal_sv_sd!(σₑ,h_sv,f_sv,nPerGroup)
                else
                    @inbounds for b in 1:T
                        σₑ_g[b] = exp(hstar[b+1]/2)
                    end
                    expand_sigma_grouped!(σₑ,σₑ_g,nPerGroup,T_all; divide_by_sqrt_group=false)
                end
            else
                hstar, h̄, h̃, Ssv, ξ̄, ϕ̄v, μ̄v = UpdateErrorVolatility_DSP(residuals,h̄,hstar,h̃,ξ̄,ϕ̄v,μ̄v,ϕ̄₀,κ̄₀,m̄₀,σ̄₀,ν̄₀,ψ̄₀,mixLogχ²₁,postDistsv,m,v,Ssv,σ0^2; σ̄²ₙ=1.0,offsetSV=eps())
                @inbounds for t in 1:T_all
                    σₑ[t] = exp(hstar[t+1]/2)
                end
            end
        elseif obs_var_type == :static
            σₑ = fill(compute_noise_SARMA(alpha_sigma_hat,beta_sigma,residuals),T_all,1)
        elseif obs_var_type == :StudentT
            σ²_student = update_student_t_noise!(σₑ,λ_student,residuals,σ²_student,ν_student,alpha_sigma,beta_sigma)
        end

        # 6. Store joint MCMC draws at the end of the Gibbs iteration.
        if i>nBurn && (i-nBurn)%thin_factor==0
            thin_idx += 1
            θpost[:,:,thin_idx] .= state[2:end,:]
            Hpost[:,:,thin_idx] .= H
            ϕpost[:,thin_idx] .= ϕ
            μpost[:,thin_idx] .= μ
            mean_coef_post[:,thin_idx] .= mean_coef
            if state_var_type == :static
                static_state_var[:,thin_idx] .= static_var
            end
            if !SAR_conditional
                y_mx[:,1,thin_idx] .= init_y
            end
            # Useful posterior mean of the full conditional observation mean.
            @. cond_mean_post += (Y-residuals)/nThin
            if obs_var_type in (:SV,:SVDSP)
                σₑpost[:,thin_idx] .= vec(σₑ)[1:nPerGroup:T_all]
                μ̃post[:,thin_idx] .= μ̄v
                ϕ̃post[:,thin_idx] .= ϕ̄v
                if obs_var_type == :SV
                    σ̄²ₙpost[:,thin_idx] .= σ̄²ₙ
                    if seasonal_SV
                        γ_sv_post[:,thin_idx] .= γ_sv
                        h_sv_terminal_post[thin_idx] = h̄[end]
                        σₑpost[:,thin_idx] .= exp.(h̄./2)
                    end
                else
                    h̃post[:,thin_idx] .= h̄
                    σ̄²ₙpost[:,thin_idx] .= 1.0  # SVDSP innovation scale is fixed at 1 in the update
                    if seasonal_SV
                        γ_sv_post[:,thin_idx] .= γ_sv
                        h_sv_terminal_post[thin_idx] = hstar[end]
                        σₑpost[:,thin_idx] .= exp.(hstar[2:end]./2)
                    end
                end
            elseif obs_var_type == :StudentT
                σₑpost[thin_idx] = sqrt(σ²_student)
                λ_student_post[:,thin_idx] .= λ_student
            else
                σₑpost[thin_idx] = σₑ[1]
            end
        end
    end
    @assert thin_idx == nThin

    # Same leading tuple positions as baseline; additional deterministic mean metadata.
    if !SAR_conditional
        res = obs_var_type in (:SV,:SVDSP) ? (θpost,Hpost,σₑpost,ϕpost,μpost,μ̃post,ϕ̃post,h̃post,σ̄²ₙpost,y_mx,static_state_var) : (θpost,Hpost,σₑpost,ϕpost,μpost,y_mx,static_state_var,cond_mean_post)
    else
        res = obs_var_type in (:SV,:SVDSP) ? (θpost,Hpost,σₑpost,ϕpost,μpost,μ̃post,ϕ̃post,h̃post,σ̄²ₙpost,static_state_var,intercept_true) : (θpost,Hpost,σₑpost,ϕpost,μpost)
    end
    if obs_var_type == :StudentT
        res = (res...,λ_student_post)
    end
    seasonal_mean_post = (β_post=vec(mean_coef_post[1,:]),α_post=mean_coef_post[2:end,:],coef_post=mean_coef_post,period=period_mean,K=K_mean,T_all=T_all,basis=:sin_cos,first_time=1,mean_type=:reference_mean,cond_mean_post=cond_mean_post,static_state_var=static_state_var)
    res = (res...,seasonal_mean_post)
    if seasonal_SV
        res = (res...,(γ_post=γ_sv_post,h_terminal_post=h_sv_terminal_post,period=period_SV,K=K_SV,T_all=T_all))
    end
    return res
end
