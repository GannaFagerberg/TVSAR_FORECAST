using Statistics
using Plots
using LaTeXStrings

function plot_SAR_posterior(SAR_res, modelSettings, algoSettings; sd=1.0, train_mean=nothing, save_dir=pwd(), save_plot=false, timestamps=nothing, ncols=2, expand_to_original::Bool=true, coefficient_ylim=nothing, measurement_ylim=nothing, log_transform::Bool=true, file_prefix="SAR_posterior")
    @assert algoSettings.model_type == :SAR
    g, p, seasons = modelSettings.nPerGroup, modelSettings.p1, modelSettings.s1
    obs = algoSettings.obs_var_type
    θ = SAR_res[1]
    B, nState, nDraws = size(θ)
    N = B*g
    @assert length(p) == length(seasons)
    @assert isfinite(sd) && sd > 0
    @assert isnothing(train_mean) || isfinite(train_mean)
    @assert g >= 1 && ncols >= 1 && nDraws > 0
    x = isnothing(timestamps) ? (1:N) : timestamps
    @assert length(x) == N "Supply timestamps aligned to modeled observations."
    mid = collect(cld(g,2):g:N)
    has_intercept = algoSettings.INTERCEPT
    ll = has_intercept && modelSettings.intercept_dynamics === :ll
    nIntercept = has_intercept ? (ll ? 2 : 1) : 0
    @assert nState == nIntercept + sum(p)
    panels = Plots.Plot[]
    seasonal_SV = get(modelSettings,:seasonal_SV,false)
    seasonal_mean = get(modelSettings,:seasonal_mean,false)
    @assert !seasonal_SV || obs in (:SV,:SVDSP) "Seasonal volatility requires SV or SVDSP."
    mean_post = seasonal_mean ? SAR_res[end-Int(seasonal_SV)] : nothing
    @assert seasonal_SV == hasproperty(SAR_res[end],:γ_post) "Seasonal SV settings do not match posterior."
    last_non_sv = SAR_res[end-Int(seasonal_SV)]
    @assert seasonal_mean == hasproperty(last_non_sv,:α_post) "Seasonal mean settings do not match posterior."
    reference_mean = seasonal_mean && get(mean_post,:mean_type,:additive) === :reference_mean
    if seasonal_mean
        @assert hasproperty(mean_post,:α_post) "Missing seasonal mean posterior."
        @assert mean_post.T_all == N
        @assert size(mean_post.α_post) == (2*mean_post.K,nDraws)
        @assert all(isfinite,mean_post.α_post)
        if reference_mean
            @assert !has_intercept "Reference-mean model must not contain a conditional intercept."
            @assert size(mean_post.coef_post) == (1+2*mean_post.K,nDraws)
            @assert length(mean_post.β_post) == nDraws
            @assert all(isfinite,mean_post.coef_post)
            @assert mean_post.basis === :sin_cos
        end
    end

    function add_summary(med,lo,hi,title,x_panel; ylim=nothing,step=false)
        plt = plot(x_panel,med; ribbon=(med .- lo,hi .- med),title=title,legend=false,linewidth=1.4,seriestype=step ? :steppost : :path,color=:navy,fillalpha=0.18,grid=false,framestyle=:axes,background_color=:white)
        if !isnothing(ylim)
            ylims!(plt,ylim)
        end
        push!(panels,plt)
    end

    function add_panel(A,title; blocksize=g,ylim=nothing)
        @assert size(A,2) == nDraws
        @assert size(A,1)*blocksize == N
        if expand_to_original
            med = repeat([median(row) for row in eachrow(A)]; inner=blocksize)
            lo = repeat([quantile(row,0.025) for row in eachrow(A)]; inner=blocksize)
            hi = repeat([quantile(row,0.975) for row in eachrow(A)]; inner=blocksize)
            add_summary(med,lo,hi,title,x; ylim=ylim,step=blocksize>1)
        else
            rows = cld.(mid,blocksize)
            med = [median(view(A,r,:)) for r in rows]
            lo = [quantile(view(A,r,:),0.025) for r in rows]
            hi = [quantile(view(A,r,:),0.975) for r in rows]
            add_summary(med,lo,hi,title,x[mid]; ylim=ylim)
        end
    end

    if has_intercept
        add_panel(θ[:,1,:],L"\beta_t")
        if ll
            add_panel(θ[:,2,:],"Local trend slope (per estimation step)")
        end
    end
    col = nIntercept+1
    for (order,season) in zip(p,seasons)
        order == 0 && continue
        coeff = transform_theta(θ[:,col:col+order-1,:]; ztrans=modelSettings.ztrans,negative_signs=true)
        for j in 1:order
            label = season == 1 ? latexstring("\\phi_{$j,t}") : latexstring("\\Phi_{$j,t}^{($season)}")
            add_panel(coeff[:,j,:],label; ylim=coefficient_ylim)
        end
        col += order
    end

    # Deterministic mean: use the actual basis and coefficients of each specification.
    if seasonal_mean
        idx = expand_to_original ? (1:N) : mid
        M = length(idx)
        if reference_mean
            times = mean_post.first_time .+ (idx .- 1)
            F = TVSAR_FORECAST.reference_mean_basis(times,mean_post.period,mean_post.K)
            A_mean = mean_post.coef_post
        else
            F = TVSAR_FORECAST.build_sv_fourier(N,mean_post.period,mean_post.K)[idx,:]
            A_mean = mean_post.α_post
        end
        med = zeros(M); lo = zeros(M); hi = zeros(M)
        draws = zeros(nDraws)
        a_med = zeros(M); a_lo = zeros(M); a_hi = zeros(M)
        a_draws = zeros(nDraws)
        center = reference_mean && !isnothing(train_mean) ? train_mean : 0.0
        for r in 1:M
            for j in 1:nDraws
                f = 0.0
                for k in axes(F,2)
                    f += F[r,k]*A_mean[k,j]
                end
                draws[j] = f
            end
            lo[r],med[r],hi[r] = quantile(draws,[0.025,0.5,0.975])
            if log_transform
                @. a_draws = exp(sd*(draws+center))
                a_lo[r],a_med[r],a_hi[r] = quantile(a_draws,[0.025,0.5,0.975])
            end
        end
        mean_title = reference_mean ? L"m_t=\beta+F_t^\top\alpha" : L"F_t^\top\alpha"
        add_summary(med,lo,hi,mean_title,x[idx])
        hline!(panels[end],[0.0]; color=:black,linestyle=:dash,label=false)
        if log_transform
            if reference_mean && !isnothing(train_mean)
                add_summary(a_med,a_lo,a_hi,"Deterministic reference level (original scale)",x[idx])
            else
                level_title = reference_mean ? L"\exp(sd\,m_t)" : L"\exp(sd\,F_t^\top\alpha)"
                add_summary(a_med,a_lo,a_hi,level_title,x[idx])
                hline!(panels[end],[1.0]; color=:black,linestyle=:dash,label=false)
            end
        end
    end

    # Measurement standard deviation (unchanged).
    if obs in (:SV,:SVDSP)
        A = SAR_res[3]
        @assert size(A) == (B,nDraws)
        if seasonal_SV
            sp = SAR_res[end]
            @assert hasproperty(sp,:γ_post)
            @assert sp.T_all == N
            @assert size(sp.γ_post) == (2*sp.K,nDraws)
            @assert all(isapprox.(A[end,:],exp.(sp.h_terminal_post ./ 2)))
            F = TVSAR_FORECAST.build_sv_fourier(N,sp.period,sp.K)
            idx = expand_to_original ? (1:N) : mid
            M = length(idx)
            total_med = zeros(M); total_lo = zeros(M); total_hi = zeros(M)
            seas_med = zeros(M); seas_lo = zeros(M); seas_hi = zeros(M)
            seasonal_draws = zeros(nDraws); total_draws = zeros(nDraws)
            for (r,t) in enumerate(idx)
                b = cld(t,g)
                for j in 1:nDraws
                    f = 0.0
                    for k in axes(F,2)
                        f += F[t,k]*sp.γ_post[k,j]
                    end
                    seasonal_draws[j] = exp(f/2)
                    total_draws[j] = sd*A[b,j]*seasonal_draws[j]
                end
                total_lo[r],total_med[r],total_hi[r] = quantile(total_draws,[0.025,0.5,0.975])
                seas_lo[r],seas_med[r],seas_hi[r] = quantile(seasonal_draws,[0.025,0.5,0.975])
            end
            add_summary(total_med,total_lo,total_hi,L"\sigma_{e,t}",x[idx]; ylim=measurement_ylim)
            stochastic_label = obs == :SVDSP ? L"\exp(h^\star_{b(t)}/2)" : L"\exp(h_{b(t)}/2)"
            add_panel(A .* sd,stochastic_label; ylim=measurement_ylim)
            add_summary(seas_med,seas_lo,seas_hi,L"\exp(F_t^\top\gamma/2)",x[idx])
            hline!(panels[end],[1.0]; color=:black,linestyle=:dash,label=false)
        else
            @assert !hasproperty(SAR_res[end],:γ_post) "Seasonal posterior supplied with seasonal_SV=false."
            add_panel(A .* sd,L"\sigma_{e,t}"; ylim=measurement_ylim)
        end
    elseif obs == :StudentT
        λidx = algoSettings.SAR_conditional ? 6 : 9
        λ = SAR_res[λidx]
        @assert size(λ) == (N,nDraws)
        @assert all(>(0),λ)
        idx = expand_to_original ? (1:N) : mid
        A = reshape(SAR_res[3],1,:) ./ sqrt.(λ[idx,:]) .* sd
        add_panel(A,"Conditional measurement SD"; blocksize=expand_to_original ? 1 : g,ylim=measurement_ylim)
    elseif obs == :static
        A = reshape(SAR_res[3],1,:) .* sd
        add_panel(A,L"\sigma_e"; blocksize=N,ylim=measurement_ylim)
    else
        error("Unsupported observation variance specification: $obs")
    end

    group_label = g == 1 ? "ungrouped" : "grouped_g$(g)"
    view_label = expand_to_original ? "expanded" : "group_resolution"
    vol_label = seasonal_SV ? "$(obs)_seasonal" : string(obs)
    mean_label = reference_mean ? "reference_mean" : seasonal_mean ? "mean_seasonal" : "mean_nonseasonal"
    nrows = cld(length(panels),ncols)
    fig = plot(panels...; layout=(nrows,ncols),size=(600*ncols,260*nrows+60),plot_title="SAR posterior | $group_label | $view_label | $vol_label | $mean_label",background_color=:white)
    display(fig)
    if save_plot
        mkpath(save_dir)
        stem = joinpath(save_dir,"$(file_prefix)_$(group_label)_$(view_label)_$(vol_label)_$(mean_label)")
        savefig(fig,stem*".pdf")
        savefig(fig,stem*".png")
    end
    return fig
end


fig = plot_SAR_posterior(SAR_res, modelSettings, algoSettings;
    sd = sd,
    train_mean = train_mean,
    timestamps = timestamp_train,
    expand_to_original = false,
    ncols = 2,
    save_plot = false
)

