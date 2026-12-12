using TVSAR_FORECAST, Test, Random, LinearAlgebra, Statistics, SparseArrays
const TV = TVSAR_FORECAST

@testset "Reference mean algebra and Gaussian conditionals" begin
    Random.seed!(42)
    g, ng, K, P = 5, 6, 2, 24.0
    lags = [1,3,7]
    p, N = maximum(lags), g*ng
    q = 1+2*K
    B = TV.reference_mean_basis(1-p:N,P,K)
    a = 0.15 .* randn(length(lags),ng)
    sl = [sinpi(2*k*l/P) for l in lags, k in 1:K]
    cl = [cospi(2*k*l/P) for l in lags, k in 1:K]
    D = zeros(N,q)
    TV.reference_mean_design!(D,B,a,sl,cl,g,p)
    D_direct = copy(B[p+1:end,:])
    for t in 1:N, j in eachindex(lags)
        D_direct[t,:] .-= a[j,cld(t,g)] .* B[p+t-lags[j],:]
    end
    @test D ≈ D_direct atol=1e-12 rtol=1e-12

    # The centered and raw observation equations must give identical residuals.
    coef = randn(q)
    m = B*coef
    x = randn(N+p)
    Y = x[p+1:end]
    Z = [x[p+t-l] for t in 1:N, l in lags]
    yg = [zeros(g) for b in 1:ng]
    Cargs = [[zeros(length(lags)) for j in 1:g] for b in 1:ng]
    TV.reference_mean_regressors!(yg,Cargs,Y,Z,m,lags,p,g)
    r0 = [Y[t]-dot(view(a,:,cld(t,g)),view(Z,t,:)) for t in 1:N]
    e1 = r0-D*coef
    e2 = [yg[b][j]-dot(view(a,:,b),Cargs[b][j]) for b in 1:ng for j in 1:g]
    @test e1 ≈ e2 atol=1e-12 rtol=1e-12

    # Check Gaussian posterior precision and rhs against the matrix formula.
    v = exp.(randn(N))
    prec = [1.0; fill(100.0,q-1)]
    Q, rhs, draw = zeros(q,q), zeros(q), zeros(q)
    TV.draw_reference_mean!(draw,Q,rhs,D,r0,v,prec)
    Q0 = Matrix(Diagonal(prec)) + D'*Diagonal(1 ./ v)*D
    b0 = D'*(r0 ./ v)
    U = UpperTriangular(Q)
    @test Matrix(U'*U) ≈ Q0
    @test rhs ≈ b0
    @test all(isfinite,draw)
    Bpre = B[1:p,:]
    σy = 0.4
    TV.draw_reference_mean!(draw,Q,rhs,D,r0,v,prec; Bpre=Bpre,xpre=x[1:p],σy=σy)
    U = UpperTriangular(Q)
    @test Matrix(U'*U) ≈ Q0+Bpre'*Bpre/σy
    @test rhs ≈ b0+Bpre'*x[1:p]/σy

    # Presample conditional in most-recent-first order: compare sparse and dense systems.
    ws = TV.build_presample_workspace(p,lags)
    a_first = hcat([a[:,cld(t,g)] for t in 1:p]...)
    c = (D*coef)[1:p]
    m_pre = m[1:p]
    TV.draw_reference_presample!(ws,Y[1:p],a_first,lags,c,v[1:p],σy,m_pre)
    G = zeros(p,p)
    r = Y[1:p]-c
    for t in 1:p, j in eachindex(lags)
        tl = t-lags[j]
        if tl>=1
            r[t] -= a_first[j,t]*Y[tl]
        else
            G[t,1-tl] += a_first[j,t]
        end
    end
    Qp = Matrix{Float64}(I,p,p)/σy + G'*Diagonal(1 ./ v[1:p])*G
    bp = G'*(r ./ v[1:p])+reverse(m_pre)/σy
    @test Matrix(Symmetric(ws.Q,:U)) ≈ Qp
    @test ws.b ≈ bp
    @test all(isfinite,ws.u)
    # Verify the permutation-aware factor solve on a nontrivial sparse precision.
    F = cholesky(Symmetric(ws.Q,:U); perm=reverse(collect(1:p)))
    R = hcat([F.UP \ Matrix{Float64}(I,p,p)[:,j] for j in 1:p]...)
    @test R*R' ≈ inv(Qp)
end

# Optional disabled-switch test after preparing baseline inputs with seasonal_mean=false:
# args = (y_g,Y,priorSettings,modelSettings,(; algoSettings...,nBurn=0,nIter=20,thin_factor=2))
# Random.seed!(1); res1 = GibbsSamplerTVSARMA_full(deepcopy(args)...; save_filtering=false)
# Random.seed!(1); res2 = GibbsSamplerTVSAR_reference_mean(deepcopy(args)...; save_filtering=false)
# @test isequal(res1,res2)
