
# ============================================================
# IEKF workspace (UPDATED)
# - Keeps your old (S, K, Joseph) path
# - Adds extra buffers for the "ny-large" exact information-form path
# ============================================================

struct IEKFWorkspace{T}
    # --- old path buffers ---
    C̄::Matrix{T}          # ny×n
    resid::Vector{T}       # ny
    K::Matrix{T}           # n×ny
    tmp_ny_n::Matrix{T}    # ny×n
    tmp_n_ny::Matrix{T}    # n×ny
    tmp_n_n::Matrix{T}     # n×n
    tmp_n_n2::Matrix{T}    # n×n
    S::Matrix{T}           # ny×ny
    U::Matrix{T}           # ny×ny
    I_n::Matrix{T}         # n×n

    reg_terms::Vector{T}   # nreg
    Jg::Matrix{T}          # nreg×pfit  (your jacobian buffer)

    # --- new path buffers (ny-large info-form, exact) ---
    tmp_ny::Vector{T}      # ny   (R^{-1} * resid)
    b::Vector{T}           # n    (C' R^{-1} resid)
    δ::Vector{T}           # n    (state increment)
    W::Matrix{T}           # n×n  (C' R^{-1} C)
    A::Matrix{T}           # n×n  (I + Ω̄ W)
    X::Matrix{T}           # n×n  (scratch for solves/products)

     # --- NEW sequential EKF buffer ---
    v::Vector{T}           # n   (Σ * c_j)

    #v::Vector{T}      # n
    δμ::Vector{T}     # n
    
end


function IEKFWorkspace(n::Int, ny::Int, nreg::Int, pfit::Int; T=Float64)
    IEKFWorkspace{T}(
        # old
        zeros(T, ny, n),
        zeros(T, ny),
        zeros(T, n, ny),
        zeros(T, ny, n),
        zeros(T, n, ny),
        zeros(T, n, n),
        zeros(T, n, n),
        zeros(T, 1, 1), # for seq.
        zeros(T, 1, 1), # for seq.
        #zeros(T, ny, ny),
        #zeros(T, ny, ny),
        Matrix{T}(LinearAlgebra.I, n, n),

        zeros(T, nreg),
        zeros(T, nreg, pfit),

        # new
        zeros(T, ny),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n, n),
        zeros(T, n, n),
        zeros(T, n, n),
        
        # --- NEW sequential EKF buffer ---
        #zeros(T, n)   # v = Σ * c_j

        # in constructor add:
        zeros(T, n),      # v
        zeros(T, n),      # δμ
    )
end

