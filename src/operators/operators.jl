
"""
    trace(u, Ω)

Evaluate function on boundary of doman

# Arguments
- `u` : array of function values
- `Ω` : domain discretization

# Returns
- function evaluated on the boundary of the domain
"""
trace(u::AbstractArray, Ω) = ipsh(psh(u, Ω), Ω, [1.0], parity=:even)
trace(u::NTuple{N}, Ω) where N = map(x -> trace(x, Ω), u)

"""
    integral(u, Ω)

Integrate function on the domain

# Arguments
- `u` : array of function values, a number (a constant), or a tuple of these (a vector field)
- `Ω` : domain discretization

# Returns
- integral of u over Ω; for a tuple, the tuple of the integrals of its components (e.g. the force
  `(Fx, Fy)` of a force density `(fx, fy)`)
"""
integral(u, Ω::Disk)   = sum(u .* Ω.dz)
integral(u, Ω::Domain) = sum(u .* Ω.dz)
integral(u::Tuple, Ω::Disk)   = map(c -> integral(c, Ω), u)
integral(u::Tuple, Ω::Domain) = map(c -> integral(c, Ω), u)

"""
    apply(M, û, Ω; parity=:even)

Apply operator M to function û on the domain

# Arguments
- `M` : linear operator
- `û` : array of spectral coefficients
- `Ω` : domain discretization
- `parity` : parity of the function (default: even)

# Returns
- array of spectral coefficients resulting from applying M to û
"""
function apply(M, û::AbstractArray, Ω; parity=:even)
  idx = findall(getproperty(Ω, parity))
  f̂ = zeros(ComplexF64, size(Ω.z))
  f̂[idx] = M * û[idx]
  return f̂
end

# A 2×2 block operator kept as one Hermitian operator (`domain(γ, M; hermitian=true)`): one product with it
function apply(M::AbstractMatrix{_HermitianBlock}, f̂::Tuple, Ω; parity=:even)
  idx = findall(getproperty(Ω, parity))
  n = length(idx)
  v = M[1, 1].op * vcat(f̂[1][idx], f̂[2][idx])
  û1, û2 = zeros(ComplexF64, size(Ω.z)), zeros(ComplexF64, size(Ω.z))
  û1[idx] .= view(v, 1 : n)
  û2[idx] .= view(v, n + 1 : 2n)
  return û1, û2
end

function apply(M, f̂::Tuple, Ω; parity=:even)
  return (apply(M[1,1], f̂[1], Ω; parity=parity) .+ apply(M[1,2], f̂[2], Ω; parity=parity),
          apply(M[2,1], f̂[1], Ω; parity=parity) .+ apply(M[2,2], f̂[2], Ω; parity=parity))
end


# A `Domain` keeps the factorizations of its operators; other discretizations factor on each call
_factorization(Ω::Domain, M) = factorization(Ω, M)
_factorization(Ω, M) = lu(M isa AbstractMatrix{<:AbstractMatrix} ? [M[1, 1] M[1, 2]; M[2, 1] M[2, 2]] : M)

"""
    solve(M, f̂, Ω; parity=:even, method=:lu, preconditioner=nothing, reltol=1e-13)

Solve `M * û = f̂` for the coefficients `û` of the parity (`M` acts on the retained modes, as `apply`).
`f̂` and `û` are coefficient arrays, or pairs of them for a 2×2 block operator such as `Ω.K̂_G`.

- `method=:lu` (default): an LU factorization of `M`, which a `Domain` keeps for later solves.
- `method=:gmres`: GMRES to the relative residual `reltol`, with `preconditioner` (anything with `ldiv!`, or
  `nothing`) on the right. No factorization is formed or kept. With the disk's operator as the preconditioner
  (see `𝒮⁻¹` and `𝒮_st⁻¹`) the number of iterations does not grow with the resolution.

# Returns
- array of spectral coefficients of û (a pair for a block operator)
"""
function solve(M, f̂::AbstractArray, Ω; parity=:even, method=:lu, preconditioner=nothing, reltol=1e-13)
  idx = findall(getproperty(Ω, parity))
  û = zeros(ComplexF64, size(Ω.z))
  û[idx] = _solve(M, ComplexF64.(f̂[idx]), Ω, method, preconditioner, reltol)
  return û
end

function solve(M, f̂::Tuple, Ω; parity=:even, method=:lu, preconditioner=nothing, reltol=1e-13)
  idx = findall(getproperty(Ω, parity))
  Ne = length(idx)
  v  = _solve(M, ComplexF64[f̂[1][idx]; f̂[2][idx]], Ω, method, preconditioner, reltol)
  û1 = zeros(ComplexF64, size(Ω.z)); û1[idx] .= v[1:Ne]
  û2 = zeros(ComplexF64, size(Ω.z)); û2[idx] .= v[Ne+1:end]
  return û1, û2
end

function _solve(M, b, Ω, method, preconditioner, reltol)
  method === :lu && return _factorization(Ω, M) \ b
  method === :gmres || throw(ArgumentError("method must be :lu or :gmres, got :$method"))
  A = M isa AbstractMatrix{_HermitianBlock} ? M[1, 1].op :
      M isa AbstractMatrix{<:AbstractMatrix} ? _BlockOperator(M) : M
  Pr = preconditioner === nothing ? IterativeSolvers.Identity() : preconditioner
  n = length(b)
  x, history = IterativeSolvers.gmres(A, b; Pr=Pr, reltol=reltol, restart=min(n, 200), maxiter=n, log=true)
  history.isconverged || @warn "GMRES did not converge to reltol = $reltol in $(history.iters) iterations"
  return x
end

# A 2×2 block operator [M₁₁ M₁₂; M₂₁ M₂₂] applied by blocks, without assembling it
struct _BlockOperator{T}
  M::Matrix{T}
  n::Int
end
_BlockOperator(M::AbstractMatrix{<:AbstractMatrix}) = _BlockOperator(Matrix(M), size(M[1, 1], 1))
Base.size(A::_BlockOperator) = (2A.n, 2A.n)
Base.size(A::_BlockOperator, i::Integer) = i <= 2 ? 2A.n : 1
Base.eltype(::_BlockOperator) = ComplexF64
function LinearAlgebra.mul!(y::AbstractVector, A::_BlockOperator, x::AbstractVector)
  n = A.n
  x₁, x₂ = view(x, 1 : n), view(x, n + 1 : 2n)
  y₁, y₂ = view(y, 1 : n), view(y, n + 1 : 2n)
  mul!(y₁, A.M[1, 1], x₁); mul!(y₁, A.M[1, 2], x₂, true, true)
  mul!(y₂, A.M[2, 1], x₁); mul!(y₂, A.M[2, 2], x₂, true, true)
  return y
end
Base.:*(A::_BlockOperator, x::AbstractVector) = mul!(similar(x, ComplexF64), A, x)

# The disk's operator (`:laplace`, K̂_S, diagonal; or `:stokes`, K̂_G, sparse and factored) on the even modes, as
# the right preconditioner of GMRES for the operator of a `Domain` (or a disk), kept with the disk
function _disk_preconditioner(Ω, kind::Symbol)
  D = Ω isa Domain ? getfield(Ω, :D) : Ω
  cache, lk = D.cache
  lock(lk) do
    get!(cache, (:gmres_preconditioner, kind)) do
      kind === :laplace ? Diagonal(ComplexF64.(vec(D.K̂_S)[D.idx_even])) :
                          lu([D.K̂_G[1, 1] D.K̂_G[1, 2]; D.K̂_G[2, 1] D.K̂_G[2, 2]])
    end
  end
end

"""
    Ŵ(û, Ω)

Multiply by weight in the spectral domain

# Arguments
- `û` : array of spectral coefficients
- `Ω` : domain discretization

# Returns
- array of spectral coefficients resulting from applying W to û in the spectral domain
"""
function Ŵ(û, Ω)
  return reshape(Ω.W * vec(û), size(û))
end

"""
    Ŵ⁻¹(f̂, Ω)

Multiply by inverse weight in the spectral domain

# Arguments
- `f̂` : array of spectral coefficients
- `Ω` : domain discretization

# Returns
- array of spectral coefficients resulting from applying W⁻¹ to f̂ in the spectral domain
"""
function Ŵ⁻¹(f̂, Ω)
  shp = size(f̂)
  f̂ = vec(f̂)
  û = zeros(ComplexF64, length(f̂))
  û[Ω.Wqr.jb] = Ω.Wqr.W \ f̂[Ω.Wqr.ib]
  return reshape(û, shp)
end