
using LinearAlgebra

"""
    Domain

Discretization of a non-circular domain, the image of the unit disk under a map ``z = f(ζ)``:
returned by `ellipse(a, b, Mℓ, Mₘ)` (an affine map) and `domain(γ, Mℓ, Mₘ)` (the Winslow map by default).
It wraps the `Disk` of the reference grid (its fields, such as `even` and `w`, are reachable from
the `Domain`) and adds the mapped points `z`, the area weights `dz` (with the Jacobian of the map),
and the operators of the domain as matrices in coefficient space (`K̂_S`, `K̂_N`, `K̂_G`). Functions
on a `Domain` are sampled at `Ω.z`; the weight `Ω.w` is the disk's, ``\\sqrt{1 - |ζ|^2}``, which
vanishes on the boundary like the square root of the distance to it. For a `domain`, the
operators on the grid (`K_S`, `K_N`, `K_G`) are formed when accessed, as dense matrices.
"""
struct Domain
  D
  f
  df
  z
  dz
  K_S
  K_N
  K_G
  K̂_S
  K̂_N
  K̂_G
  ext       # EllipseGeometry for close evaluation, or nothing
  factors   # cache made on first use: LU factorizations of the operators (`solve`), and the close-evaluation
            # geometry of a Winslow domain (`exterior_geometry`)
  weight    # weight of the single-layer unknown: the coefficients of a density σ are psh(σ .* weight), with weight
            # w (default) or w J (`hermitian=true`)
end

Domain(D, f, df, z, dz, K_S, K_N, K_G, K̂_S, K̂_N, K̂_G, ext) =
  Domain(D, f, df, z, dz, K_S, K_N, K_G, K̂_S, K̂_N, K̂_G, ext, (IdDict{Any, Any}(), ReentrantLock()))
Domain(D, f, df, z, dz, K_S, K_N, K_G, K̂_S, K̂_N, K̂_G, ext, factors) =
  Domain(D, f, df, z, dz, K_S, K_N, K_G, K̂_S, K̂_N, K̂_G, ext, factors, D.w)

# The weight of the single-layer unknown (see the field `weight`): `D.w` on a disk
_weight(Ω::Domain) = getfield(Ω, :weight)
_weight(D) = D.w

# Factorization of the operator `M` (a matrix, or a 2×2 block of matrices assembled into one), made
# once per domain. The cache is keyed by the identity of `M`, so `M` must not be modified in place
function factorization(Ω::Domain, M)
  M isa _HermitianOperator && return M                       # factored in place, on first use
  M isa AbstractMatrix{_HermitianBlock} && return M[1, 1].op
  cache, lk = getfield(Ω, :factors)
  lock(lk) do
    get!(cache, M) do
      lu(M isa AbstractMatrix{<:AbstractMatrix} ? [M[1, 1] M[1, 2]; M[2, 1] M[2, 2]] : M)
    end
  end
end

"""
    domain(γ, Mℓ, Mₘ)
    domain(γ, M)

Discretization of the inside of the closed curve `γ`, the image of the unit disk under a map
``z = F(ζ)`` with ``F(e^{it}) = γ(t)``.

# Arguments
- `γ` : the curve, counterclockwise: either samples at the equispaced parameter values ``t_j = 2πj/N``,
  ``j = 0, …, N-1`` (a repeated endpoint ``γ(2π) = γ(0)`` is dropped, with a warning), or a ``2π``-periodic
  function ``t ↦ γ(t)``, sampled at as many points as its Fourier coefficients need (see `boundary_samples`)
- `Mℓ` : maximum radial degree
- `Mₘ` : maximum azimuthal order

The map is the Winslow (elliptic grid generation) map, whose inverse is harmonic (see `winslowmap`). It is one-to-one
for any smooth simply connected domain. The parametrization of `γ` places the grid: the boundary point ``e^{it}`` of
the disk goes to ``γ(t)``. `γ = a cos t + i b sin t` gives the affine map of `ellipse`. There is no hypersingular
operator `𝒩` (`ellipse` has one). Strongly deformed shapes converge slowly.

`hermitian = true` takes ``wσJ`` as the unknown of the single-layer operators, in place of ``wσ`` (``J`` the Jacobian
of the map): their kernel is then symmetric, and `K̂_S` and the 2×2 block operator `K̂_G` are Hermitian positive definite.
Each is kept as one array, which the first solve replaces by its Cholesky factor: the operator and its factorization
take the memory of the operator alone (`K̂_G` is one ``2n × 2n`` array, its blocks applied through it). `𝒮`, `𝒮⁻¹`,
`𝒮_st` and `𝒮_st⁻¹` take and return densities as before; `solve` and `apply` with `Ω.K̂_S` or `Ω.K̂_G` act on the
coefficients of the new unknown, `psh(σ .* Ω.weight, Ω)` with `Ω.weight` ``= wJ``. The results agree with the default
form to discretization accuracy.

`operators = :laplace` builds the single-layer operator `K̂_S` alone (Winslow map only), for Laplace problems: the
Stokes operator `K̂_G` (and with it `𝒮_st`, `𝒮_st⁻¹` and the suspensions) is not built, which saves its time and its
memory, four times that of `K̂_S`. `Ω.K̂_G` and `Ω.K_G` are then `nothing`.

`precision` and `backend` (Winslow map only) choose how the kernels are evaluated: with either given, by one
KernelAbstractions kernel per ring of sources (`_pair_kernel!`) in `precision` on `backend` (a KernelAbstractions
backend: `KernelAbstractions.CPU()`, the default, or a GPU's, such as `Metal.MetalBackend()`). `precision` is `Float64`,
`Float32`, or a double-word type of `Float32` such as MultiFloats' `Float32x2`, for near-`Float64` accuracy on a GPU
without `Float64`. On a GPU the transforms (FFTL) and the projections follow on the device, in `precision`, and the
operators are copied to the host at the end; on the CPU backend they are made in `Float64` as by default. In `Float32`
the operators are accurate to about 3e-7 on a GPU (1e-7 on the CPU) and capacitances to about 1e-6, in `Float32x2` to
about 3e-14.

`hybrid = true` (GPU backends only, experimental): the host makes some of the columns of each ring of sources itself,
in `Float64`, while the device makes the others, the split balanced ring by ring on the measured times. On an Apple
M4 Max it gains little (at best about 10%, for `Float32x2`): the host's columns cost about 2.5 times the device's in
`Float32x2` and 14 times in `Float32`, and the host also makes the tables of the rings.

`map = :conformal` chooses the conformal map, an older map kept for comparison. It should not be used: it is
inaccurate on elongated shapes. `map = :harmonic` is deprecated: it warns and uses the Winslow map.

# Returns
- Domain containing discretization information. `Ω.f` is the map; `Ω.df` is ``F′`` for the
  conformal map and ``ζ ↦ (∂F, \\bar∂F)`` for the Winslow map.

!!! warning "Experimental"
    Mapped domains are experimental: their accuracy and interface may change. The operators are
    dense (moderate `M` only). For ellipses, use `ellipse`.
"""
function domain(γ, Mℓ::Int, Mₘ::Int; map::Symbol=:winslow, hermitian::Bool=false, operators::Symbol=:all,
                precision::Type=Float64, backend=nothing, hybrid::Bool=false)
  operators ∈ (:all, :laplace) || throw(ArgumentError("operators must be :all or :laplace, not :$operators"))
  precision <: AbstractFloat && isbitstype(precision) && precision !== Float16 ||
    throw(ArgumentError("precision must be Float64, Float32 or a double-word type such as Float32x2, not $precision"))
  γ = boundary_samples(γ)
  if map === :harmonic
    @warn "map = :harmonic is deprecated and has been removed: using the Winslow map (map = :winslow)" maxlog=1
    map = :winslow
  end
  pairs = precision !== Float64 || backend !== nothing ? (precision, something(backend, KA.CPU())) : nothing
  map === :winslow && return _winslow_domain(γ, Mℓ, Mₘ; hermitian=hermitian, stokes=operators === :all, pairs=pairs,
                                             host_columns=hybrid ? :auto : 0)
  hermitian && throw(ArgumentError("hermitian = true needs the Winslow map (map = :winslow)"))
  operators === :all || throw(ArgumentError("operators = :$operators needs the Winslow map (map = :winslow)"))
  pairs === nothing || throw(ArgumentError("precision and backend need the Winslow map (map = :winslow)"))
  map === :conformal && return _conformal_domain(γ, Mℓ, Mₘ)
  throw(ArgumentError("map must be :winslow or :conformal, not :$map"))
end

domain(γ, M::Int; map::Symbol=:winslow, hermitian::Bool=false, operators::Symbol=:all, precision::Type=Float64,
       backend=nothing, hybrid::Bool=false) =
  domain(γ, M, M; map=map, hermitian=hermitian, operators=operators, precision=precision, backend=backend,
         hybrid=hybrid)

"""
    boundary_samples(γ; tol=1e-14, nmax=8192) -> Vector{ComplexF64}

Samples of the closed curve `γ` at the equispaced parameter values ``t_j = 2πj/N``, ``j = 0, …, N-1``, as `domain`
and `winslowmap` take them. A vector of samples is returned as is, except that a last sample equal to the first (as
from `range(0, 2π, N)`) is dropped, with a warning. A function ``t ↦ γ(t)`` (``2π``-periodic) is sampled at
``N = 64, 128, …`` points until its Fourier coefficients in the top quarter of the frequencies are below `tol` times
the largest, up to `nmax` points.
"""
function boundary_samples(γ::AbstractArray; tol=1e-14, nmax=8192)
  γ = vec(ComplexF64.(γ))
  if length(γ) > 2 && abs(γ[end] - γ[1]) <= 1e-10 * maximum(abs, γ .- γ[1])
    @warn "the last sample of γ repeats the first: dropping it (sample γ at t = 2πj/N, j = 0, …, N-1, without t = 2π)"
    γ = γ[1 : end - 1]
  end
  return γ
end

function boundary_samples(γ::Function; tol=1e-14, nmax=8192)
  N = 64
  while true
    g = ComplexF64.(γ.(2π .* (0 : N - 1) ./ N))
    ĝ = abs.(fft(g))
    k = abs.(round.(Int, fftfreq(N, N)))
    maximum(ĝ[k .>= N ÷ 4]) <= tol * maximum(ĝ) && return g
    if 2N > nmax
      @warn "boundary_samples: γ is not resolved by $N samples (tol = $tol)"
      return g
    end
    N *= 2
  end
end

function _conformal_domain(γ, Mℓ, Mₘ)

  f, df = conformalmap(γ)
  D = disk(Mℓ, Mₘ)
  ζ, dζ = D.ζ, D.dζ

  z, z′ = similar(ζ, ComplexF64), similar(ζ, ComplexF64)
  Threads.@threads for k in eachindex(ζ)
    z[k], z′[k] = f(ζ[k]), df(ζ[k])
  end
  dz = abs2.(z′) .* dζ

  even, odd = findall(vec(D.even)), findall(vec(D.odd))
  Y, _ = _psh_factors(D)
  dw = vec(D.dw)

  G = ConformalKernels(D, ζ, z, z′, Y, dw, even, odd)
  K̂_S, K̂_N, K̂_G = _domain_operators(G, Y, dw, even, odd)

  # The grid operators K_S, K_N and K_G are formed from G when accessed (see `getproperty`)
  return Domain(D, f, df, z, dz, G, G, G, K̂_S, K̂_N, K̂_G, nothing)

end

function _winslow_domain(γ, Mℓ, Mₘ; hermitian=false, stokes=true, pairs=nothing, transforms=nothing, host_columns=nothing)

  F = winslowmap(γ)
  D = disk(Mℓ, Mₘ)
  ζ, dζ = D.ζ, D.dζ

  # F and its derivatives on the grid (the Jacobian on the rim is checked by `winslowmap`)
  z, a, b = _at(F, ζ)
  J = abs2.(a) .- abs2.(b)
  minimum(J) > 0 ||
    throw(ArgumentError("the Winslow map of γ is not resolved (its Jacobian reaches $(minimum(J)))"))
  dz = J .* dζ

  even = findall(vec(D.even))
  Y, _ = _psh_factors(D)
  dw = vec(D.dw)

  dd = _InverseDD(F, vec(z))
  df(x) = (∂(F, x), ∂̄(F, x))
  if !hermitian
    G = MappedKernels(D, dd, vec(J), Y, dw, even; name="Winslow map")
    K̂_S, _, K̂_G = _domain_operators(G, Y, dw, even, Int[]; stokes=stokes, columns=_pair_columns(G, pairs, stokes, transforms, host_columns))
    return Domain(D, F, df, z, dz, G, [], stokes ? G : nothing, K̂_S, [], K̂_G, nothing)
  end

  # The unknown wσJ: the kernels without the Jacobian of the source, and the blocks of K̂_G assembled into one array (its
  # upper triangle: the lower-left block is not written)
  G = MappedKernels(D, dd, ones(length(J)), Y, dw, even; name="Winslow map")
  n = length(even)
  if !stokes
    AS = zeros(ComplexF64, n, n)
    _domain_operators(G, Y, dw, even, Int[]; out=(AS,), stokes=false, columns=_pair_columns(G, pairs, false, transforms, host_columns))
    return Domain(D, F, df, z, dz, G, [], nothing, _HermitianOperator(AS), [], nothing, nothing,
                  (IdDict{Any, Any}(), ReentrantLock()), D.w .* J)
  end
  AS, AG = zeros(ComplexF64, n, n), zeros(ComplexF64, 2n, 2n)
  _domain_operators(G, Y, dw, even, Int[]; columns=_pair_columns(G, pairs, true, transforms, host_columns),
                    out=(AS, view(AG, 1 : n, 1 : n), view(AG, 1 : n, n + 1 : 2n), view(AG, n + 1 : 2n, n + 1 : 2n)))
  K̂_S, K̂_G = _HermitianOperator(AS), _hermitian_blocks(_HermitianOperator(AG))
  return Domain(D, F, df, z, dz, G, [], G, K̂_S, [], K̂_G, nothing, (IdDict{Any, Any}(), ReentrantLock()), D.w .* J)

end

const _domain_fields = fieldnames(Domain)
function Base.getproperty(Ω::Domain, s::Symbol)
  if s === :K_S || s === :K_N || s === :K_G
    K = getfield(Ω, s)
    K isa _DomainKernels || return K
    K_S, K_N, K_G = _grid_matrices(K)
    return s === :K_S ? K_S : s === :K_N ? K_N : K_G
  end
  return s ∈ _domain_fields ? getfield(Ω, s) : getproperty(getfield(Ω, :D), s)
end
