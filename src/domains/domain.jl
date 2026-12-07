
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
end

Domain(D, f, df, z, dz, K_S, K_N, K_G, K̂_S, K̂_N, K̂_G, ext) =
  Domain(D, f, df, z, dz, K_S, K_N, K_G, K̂_S, K̂_N, K̂_G, ext, (IdDict{Any, Any}(), ReentrantLock()))

# Factorization of the operator `M` (a matrix, or a 2×2 block of matrices assembled into one), made
# once per domain. The cache is keyed by the identity of `M`, so `M` must not be modified in place
function factorization(Ω::Domain, M)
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
- `γ` : the curve, sampled at equispaced parameter values ``t``, counterclockwise
- `Mℓ` : maximum radial degree
- `Mₘ` : maximum azimuthal order

The map is the Winslow (elliptic grid generation) map, whose inverse is harmonic (see `winslowmap`). It is one-to-one
for any smooth simply connected domain. The parametrization of `γ` places the grid: the boundary point ``e^{it}`` of
the disk goes to ``γ(t)``. `γ = a cos t + i b sin t` gives the affine map of `ellipse`. There is no hypersingular
operator `𝒩`. Strongly deformed shapes converge slowly.

`map = :harmonic` and `map = :conformal` choose older maps, kept for comparison. They should not be used: the harmonic
map can fold on non-convex curves, and the conformal map is inaccurate on elongated shapes.

# Returns
- Domain containing discretization information. `Ω.f` is the map; `Ω.df` is ``F′`` for the
  conformal map and ``ζ ↦ (∂F, \\bar∂F)`` for the harmonic and Winslow maps.

!!! warning "Experimental"
    Mapped domains are experimental: their accuracy and interface may change. The operators are
    dense (moderate `M` only). For ellipses, use `ellipse`.
"""
function domain(γ, Mℓ::Int, Mₘ::Int; map::Symbol=:winslow)
  map === :harmonic && return _harmonic_domain(γ, Mℓ, Mₘ)
  map === :winslow && return _winslow_domain(γ, Mℓ, Mₘ)
  map === :conformal && return _conformal_domain(γ, Mℓ, Mₘ)
  throw(ArgumentError("map must be :winslow, :harmonic or :conformal, not :$map"))
end

domain(γ, M::Int; map::Symbol=:winslow) = domain(γ, M, M; map=map)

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

# A harmonic map that folds is an ArgumentError
function _harmonic_domain(γ, Mℓ, Mₘ)

  F, α, β = harmonicmap(γ)
  D = disk(Mℓ, Mₘ)
  ζ, dζ = D.ζ, D.dζ

  # The Jacobian |∂F|² - |∂̄F|², on the grid and on the rim, must be positive
  J = Float64[abs2(_harmonic_∂(α, x)) - abs2(_harmonic_∂̄(β, x)) for x in ζ]
  Jrim = minimum(abs2(_harmonic_∂(α, x)) - abs2(_harmonic_∂̄(β, x)) for x in cis.(range(0, 2π, 8 * length(vec(γ)) + 1)))
  if min(minimum(J), Jrim) <= 0
    throw(ArgumentError("the harmonic map of γ folds (its Jacobian reaches $(min(minimum(J), Jrim))): " *
                        "use map=:winslow, or reparametrize γ"))
  end

  z = F.(ζ)
  dz = J .* dζ

  even = findall(vec(D.even))
  Y, _ = _psh_factors(D)
  dw = vec(D.dw)

  G = MappedKernels(D, _HarmonicMap(α, β), vec(J), Y, dw, even; name="harmonic map")
  K̂_S, _, K̂_G = _domain_operators(G, Y, dw, even, Int[])

  df(x) = (_harmonic_∂(α, x), _harmonic_∂̄(β, x))
  # No hypersingular operator: K_N and K̂_N are empty, as for `ellipse`
  return Domain(D, F, df, z, dz, G, [], G, K̂_S, [], K̂_G, nothing)

end

function _winslow_domain(γ, Mℓ, Mₘ)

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
  G = MappedKernels(D, dd, vec(J), Y, dw, even; name="Winslow map")
  K̂_S, _, K̂_G = _domain_operators(G, Y, dw, even, Int[])

  df(x) = (∂(F, x), ∂̄(F, x))
  return Domain(D, F, df, z, dz, G, [], G, K̂_S, [], K̂_G, nothing)

end

# ---- Singularity swapping on the grid ---------------------------------------------------------------
# The divided difference m = (z_p - z_q)/(ζ_p - ζ_q) = ρ e^{iα} (z′ on the diagonal) relates distances and
# directions on the domain to those on the disk. With the Jacobian J_q = |z′_q|² of the source point q, the
# operators on the grid are the disk's grid operators Q Ŝ P (see `_circulants`) times smooth factors:
#   K_S = (J/ρ) A,  K_N = (J/ρ³) A_N,  K_G = (J/ρ) [A I + (rotated r̂r̂ᵀ of the disk)],
# where A, A_N are the disk's single layer and hypersingular operators. The direction on the domain has angle
# ψ = ϕ + α, with ϕ the angle on the disk, so with E, Ē the disk operators of the kernels e^{±2iϕ}/|ζ - η|,
#   cos²ψ ↦ A/2 + (e^{2iα} E + e^{-2iα} Ē)/4,  sin²ψ ↦ A/2 - (…)/4,  sinψ cosψ ↦ (e^{2iα} E - e^{-2iα} Ē)/4i.
# A, A_N, E, Ē each shift the azimuthal order by a single κ, so their entries come from small tables.

const _Terms = Vector{Tuple{Vector{ComplexF64}, Array{ComplexF64, 3}}}

# The kernels of a mapped domain: each provides `_kernel_column!` (a column of the grid operators), a workspace
# for it (`_workspace`, one per thread), and whether it has the hypersingular operator
abstract type _DomainKernels end

# Tables of A, A_N, E, Ē (see `_circulants`), each a single shift: A and A_N keep the order (κ = 0), E and Ē
# shift it by ±2, with the phases eᴱ[j] = e^{2iθⱼ} and its conjugate
struct ConformalKernels <: _DomainKernels
  Nr::Int
  Nθ::Int
  ζ::Vector{ComplexF64}
  z::Vector{ComplexF64}
  z′::Vector{ComplexF64}
  S::Array{ComplexF64, 3}     # disk single layer, even modes
  N::Array{ComplexF64, 3}     # disk hypersingular operator, odd modes
  E::Array{ComplexF64, 3}     # kernel e^{2iϕ}/|ζ - η|, even modes
  Ē::Array{ComplexF64, 3}     # kernel e^{-2iϕ}/|ζ - η|, even modes
  eᴱ::Vector{ComplexF64}
end

function ConformalKernels(D, ζ, z, z′, Y, dw, even, odd)
  Nθ = size(Y, 3)
  function single(Ŝ, idx, κ)
    terms = _circulants(Ŝ, idx, Y, dw)
    (length(terms) == 1 && terms[1][1] ≈ [cis(2π * κ * (j - 1) / Nθ) for j = 1 : Nθ]) ||
      error("expected an operator shifting the azimuthal order by $κ")
    return terms[1][2]
  end
  Ê = laplace3d_angular_matrix(ϕ -> cis(2ϕ), D.Lspan, D.Mspan, even)
  Ē = laplace3d_angular_matrix(ϕ -> cis(-2ϕ), D.Lspan, D.Mspan, even)
  return ConformalKernels(size(Y, 1), Nθ, vec(ζ), vec(z), vec(z′),
                          single(sparse(Diagonal(D.K̂_S[even])), even, 0),
                          single(sparse(Diagonal(D.K̂_N[odd])), odd, 0),
                          single(Ê, even, 2), single(Ē, even, -2),
                          [cis(4π * (j - 1) / Nθ) for j = 1 : Nθ])
end

Base.show(io::IO, G::_DomainKernels) =
  print(io, "$(nameof(typeof(G))) on a $(G.Nr) × $(G.Nθ) grid (grid operators formed on access)")

_workspace(::ConformalKernels) = nothing
_has_hypersingular(::ConformalKernels) = true

# Entry (p, q) of a disk grid operator from its tables, for p = (i, j), q = (i′, j′), Δ = j - j′ mod Nθ
@inline function _circ(terms, i, j, i′, Δ)
  acc = zero(ComplexF64)
  @inbounds for (e, C) in terms
    acc += e[j] * C[i, i′, Δ]
  end
  return acc
end

# Column q (a source point) of the grid operators K_S, K_N, K_G[1, 1], K_G[1, 2], K_G[2, 2]
function _kernel_column!(kS, kN, g11, g12, g22, G::ConformalKernels, q, ws=nothing)
  Nr, Nθ = G.Nr, G.Nθ
  i′, j′ = mod1(q, Nr), cld(q, Nr)
  ζq, zq, z′q = G.ζ[q], G.z[q], G.z′[q]
  J = abs2(z′q)
  @inbounds for j = 1 : Nθ
    Δ = mod(j - j′, Nθ) + 1
    eᴱ = G.eᴱ[j]
    for i = 1 : Nr
      p = i + (j - 1) * Nr
      # m = Δz/Δζ = ρ e^{iα}: ρ² = |Δz|²/|Δζ|² and e^{2iα} = (Δz conj(Δζ))²/(|Δz|²|Δζ|²)
      if p == q
        ρ², e²ⁱᵅ = abs2(z′q), z′q^2 / abs2(z′q)
      else
        Δz, Δζ = G.z[p] - zq, G.ζ[p] - ζq
        a = Δz * conj(Δζ)
        ρ², e²ⁱᵅ = abs2(Δz) / abs2(Δζ), a^2 / abs2(a)
      end
      h = J / sqrt(ρ²)
      s = G.S[i, i′, Δ]
      e = (e²ⁱᵅ * eᴱ) * G.E[i, i′, Δ]
      ē = conj(e²ⁱᵅ * eᴱ) * G.Ē[i, i′, Δ]
      kS[p] = h * s
      kN[p] = (h / ρ²) * G.N[i, i′, Δ]
      g11[p] = h * (1.5 * s + (e + ē) / 4)
      g22[p] = h * (1.5 * s - (e + ē) / 4)
      g12[p] = h * (e - ē) * (-im / 4)
    end
  end
end

# The grid operators as dense matrices: K_S, K_N (empty without the hypersingular operator) and the 2×2 blocks
# of K_G
function _grid_matrices(G::_DomainKernels)
  N = G.Nr * G.Nθ
  hyper = _has_hypersingular(G)
  KS, G11, G12, G22 = (Matrix{ComplexF64}(undef, N, N) for _ = 1 : 4)
  KN = hyper ? Matrix{ComplexF64}(undef, N, N) : []
  chunks = collect(Iterators.partition(1 : N, cld(N, 4Threads.nthreads())))
  Threads.@threads for cs in chunks
    ws = _workspace(G)
    bN = zeros(ComplexF64, N)
    for q in cs
      _kernel_column!(view(KS, :, q), hyper ? view(KN, :, q) : bN, view(G11, :, q), view(G12, :, q),
                      view(G22, :, q), G, q, ws)
    end
  end
  K_G = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
  K_G[1, 1], K_G[1, 2], K_G[2, 1], K_G[2, 2] = G11, G12, G12, G22
  return KS, KN, K_G
end

# The operators in coefficient space, (P K Q)[idx, idx] for K_S, K_N (if any) and the blocks of K_G, without
# forming the grid operators: each column is generated, transformed and projected (rows), then the rows of the
# result are transformed and projected (columns)
function _domain_operators(G::_DomainKernels, Y, dw, even, odd)

  Nr, _, Nθ = size(Y)
  N = Nr * Nθ
  hyper = _has_hypersingular(G)
  Yₑ, nmₑ = _mode_basis(Y, even)
  Yₒ, nmₒ = _mode_basis(Y, odd)
  Rₑ, Rₒ = Yₑ .* dw, Yₒ .* dw

  # Rows, stored transposed: Tᵀ[q, p] = (P K)[idx[p], q]
  TS, T11, T12, T22 = (Matrix{ComplexF64}(undef, N, length(even)) for _ = 1 : 4)
  TN = Matrix{ComplexF64}(undef, N, hyper ? length(odd) : 0)
  bₑ = _order_blocks(Rₑ, nmₑ, true)
  bₒ = _order_blocks(Rₒ, nmₒ, true)

  # The columns are taken in batches of nb: generated, transformed by one FFT, and projected by one matrix product
  # per order
  nb = _BATCH
  plan = plan_fft!(zeros(ComplexF64, Nr, Nθ, nb), 2; flags=FFTW.ESTIMATE | FFTW.UNALIGNED)
  chunks = collect(Iterators.partition(1 : N, cld(N, 4Threads.nthreads())))
  Threads.@threads for cs in chunks
    ws = _workspace(G)
    US, U11, U12, U22 = (zeros(ComplexF64, Nr, Nθ, nb) for _ = 1 : 4)
    UN = zeros(ComplexF64, Nr, Nθ, hyper ? nb : 1)
    bN = zeros(ComplexF64, Nr, Nθ)
    for qs in Iterators.partition(cs, nb)
      for (b, q) in enumerate(qs)
        _kernel_column!(view(US, :, :, b), hyper ? view(UN, :, :, b) : bN, view(U11, :, :, b), view(U12, :, :, b),
                        view(U22, :, :, b), G, q, ws)
      end
      for (U, T) in ((US, TS), (U11, T11), (U12, T12), (U22, T22))
        plan * U
        _project_batch!(T, qs, U, bₑ, true)
      end
      if hyper
        plan * UN
        _project_batch!(TN, qs, UN, bₒ, true)
      end
    end
  end

  # Columns: row p of P K is column p of Tᵀ, and the result is written transposed back
  cols(T, Yc, nms) = _transform_columns(T, Yc, nms, Nr, Nθ, false, true)
  K̂_G = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
  K̂_G[1, 1], K̂_G[1, 2], K̂_G[2, 2] = cols(T11, Yₑ, nmₑ), cols(T12, Yₑ, nmₑ), cols(T22, Yₑ, nmₑ)
  K̂_G[2, 1] = K̂_G[1, 2]
  return cols(TS, Yₑ, nmₑ), (hyper ? cols(TN, Yₒ, nmₒ) : []), K̂_G

end

# ---- Harmonic maps ----------------------------------------------------------------------------------
# For a smooth map F that is not conformal, Δz = P Δζ + Q conj(Δζ) with the Wirtinger divided differences P, Q
# (smooth), so with μ = Q/P and ϕ the angle of Δζ on the disk,
#   1/|Δz|        = (1/|P|)    g₀(ϕ)/|Δζ|,   g₀ = |1 + μe^{-2iϕ}|⁻¹,
#   e^{2iψ}/|Δz|  = (P²/|P|³)  g₊(ϕ)/|Δζ|,   g₊ = e^{2iϕ}(1 + μe^{-2iϕ})²/|1 + μe^{-2iϕ}|³,
#   e^{-2iψ}/|Δz| = (P̄²/|P|³)  g₋(ϕ)/|Δζ|,   g₋ = conj(g₊),
# with ψ the direction of Δz. Each g = Σₖ cₖ e^{2ikϕ}, and the operators are Σₖ cₖ(μ) times the disk's grid
# operators of e^{2ikϕ}/|Δζ| (single shifts 2k, |k| ≤ Mₘ), times J/|P| and the phases. A conformal map is μ = 0;
# an affine one, constant μ (the ellipse).
#
# With z = e^{-2iϕ}, g₀ = (1 + μz)^{-1/2} (1 + μ̄/z)^{-1/2} and g₊ = z⁻¹ (1 + μz)^{1/2} (1 + μ̄/z)^{-3/2}, so with
# the binomial coefficients aⱼ, bⱼ, cⱼ of the powers -1/2, 1/2, -3/2 and s = |μ|²,
#   c⁰ₖ = μ̄ᵏ H⁰ₖ(s) (k ≥ 0, and c⁰₋ₖ = conj(c⁰ₖ)),           H⁰ₙ = Σⱼ aⱼ aⱼ₊ₙ sʲ,
#   c⁺ₖ = μ̄ᵏ⁻¹ H⁺ₖ₋₁(s) (k ≥ 1),  c⁺ₖ = μ¹⁻ᵏ H⁻₁₋ₖ(s) (k ≤ 0),  H⁺ₙ = Σⱼ bⱼ cⱼ₊ₙ sʲ,  H⁻ₙ = Σⱼ bⱼ₊ₙ cⱼ sʲ,
#   c⁻ₖ = conj(c⁺₋ₖ).
# The H are smooth on [0, max |μ|²] (singular at s = 1, a fold). For each pair only the orders with |μ|^|k| above
# rounding are summed, and the H they use are computed by a three-term recurrence (`_recur_H!`), or, for |μ| close to 1,
# from one Chebyshev series each on [0, max |μ|²] (`_clenshaw!`).
#
# The map provides P, Q for the grid points p, q (`_divdiff`, with a workspace from `_map_workspace`): the harmonic map
# (`_HarmonicMap`) by its coefficients, the Winslow map (`winslowmap`) by the divided differences of its harmonic
# inverse (`_InverseDD`).
struct MappedKernels{T} <: _DomainKernels
  Nr::Int
  Nθ::Int
  ζ::Vector{ComplexF64}
  map::T
  J::Vector{Float64}
  ks::Vector{Int}                       # the k with a nonempty disk operator, |k| ≤ K
  phases::Matrix{ComplexF64}            # phases[k + K + 1, j] = e^{2ikθⱼ}
  Cr::Array{Float64, 4}                 # real and imaginary parts of C[i, k + K + 1, i′, Δ], the tables of the k (zero
  Ci::Array{Float64, 4}                 # for an empty one), with the target radius i fastest
  K::Int
  smax::Float64                         # the H are interpolated on s ∈ [0, smax]
  cheb::Matrix{Float64}                 # Chebyshev coefficients: cheb[h, d + 1] of degree d for H number h
end

# H number h: H⁰ₙ is h = n + 1 (n = 0 … K), H⁺ₙ is K + 2 + n (n = 0 … K - 1), H⁻ₙ is 2K + 1 + n (n = 1 … K + 1)
_nH(K) = 3K + 2

# The disk operators of e^{2ikϕ}/|ζ - η|, which depend only on the grid: built once per (Mℓ, Mₘ)
const _HARMONIC_TABLES = Dict{Tuple{Int, Int}, Any}()
const _HARMONIC_TABLES_LOCK = ReentrantLock()

function _harmonic_tables(D, Y, dw, even)
  lock(_HARMONIC_TABLES_LOCK) do
    get!(_HARMONIC_TABLES, (D.Mℓ, D.Mₘ)) do
      Mₘ = D.Mₘ
      Nf = nextpow(2, 4Mₘ + 4)
      kall = collect(-Mₘ : Mₘ)
      found = Vector{Any}(nothing, length(kall))
      Threads.@threads for t in eachindex(kall)
        k = kall[t]
        ĝ = zeros(ComplexF64, Nf)
        ĝ[mod(2k, Nf) + 1] = 1
        terms = _circulants(laplace3d_angular_matrix(ĝ, D.Lspan, D.Mspan, even), even, Y, dw)
        isempty(terms) && continue
        length(terms) == 1 || error("expected the operator of e^{2ikϕ}/r to shift the order by 2k (k = $k)")
        found[t] = terms[1]
      end
      sel = findall(!isnothing, found)
      ks = kall[sel]
      phases = [found[t][1] for t in sel]
      C = [found[t][2] for t in sel]
      # Stacked as C[i, k, i′, Δ], split into real and imaginary parts, for the sums over k in `_kernel_column!`
      # (vectorized over the target radius i)
      K = maximum(abs, ks)
      Nr, Nθ = size(Y, 1), size(Y, 3)
      Ph = zeros(ComplexF64, 2K + 1, Nθ)
      Cr, Ci = zeros(Nr, 2K + 1, Nr, Nθ), zeros(Nr, 2K + 1, Nr, Nθ)
      for (t, k) in enumerate(ks)
        Ph[k + K + 1, :] .= phases[t]
        Cr[:, k + K + 1, :, :] .= real.(C[t])
        Ci[:, k + K + 1, :, :] .= imag.(C[t])
      end
      (ks, Ph, Cr, Ci)
    end
  end
end

# The series H at s, from their power series (for the interpolation)
function _harmonic_H(K, s)
  L = s < 1e-300 ? 1 : ceil(Int, log(1e-18) / log(s)) + 40
  binom(p, n) = (c = ones(n + 1); for j = 1 : n; c[j + 1] = c[j] * (p - j + 1) / j; end; c)
  a, b, c = binom(-0.5, L + K + 2), binom(0.5, L + K + 2), binom(-1.5, L + K + 2)
  H = zeros(_nH(K))
  for j = L : -1 : 0                      # smallest terms first
    sʲ = s^j
    for n = 0 : K
      H[n + 1] += a[j + 1] * a[j + n + 1] * sʲ
    end
    for n = 0 : K - 1
      H[K + 2 + n] += b[j + 1] * c[j + n + 1] * sʲ
    end
    for n = 1 : K + 1
      H[2K + 1 + n] += b[j + n + 1] * c[j + 1] * sʲ
    end
  end
  return H
end

# Chebyshev coefficients of the H on [0, smax], to the degree at which they have decayed to rounding (`H(K, s)` returns
# the `nH` series at s; the volume potentials use other series, see `_abs_H`)
function _harmonic_chebyshev(K, smax; H=_harmonic_H, nH=_nH(K))
  for d in (16, 32, 64, 128, 256)
    θs = π .* ((0 : d) .+ 0.5) ./ (d + 1)
    Hs = [H(K, smax * (1 + cos(θ)) / 2) for θ in θs]
    cheb = [(m == 0 ? 1 : 2) / (d + 1) * sum(Hs[i][h] * cos(m * θs[i]) for i = 1 : d + 1) for h = 1 : nH, m = 0 : d]
    scale = maximum(abs, cheb)
    tail = maximum(abs, cheb[:, end - 1 : end])
    # The values carry rounding errors of about 1e-16 relative, so the coefficients level off there
    (tail < 1e-14 * scale || d == 256) && return cheb[:, 1 : something(findlast(m -> maximum(abs, cheb[:, m]) > 1e-16 * scale, 1 : d + 1), 1)]
  end
end

function MappedKernels(D, map, J, Y, dw, even; name="map")

  Nr, _, Nθ = size(Y)
  ζ = vec(D.ζ)
  N = length(ζ)

  # The largest |μ| over all pairs: the interval of the interpolation. |μ| ≥ 1 for some pair: the expansion in
  # e^{2ikϕ} does not converge there (for the harmonic map, a fold)
  μmax = zeros(N)
  Threads.@threads for q = 1 : N
    mws = _map_workspace(map)
    for p = 1 : N
      P, Q = _divdiff(map, p, q, ζ[p], ζ[q], mws)
      μmax[q] = max(μmax[q], abs2(Q / P))
    end
  end
  smax = maximum(μmax)
  smax < 1 || throw(ArgumentError("the $name of γ is too deformed (|μ| = $(sqrt(smax)) ≥ 1 between two grid points): " *
                                  "use a less deformed curve or another map"))
  smax = max(smax * (1 + 1e-12), 1e-8)

  ks, phases, Cr, Ci = _harmonic_tables(D, Y, dw, even)
  K = maximum(abs, ks)
  return MappedKernels(Nr, Nθ, ζ, map, J, ks, phases, Cr, Ci, K, smax, _harmonic_chebyshev(K, smax))

end

_workspace(G::MappedKernels) = (zeros(_nH(G.K)), zeros(3(G.K + _NPOW + 10)), zeros(_nH(G.K)), zeros(ComplexF64, G.K + 2),
                                _map_workspace(G.map), _LineWork(G.Nr, G.K))

# Buffers of `_kernel_column!` for one radial line of targets: the pairs' P, |μ|², μ, the three recurrences (x, y, z
# for H⁰, H⁺, H⁻; two values each), the H (W⁰[i, n + 1] = H⁰ₙ, W⁺[i, n + 1] = H⁺ₙ, W⁻[i, n + 1] = H⁻ₙ), the powers
# μⁿ (real and imaginary parts, Πr[i, n + 1]) and the sums s₀, s₊, s₋
struct _LineWork
  P::Vector{ComplexF64}
  s::Vector{Float64}
  μr::Vector{Float64}
  μi::Vector{Float64}
  rec::Matrix{Float64}
  W⁰::Matrix{Float64}
  W⁺::Matrix{Float64}
  W⁻::Matrix{Float64}
  Πr::Matrix{Float64}
  Πi::Matrix{Float64}
  sums::Matrix{Float64}
end
_LineWork(Nr, K) = _LineWork(zeros(ComplexF64, Nr), zeros(Nr), zeros(Nr), zeros(Nr), zeros(Nr, 6),
                             (zeros(Nr, K + 3) for _ = 1 : 5)..., zeros(Nr, 6))
_has_hypersingular(::MappedKernels) = false

# The harmonic map, by the Wirtinger divided differences of its coefficients
struct _HarmonicMap
  α::Vector{ComplexF64}
  β::Vector{ComplexF64}
end
_divdiff(m::_HarmonicMap, p, q, ζ, η, mws) = _wirtinger_dd(m.α, m.β, ζ, η)
_map_workspace(::_HarmonicMap) = nothing

# The H at s (into H), by Clenshaw's recurrence for all the series at once
@inline function _clenshaw!(H, b₁, b₂, cheb, x)
  nH, n = size(cheb)
  fill!(b₁, 0.0); fill!(b₂, 0.0)
  @inbounds for m = n : -1 : 2
    @simd for h = 1 : nH
      b = cheb[h, m] + 2x * b₁[h] - b₂[h]
      b₂[h] = b₁[h]
      b₁[h] = b
    end
  end
  @inbounds @simd for h = 1 : nH
    H[h] = cheb[h, 1] + x * b₁[h] - b₂[h]
  end
  return H
end

# The same for the H of the orders n ≤ n₀ only (H⁰ₙ, H⁺ₙ, H⁻ₙ₊₁): the series that `_kernel_column!` uses for a pair with
# |μ|^(n₀-2) below rounding
@inline function _clenshaw!(H, b₁, b₂, cheb, x, K, n₀)
  n = size(cheb, 2)
  r₀, r₊, r₋ = 1 : min(K, n₀) + 1, K + 2 : K + 1 + min(K, n₀), 2K + 2 : 2K + 1 + min(K + 1, n₀ + 1)
  for r in (r₀, r₊, r₋)
    @inbounds for h in r
      b₁[h] = 0.0; b₂[h] = 0.0
    end
    @inbounds for m = n : -1 : 2
      @simd for h in r
        b = cheb[h, m] + 2x * b₁[h] - b₂[h]
        b₂[h] = b₁[h]
        b₁[h] = b
      end
    end
    @inbounds @simd for h in r
      H[h] = cheb[h, 1] + x * b₁[h] - b₂[h]
    end
  end
  return H
end

# The H for a pair with |μ| not close to 1, by recurrence. Each family is the sequence of coefficients
#   gₙ = Σⱼ C(p, j + n) C(q, j) α^{2j+n} = αⁿ Hₙ(α²)   of   (1 + αx)^p (1 + α/x)^q = Σ gₙ xⁿ,
# with (p, q) = (-1/2, -1/2) for H⁰, (-3/2, 1/2) for H⁺ and (1/2, -3/2) for H⁻ (see `_harmonic_H`). Multiplying
# x d/dx of it by (1 + αx)(1 + α/x) gives a three-term recurrence, which in Hₙ and s = α² reads
#   (p - n + 1) Hₙ₋₁ = (n(1 + s) - s(p - q)) Hₙ + s(n + 1 + q) Hₙ₊₁.
# The H are its minimal solution (Hₙ grows at most algebraically, the other solution like s⁻ⁿ), so the recurrence is run
# backwards from far enough beyond the orders needed (Miller's algorithm): started with (0, 1) at N = nmax + κ/2 + 5,
# where |μ|^κ is below rounding, the other solution has decayed by s^{(N - n)} at the order n, and the sequence is
# normalized by H₀ from its power series. This costs O(nmax + κ) per family, against O(nmax · degree) for the Chebyshev
# series.
const _NPOW = 48
const _LOG2_KEEP = 2log(1e-17)                   # log of |μ|² at which the terms are dropped
const _LOG2_REC = 2log(1e-19)                    # and at which the recurrence is accurate enough

# H₀ of the families, Σⱼ C(p, j) C(q, j) sʲ, to the term s^J (J ≤ _NPOW), by Horner's rule: H⁰₀ (p = q = -1/2), and
# H⁺₀ = H⁻₀ (p, q = -3/2, 1/2)
const _H0COEF = let binom(p, n) = (c = ones(n + 1); for j = 1 : n; c[j + 1] = c[j] * (p - j + 1) / j; end; c)
  a, b, c = binom(-0.5, _NPOW), binom(0.5, _NPOW), binom(-1.5, _NPOW)
  (a .* a, b .* c)
end
@inline function _harmonic_H0(s, J)
  A, B = _H0COEF
  h0 = h1 = 0.0
  @inbounds for j = J : -1 : 0
    h0 = muladd(h0, s, A[j + 1])
    h1 = muladd(h1, s, B[j + 1])
  end
  return h0, h1
end

# 1/(p - n + 1) for the three families (p = -1/2, -3/2, 1/2), n = 1 … _NREC
const _NREC = 1024
const _RECIP = [1 / (p - n + 1) for n = 1 : _NREC, p in (-0.5, -1.5, 0.5)]

# The H of the orders n ≤ n₀ (the same as `_clenshaw!`) for s = |μ|², with |μ|^κ below rounding (κ ≤ 2_NPOW). The three
# recurrences run together from N (independent chains, no divisions); an error s^{N-n} relative at the order n enters
# with |μ|ⁿ, so N ≥ (κ + n₀)/2 suffices
@inline function _recur_H!(H, w, s, K, n₀, κ)
  n = min(K, n₀)
  nmax = min(K + 1, n₀ + 1)
  N = max(nmax + 2, cld(κ + nmax, 2) + 4)
  x₁ = y₁ = z₁ = 1.0                              # the values at n + 1 and n + 2, for H⁰, H⁺, H⁻
  x₂ = y₂ = z₂ = 0.0
  R = _RECIP
  @inbounds for m = N : -1 : 1
    # (p - m + 1) Hₘ₋₁ = (m(1 + s) - s(p - q)) Hₘ + s(m + 1 + q) Hₘ₊₁, with p - q = 0, -2, 2 and q = -1/2, 1/2, -3/2
    x = ((m * (1 + s)) * x₁ + (s * (m + 0.5)) * x₂) * R[m, 1]
    y = ((m * (1 + s) + 2s) * y₁ + (s * (m + 1.5)) * y₂) * R[m, 2]
    z = ((m * (1 + s) - 2s) * z₁ + (s * (m - 0.5)) * z₂) * R[m, 3]
    if m - 1 <= nmax
      w[m] = x; w[N + m] = y; w[2N + m] = z      # Hₘ₋₁ of each, unnormalized
    end
    x₂, x₁ = x₁, x
    y₂, y₁ = y₁, y
    z₂, z₁ = z₁, z
  end
  h0, h1 = _harmonic_H0(s, min(_NPOW, cld(κ, 2) + 1))
  c₀, c₊, c₋ = h0 / w[1], h1 / w[N + 1], h1 / w[2N + 1]
  @inbounds for i = 0 : n
    H[i + 1] = c₀ * w[i + 1]                     # H⁰ᵢ
  end
  @inbounds for i = 0 : n - 1
    H[K + 2 + i] = c₊ * w[N + i + 1]             # H⁺ᵢ
  end
  @inbounds for i = 1 : nmax
    H[2K + 1 + i] = c₋ * w[2N + i + 1]           # H⁻ᵢ
  end
  return H
end

# Column q (a source point) of the grid operators K_S, K_G[1, 1], K_G[1, 2], K_G[2, 2] (kN is not written). The sums
# over k stop at |k| ≤ Kₚ + 1 with |μ|^Kₚ below rounding, and only the H they use are evaluated. The targets of one
# angle θⱼ (a radial line) are taken together, with the Kₚ and κ of the largest |μ| on the line, so that the
# recurrences and the sums run over the radius (vectorized). The recurrence loses digits as |μ| → 1 (2e-14 at
# |μ| = 0.8, κ = 200; 4e-12 at 0.9), so a line with κ > _KAPPA_LINE is summed pair by pair, with the H of the pairs
# with κ > 2_NPOW from their Chebyshev series
const _KAPPA_LINE = 200
function _kernel_column!(kS, kN, g11, g12, g22, G::MappedKernels, q, ws)
  lw, mws = ws[6], ws[5]
  Nr, Nθ, K = G.Nr, G.Nθ, G.K
  η = G.ζ[q]
  i′, j′ = mod1(q, Nr), cld(q, Nr)
  J = G.J[q]
  for j = 1 : Nθ
    Δ = mod(j - j′, Nθ) + 1
    smax = 0.0
    @inbounds for i = 1 : Nr
      p = i + (j - 1) * Nr
      P, Q = _divdiff(G.map, p, q, G.ζ[p], η, mws)
      μ = Q * conj(P) / abs2(P)
      lw.P[i] = P
      lw.s[i] = abs2(μ)
      lw.μr[i], lw.μi[i] = reim(μ)
      smax = max(smax, abs2(μ))
    end
    # The orders Kₚ beyond which |μ|^Kₚ is below 1e-17 (the terms kept) and κ for 1e-19 (the recurrence)
    if smax < 1e-300
      Kₚ, κ = 0, 0
    else
      L = log(smax)
      Kₚ, κ = min(K, ceil(Int, _LOG2_KEEP / L)), ceil(Int, _LOG2_REC / L) + 2
    end
    if κ <= _KAPPA_LINE
      _kernel_line!(kS, g11, g12, g22, G, lw, j, i′, Δ, J, Kₚ, κ)
    else
      _kernel_line_pairs!(kS, g11, g12, g22, G, ws, j, i′, Δ, J)
    end
  end
end

# Σₘ cheb[h, m + 1] Tₘ(x) by Clenshaw's recurrence
@inline function _chebval(cheb, h, d, x)
  b₁ = b₂ = 0.0
  @inbounds for m = d : -1 : 2
    b₁, b₂ = cheb[h, m] + 2x * b₁ - b₂, b₁
  end
  return @inbounds cheb[h, 1] + x * b₁ - b₂
end

# The kernels on line j by the recurrence and sums vectorized over the radius
function _kernel_line!(kS, g11, g12, g22, G::MappedKernels, lw::_LineWork, j, i′, Δ, J, Kₚ, κ)
  Nr, K = G.Nr, G.K
  s, μr, μi = lw.s, lw.μr, lw.μi
  W⁰, W⁺, W⁻, Πr, Πi = lw.W⁰, lw.W⁺, lw.W⁻, lw.Πr, lw.Πi
  rec, sums = lw.rec, lw.sums

  # The H of the orders up to n (H⁰, H⁺) and nmax (H⁻), by the three recurrences of `_recur_H!`, run from N
  n = min(K, Kₚ + 2)
  nmax = min(K + 1, Kₚ + 3)
  N = max(nmax + 2, cld(κ + nmax, 2) + 4)
  R = _RECIP
  @inbounds begin
    for c = 1 : 6, i = 1 : Nr
      rec[i, c] = isodd(c) ? 1.0 : 0.0          # (x₁, x₂), (y₁, y₂), (z₁, z₂)
    end
    for m = N : -1 : 1
      r₀, r₊, r₋ = R[m, 1], R[m, 2], R[m, 3]
      @simd ivdep for i = 1 : Nr
        sᵢ = s[i]
        a = m * (1 + sᵢ)
        x = (a * rec[i, 1] + (sᵢ * (m + 0.5)) * rec[i, 2]) * r₀
        y = ((a + 2sᵢ) * rec[i, 3] + (sᵢ * (m + 1.5)) * rec[i, 4]) * r₊
        z = ((a - 2sᵢ) * rec[i, 5] + (sᵢ * (m - 0.5)) * rec[i, 6]) * r₋
        rec[i, 2] = rec[i, 1]; rec[i, 1] = x
        rec[i, 4] = rec[i, 3]; rec[i, 3] = y
        rec[i, 6] = rec[i, 5]; rec[i, 5] = z
      end
      if m - 1 <= nmax
        @simd ivdep for i = 1 : Nr
          W⁰[i, m] = rec[i, 1]; W⁺[i, m] = rec[i, 3]; W⁻[i, m] = rec[i, 5]
        end
      end
    end
    # Normalized by H₀ (H⁰₀, and H⁺₀ = H⁻₀) from its power series, or, where that converges too slowly (|μ|^κ is
    # below rounding only for κ > 2_NPOW), from its Chebyshev series
    if κ <= 2_NPOW
      Jₛ = min(_NPOW, cld(κ, 2) + 1)
      A, B = _H0COEF
      @simd ivdep for i = 1 : Nr
        h0 = h1 = 0.0
        for t = Jₛ : -1 : 0
          h0 = muladd(h0, s[i], A[t + 1])
          h1 = muladd(h1, s[i], B[t + 1])
        end
        rec[i, 1], rec[i, 3], rec[i, 5] = h0 / W⁰[i, 1], h1 / W⁺[i, 1], h1 / W⁻[i, 1]
      end
    else
      cheb, d = G.cheb, size(G.cheb, 2)
      for i = 1 : Nr
        x = 2s[i] / G.smax - 1
        h0 = _chebval(cheb, 1, d, x)
        h1 = _chebval(cheb, K + 2, d, x)
        rec[i, 1], rec[i, 3], rec[i, 5] = h0 / W⁰[i, 1], h1 / W⁺[i, 1], h1 / W⁻[i, 1]
      end
    end
    for t = 1 : n + 1
      @simd ivdep for i = 1 : Nr
        W⁰[i, t] *= rec[i, 1]
      end
    end
    for t = 1 : n
      @simd ivdep for i = 1 : Nr
        W⁺[i, t] *= rec[i, 3]
      end
    end
    for t = 2 : nmax + 1
      @simd ivdep for i = 1 : Nr
        W⁻[i, t] *= rec[i, 5]
      end
    end

    # The powers μⁿ, n ≤ kk + 1
    kk = min(K, Kₚ + 1)
    @simd ivdep for i = 1 : Nr
      Πr[i, 1], Πi[i, 1] = 1.0, 0.0
    end
    for t = 2 : kk + 2
      @simd ivdep for i = 1 : Nr
        Πr[i, t] = Πr[i, t - 1] * μr[i] - Πi[i, t - 1] * μi[i]
        Πi[i, t] = Πr[i, t - 1] * μi[i] + Πi[i, t - 1] * μr[i]
      end
    end

    # k = 0: s₀ = H⁰₀ a, s₊ = μ H⁻₁ a, s₋ = μ̄ H⁻₁ a, with a = e^{0} C₀
    Cr, Ci = G.Cr, G.Ci
    pr, pi = reim(G.phases[K + 1, j])
    @simd ivdep for i = 1 : Nr
      cr, ci = Cr[i, K + 1, i′, Δ], Ci[i, K + 1, i′, Δ]
      ar, ai = pr * cr - pi * ci, pr * ci + pi * cr
      h = W⁻[i, 2]
      br, bi = h * μr[i], h * μi[i]
      sums[i, 1] = W⁰[i, 1] * ar
      sums[i, 2] = W⁰[i, 1] * ai
      sums[i, 3] = br * ar - bi * ai
      sums[i, 4] = br * ai + bi * ar
      sums[i, 5] = br * ar + bi * ai
      sums[i, 6] = br * ai - bi * ar
    end
    # The pairs ±k: with α = μᵏ H⁰ₖ, β = μᵏ⁺¹ H⁻ₖ₊₁, γ = μᵏ⁻¹ H⁺ₖ₋₁ and a∓ = e^{∓2ikθ} C∓ₖ,
    #   s₀ += α a₋ + ᾱ a₊,  s₊ += β a₋ + γ̄ a₊,  s₋ += γ a₋ + β̄ a₊
    for k = 1 : kk
      mr, mi = reim(G.phases[K + 1 - k, j])
      qr, qi = reim(G.phases[K + 1 + k, j])
      @simd ivdep for i = 1 : Nr
        c₋r, c₋i = Cr[i, K + 1 - k, i′, Δ], Ci[i, K + 1 - k, i′, Δ]
        c₊r, c₊i = Cr[i, K + 1 + k, i′, Δ], Ci[i, K + 1 + k, i′, Δ]
        a₋r, a₋i = mr * c₋r - mi * c₋i, mr * c₋i + mi * c₋r
        a₊r, a₊i = qr * c₊r - qi * c₊i, qr * c₊i + qi * c₊r
        h⁰, h⁻, h⁺ = W⁰[i, k + 1], W⁻[i, k + 2], W⁺[i, k]
        αr, αi = h⁰ * Πr[i, k + 1], h⁰ * Πi[i, k + 1]
        βr, βi = h⁻ * Πr[i, k + 2], h⁻ * Πi[i, k + 2]
        γr, γi = h⁺ * Πr[i, k], h⁺ * Πi[i, k]
        # α a₋ + ᾱ a₊
        sums[i, 1] += (αr * a₋r - αi * a₋i) + (αr * a₊r + αi * a₊i)
        sums[i, 2] += (αr * a₋i + αi * a₋r) + (αr * a₊i - αi * a₊r)
        # β a₋ + γ̄ a₊
        sums[i, 3] += (βr * a₋r - βi * a₋i) + (γr * a₊r + γi * a₊i)
        sums[i, 4] += (βr * a₋i + βi * a₋r) + (γr * a₊i - γi * a₊r)
        # γ a₋ + β̄ a₊
        sums[i, 5] += (γr * a₋r - γi * a₋i) + (βr * a₊r + βi * a₊i)
        sums[i, 6] += (γr * a₋i + γi * a₋r) + (βr * a₊i - βi * a₊r)
      end
    end

    for i = 1 : Nr
      p = i + (j - 1) * Nr
      P = lw.P[i]
      P² = abs2(P)
      h = J / sqrt(P²)
      P̂² = P^2 / P²
      s₀ = h * complex(sums[i, 1], sums[i, 2])
      e = h * P̂² * complex(sums[i, 3], sums[i, 4])
      ē = h * conj(P̂²) * complex(sums[i, 5], sums[i, 6])
      kS[p] = s₀
      g11[p] = 1.5 * s₀ + (e + ē) / 4
      g22[p] = 1.5 * s₀ - (e + ē) / 4
      g12[p] = (e - ē) * (-im / 4)
    end
  end
end

# The kernels on line j pair by pair, each with its own Kₚ, and the H by recurrence or, for |μ| close to 1, from
# their Chebyshev series
function _kernel_line_pairs!(kS, g11, g12, g22, G::MappedKernels, ws, j, i′, Δ, J)
  H, b₁, b₂, μⁿ, _, lw = ws
  Nr, K = G.Nr, G.K
  Ph, Cr, Ci = G.phases, G.Cr, G.Ci
  @inbounds for i = 1 : Nr
    p = i + (j - 1) * Nr
    P = lw.P[i]
    P² = abs2(P)
    μ = complex(lw.μr[i], lw.μi[i])
    m² = lw.s[i]
    if m² < 1e-300
      Kₚ, κ = 0, 0
    else
      L = log(m²)
      Kₚ, κ = min(K, ceil(Int, _LOG2_KEEP / L)), ceil(Int, _LOG2_REC / L) + 2
    end
    if κ <= 2_NPOW
      _recur_H!(H, b₁, m², K, Kₚ + 2, κ)
    else
      _clenshaw!(H, b₁, b₂, G.cheb, 2m² / G.smax - 1, K, Kₚ + 2)
    end
    μⁿ[1] = 1
    for n = 1 : min(K, Kₚ + 2) + 1
      μⁿ[n + 1] = μⁿ[n] * μ
    end
    s₀ = s₊ = s₋ = zero(ComplexF64)
    kk = min(K, Kₚ + 1)
    for k = -kk : kk
      a = Ph[k + K + 1, j] * complex(Cr[i, k + K + 1, i′, Δ], Ci[i, k + K + 1, i′, Δ])
      if k < 0
        s₀ += (μⁿ[1 - k] * H[1 - k]) * a
        s₊ += (μⁿ[2 - k] * H[2K + 2 - k]) * a
        s₋ += (μⁿ[-k] * H[K + 1 - k]) * a
      elseif k == 0
        s₀ += H[1] * a
        s₊ += (μⁿ[2] * H[2K + 2]) * a
        s₋ += (conj(μⁿ[2]) * H[2K + 2]) * a
      else
        s₀ += (conj(μⁿ[k + 1]) * H[k + 1]) * a
        s₊ += (conj(μⁿ[k]) * H[K + 1 + k]) * a
        s₋ += (conj(μⁿ[k + 2]) * H[2K + 2 + k]) * a
      end
    end
    h = J / sqrt(P²)
    P̂² = P^2 / P²
    s = h * s₀
    e = h * P̂² * s₊
    ē = h * conj(P̂²) * s₋
    kS[p] = s
    g11[p] = 1.5 * s + (e + ē) / 4
    g22[p] = 1.5 * s - (e + ē) / 4
    g12[p] = (e - ē) * (-im / 4)
  end
end

# ---- The transforms from their factors --------------------------------------------------------------
# The PSH transform is an FFT in θ followed by a radial projection for each azimuthal order:
# P = blockdiag(Rₘ) (F ⊗ I) and Q = (Fᴴ ⊗ I) blockdiag(Yₘ), with Yₘ[i, ℓ] = y_ℓ^m(rᵢ), Rₘ = Yₘᴴ diag(dw)
# and F[m, j] = e^{-imθⱼ} (see `_psh_factors`). The functions below use this structure in place of the
# dense matrices P and Q.

# Radial basis Yc[:, p] = y_ℓ^m(r) of the modes idx[p], and their orders (as column indices nm)
function _mode_basis(Y, idx)
  Nr = size(Y, 1)
  nms = cld.(idx, Nr)
  Yc = similar(Y, Nr, length(idx))
  for p in eachindex(idx)
    Yc[:, p] .= view(Y, :, mod1(idx[p], Nr), nms[p])
  end
  return Yc, nms
end

# Tables of the grid operator Q[:, idx] Ŝ P[idx, :] of a sparse operator Ŝ on the coefficients `idx`. A
# block of Ŝ mapping order m to order m + κ gives e^{iκθⱼ} times a block circulant in θ:
#   (Q Ŝ P)[(i, j), (i′, j′)] = Σ_κ e^{iκθⱼ} C_κ[i, i′, j - j′],   C_κ[:, :, Δ] = Σ_m e^{imθ_Δ} Y_{m+κ} Ŝ_{m+κ,m} Rₘ
# returned as the pairs (e^{iκθ}, C_κ)
function _circulants(Ŝ::SparseMatrixCSC, idx, Y, dw)

  Nr, _, Nθ = size(Y)

  # Blocks Ŝ_{m+κ,m} of each shift κ (mod Nθ), indexed by the order m of the input
  blocks = Dict{Int, Array{ComplexF64, 3}}()
  rows, vals = rowvals(Ŝ), nonzeros(Ŝ)
  for q = 1 : size(Ŝ, 2)
    l, nm = mod1(idx[q], Nr), cld(idx[q], Nr)
    for k = nzrange(Ŝ, q)
      l′, nm′ = mod1(idx[rows[k]], Nr), cld(idx[rows[k]], Nr)
      S = get!(() -> zeros(ComplexF64, Nr, Nr, Nθ), blocks, mod(nm′ - nm, Nθ))
      S[l′, l, nm] += vals[k]
    end
  end

  terms = _Terms()
  for (κ, S) in blocks
    C = zeros(ComplexF64, Nr, Nr, Nθ)
    for nm = 1 : Nθ
      nm′ = mod1(nm + κ, Nθ)
      C[:, :, nm] .= (view(Y, :, :, nm′) * view(S, :, :, nm)) * (view(Y, :, :, nm)' .* transpose(dw))
    end
    bfft!(C, 3)
    push!(terms, ([cis(2π * κ * (j - 1) / Nθ) for j = 1 : Nθ], C))
  end
  return terms

end

# The grid operator Q[:, idx] Ŝ P[idx, :] as a dense matrix
function _grid_operator(Ŝ::SparseMatrixCSC, idx, Y, dw)
  Nr, _, Nθ = size(Y)
  N = Nr * Nθ
  terms = _circulants(Ŝ, idx, Y, dw)
  A = Matrix{ComplexF64}(undef, N, N)
  A4 = reshape(A, Nr, Nθ, Nr, Nθ)
  Threads.@threads for j′ = 1 : Nθ
    for i′ = 1 : Nr, j = 1 : Nθ
      Δ = mod(j - j′, Nθ) + 1
      for i = 1 : Nr
        A4[i, j, i′, j′] = _circ(terms, i, j, i′, Δ)
      end
    end
  end
  return A
end

# Coefficient operator (P K Q)[idx, idx] of a grid operator K. Each column of K, as an (Nr, Nθ) array,
# is transformed by the FFT in θ and projected radially onto the modes in `idx`; then each row of the
# result likewise by the inverse FFT and the radial basis
function _coefficient_operator(K, idx, Y, dw)
  Nr, _, Nθ = size(Y)
  Yc, nms = _mode_basis(Y, idx)
  Tᵀ = _transform_columns(K, Yc .* dw, nms, Nr, Nθ, true, true)     # Tᵀ[c, p] = (P K)[idx[p], c]
  return _transform_columns(Tᵀ, Yc, nms, Nr, Nθ, false, true)
end

# Out[p, c] (Out[c, p] if `transposed`) = Σᵢ conj(B[i, p]) û[i, nms[p]] (forward = true) or
# Σᵢ B[i, p] û[i, nms[p]], where û is the FFT (forward) or unnormalized inverse FFT in θ of column c of A,
# reshaped to (Nr, Nθ). The columns are threaded and taken in batches, each transformed by one FFTW plan
# (execution is thread-safe; planning is not) and projected by one matrix product per order
function _transform_columns(A, B, nms, Nr, Nθ, forward, transposed=false)
  Nc = size(A, 2)
  Out = transposed ? Matrix{ComplexF64}(undef, Nc, size(B, 2)) : Matrix{ComplexF64}(undef, size(B, 2), Nc)
  blocks = _order_blocks(B, nms, forward)
  nb = _BATCH
  buf0 = zeros(ComplexF64, Nr, Nθ, nb)
  flags = FFTW.ESTIMATE | FFTW.UNALIGNED
  plan = forward ? plan_fft!(buf0, 2; flags=flags) : plan_bfft!(buf0, 2; flags=flags)
  chunks = collect(Iterators.partition(1 : Nc, cld(Nc, 4Threads.nthreads())))
  Threads.@threads for cs in chunks
    U = similar(buf0)
    for cb in Iterators.partition(cs, nb)
      for (b, c) in enumerate(cb)
        copyto!(view(U, :, :, b), view(A, :, c))
      end
      plan * U
      _project_batch!(Out, cb, U, blocks, transposed)
    end
  end
  return Out
end

# Columns per batch in `_domain_operators` and `_transform_columns`
const _BATCH = 16

# The modes grouped by order: (nm, positions r, matrix of their radial basis B[:, r], conjugated if `conjugate`), for
# the orders nm (nondecreasing in the position) that occur
function _order_blocks(B, nms, conjugate)
  issorted(nms) || throw(ArgumentError("the modes must be ordered by their azimuthal order"))
  blocks = Tuple{Int, UnitRange{Int}, Matrix{ComplexF64}}[]
  p = 1
  while p <= length(nms)
    r = p : searchsortedlast(nms, nms[p])
    push!(blocks, (nms[p], r, conjugate ? conj(B[:, r]) : B[:, r]))
    p = last(r) + 1
  end
  return blocks
end

# For the transformed columns U[:, :, b] of the columns cs[b] (a range): Out[cs[b], p] (Out[p, cs[b]] if not
# `transposed`) = Σᵢ Bₙₘ[i, p] U[i, nm, b] over the order blocks (nm, r, Bₙₘ)
function _project_batch!(Out, cs, U, blocks, transposed=true)
  n = length(cs)
  for (nm, r, Bₙₘ) in blocks
    X = view(U, :, nm, 1 : n)
    if transposed
      mul!(view(Out, cs, r), transpose(X), Bₙₘ)
    else
      mul!(view(Out, r, cs), transpose(Bₙₘ), X)
    end
  end
  return Out
end

# Out[p, c] (Out[c, p] if `transposed`) = Σᵢ conj(B[i, p]) û[i, nms[p]] (forward) or Σᵢ B[i, p] û[i, nms[p]]
function _project!(Out, c, û, B, nms, forward, transposed=false)
  Nr = size(B, 1)
  @inbounds for p in axes(B, 2)
    nm, acc = nms[p], zero(ComplexF64)
    @simd for i = 1 : Nr
      acc += (forward ? conj(B[i, p]) : B[i, p]) * û[i, nm]
    end
    if transposed
      Out[c, p] = acc
    else
      Out[p, c] = acc
    end
  end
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
