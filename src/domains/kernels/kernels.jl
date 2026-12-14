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

