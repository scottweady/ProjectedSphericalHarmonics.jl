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

# e^{2πi m/N} for integers m, N, with the angle reduced exactly first: cis(2π m/N) of an unreduced m carries the
# rounding of its argument, eps · 2π m/N (3.6e-13 for the phases e^{2ikθⱼ} of M = 128, with m up to 2K Nθ)
function _cis_frac(m::Integer, N::Integer)
  r = mod(m, N)
  2r > N && (r -= N)                            # r ∈ (-N/2, N/2]
  return cispi(2r / N)
end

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
    (length(terms) == 1 && terms[1][1] ≈ [_cis_frac(κ * (j - 1), Nθ) for j = 1 : Nθ]) ||
      error("expected an operator shifting the azimuthal order by $κ")
    return terms[1][2]
  end
  Ê = laplace3d_angular_matrix(ϕ -> cis(2ϕ), D.Lspan, D.Mspan, even)
  Ē = laplace3d_angular_matrix(ϕ -> cis(-2ϕ), D.Lspan, D.Mspan, even)
  return ConformalKernels(size(Y, 1), Nθ, vec(ζ), vec(z), vec(z′),
                          single(sparse(Diagonal(D.K̂_S[even])), even, 0),
                          single(sparse(Diagonal(D.K̂_N[odd])), odd, 0),
                          single(Ê, even, 2), single(Ē, even, -2),
                          [_cis_frac(2(j - 1), Nθ) for j = 1 : Nθ])
end

Base.show(io::IO, G::_DomainKernels) =
  print(io, "$(nameof(typeof(G))) on a $(G.Nr) × $(G.Nθ) grid (grid operators formed on access)")

_workspace(::ConformalKernels) = nothing
_has_hypersingular(::ConformalKernels) = true

# The conformal tables are small (four single shifts) and kept whole: no table per ring of sources
_ring_table(::ConformalKernels) = nothing
_ring_table!(::Nothing, G, i′) = nothing

# Entry (p, q) of a disk grid operator from its tables, for p = (i, j), q = (i′, j′), Δ = j - j′ mod Nθ
@inline function _circ(terms, i, j, i′, Δ)
  acc = zero(ComplexF64)
  @inbounds for (e, C) in terms
    acc += e[j] * C[i, i′, Δ]
  end
  return acc
end

# Column q (a source point) of the grid operators K_S, K_N, K_G[1, 1], K_G[1, 2], K_G[2, 2]
function _kernel_column!(kS, kN, g11, g12, g22, G::ConformalKernels, q, ws=nothing, R=nothing)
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

# The columns are generated one ring of sources at a time (the sources (i′, j′), j′ = 1, …, Nθ, of one radius), after
# the tables of that ring (`_ring_table!`), threaded over the angle j′ in `nchunks` chunks of columns
_ring_chunks(Nθ) = collect(Iterators.partition(1 : Nθ, cld(Nθ, min(Nθ, Threads.nthreads()))))

# The grid operators as dense matrices: K_S, K_N (empty without the hypersingular operator) and the 2×2 blocks
# of K_G
function _grid_matrices(G::_DomainKernels)
  Nr, Nθ = G.Nr, G.Nθ
  N = Nr * Nθ
  hyper = _has_hypersingular(G)
  KS, G11, G12, G22 = (Matrix{ComplexF64}(undef, N, N) for _ = 1 : 4)
  KN = hyper ? Matrix{ComplexF64}(undef, N, N) : []
  R = _ring_table(G)
  chunks = _ring_chunks(Nθ)
  wss = [_workspace(G) for _ in chunks]
  bN = [zeros(ComplexF64, N) for _ in chunks]
  for i′ = 1 : Nr
    _ring_table!(R, G, i′)
    Threads.@threads for c in eachindex(chunks)
      for j′ in chunks[c]
        q = i′ + (j′ - 1) * Nr
        _kernel_column!(view(KS, :, q), hyper ? view(KN, :, q) : bN[c], view(G11, :, q), view(G12, :, q),
                        view(G22, :, q), G, q, wss[c], R)
      end
    end
  end
  K_G = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
  K_G[1, 1], K_G[1, 2], K_G[2, 1], K_G[2, 2] = G11, G12, G12, G22
  return KS, KN, K_G
end

# The inverse FFT of X[p, :, s] in the source angle, threaded over slices of the rows p and the rings s: the slices and
# their plans (made here: planning is not thread-safe), one per slice length
function _source_fft(X, flags)
  slices = collect(Iterators.partition(1 : size(X, 1), cld(size(X, 1), Threads.nthreads())))
  plans = Dict(n => plan_bfft!(view(X, 1 : n, :, 1), 2; flags=flags) for n in unique(length.(slices)))
  return slices, plans
end

function _source_fft!(X, (slices, plans), nr)
  tasks = [(ps, s) for ps in slices for s = 1 : nr]
  Threads.@threads for t in eachindex(tasks)
    ps, s = tasks[t]
    plans[length(ps)] * view(X, ps, :, s)
  end
  return X
end

_real_blocks(blocks) = all(all(iszero ∘ imag, B) for (_, _, B) in blocks) ?
  [(nm, r, real.(B)) for (nm, r, B) in blocks] : blocks

# X[p, j′, s] = Σᵢ Bₙₘ[i, p] U[i, nm, b] for the columns j′ = js[b] of the ring s, over the order blocks (nm, r, Bₙₘ):
# the row projection of `_domain_operators`, by hand (it runs threaded, where BLAS would oversubscribe the cores)
function _project_rows!(X, s, js, U, blocks)
  Nr = size(U, 1)
  @inbounds for (nm, r, Bₙₘ) in blocks, (b, j′) in enumerate(js)
    for (c, p) in enumerate(r)
      acc = zero(ComplexF64)
      @simd for i = 1 : Nr
        acc += Bₙₘ[i, c] * U[i, nm, b]
      end
      X[p, j′, s] = acc
    end
  end
  return X
end

# K̂[:, p′] += Σₛ X[:, nm(p′), s] Y[rings[s], p′] over the order blocks (nm, r, Y[:, r]), threaded over the columns p′ (by
# hand: BLAS between the threaded column passes slows them, its threads still spinning). With a real radial basis the
# update is a real axpy on the real and imaginary parts, read through real arrays on the same memory
function _accumulate_rows!(K̂, X, blocks, rings)
  n = size(K̂, 1)
  stride(K̂, 1) == 1 || throw(ArgumentError("K̂ must have unit stride down its columns"))
  cols = [(nm, p, c, B) for (nm, r, B) in blocks for (c, p) in enumerate(r)]
  real_basis = all(B isa AbstractMatrix{<:Real} for (_, _, B) in blocks)
  GC.@preserve K̂ X begin
    Xf = real_basis ? unsafe_wrap(Array, Ptr{Float64}(pointer(X)), (2n, size(X, 2), size(X, 3))) : X
    Threads.@threads for t in eachindex(cols)
      nm, p, c, B = cols[t]
      # column p of K̂ (as reals): K̂ may be a block of a larger array
      Kp = real_basis ? unsafe_wrap(Array, Ptr{Float64}(pointer(K̂, (p - 1) * n + 1)), 2n) : view(K̂, :, p)
      @inbounds for (s, i′) in enumerate(rings)
        y = B[i′, c]
        @simd for q in eachindex(Kp)
          Kp[q] += Xf[q, nm, s] * y
        end
      end
    end
  end
  return K̂
end

# Rings of sources per batch in `_domain_operators`
const _RING_BATCH = 8

# The operators in coefficient space, (P K Q)[idx, idx] for K_S, K_N (if any) and the blocks of K_G, without
# forming the grid operators. The sources are taken one ring i′ at a time: the columns of the ring are generated,
# transformed and projected (rows of P K), and every `_RING_BATCH` rings the rows are transformed in the source angle
# and added to the result, K̂[:, p′] += Σᵢ′ (P K)^[:, nm(p′), i′] Y[i′, p′]. The memory is that of the result and
# O(N Mₘ), in place of the O(N²) of the grid tables and of P K whole. With stokes = false (mapped kernels only), only
# K̂_S is made: the kernels of K_G are not summed, and their rows are neither kept nor transformed. With `columns` (a
# `_PairColumns`), the columns of each ring are made by `_pair_kernel!`, in its precision and on its device, in place
# of `_kernel_column!`
function _domain_operators(G::_DomainKernels, Y, dw, even, odd; out=nothing, stokes::Bool=true, columns=nothing)
  columns !== nothing && columns.device && return _domain_operators_device(G, Y, dw, even, columns; out, stokes)

  Nr, _, Nθ = size(Y)
  hyper = _has_hypersingular(G)
  Yₑ, nmₑ = _mode_basis(Y, even)
  Yₒ, nmₒ = _mode_basis(Y, odd)
  nₑ, nₒ = length(even), hyper ? length(odd) : 0

  # Rows (P: FFT in θ, conjugated radial basis with the weights) and columns (Q: radial basis), real when the
  # radial basis is (as it is): the hand-written products below are then half the work
  rₑ, rₒ = _real_blocks(_order_blocks(Yₑ .* dw, nmₑ, true)), _real_blocks(_order_blocks(Yₒ .* dw, nmₒ, true))
  cₑ, cₒ = _real_blocks(_order_blocks(Yₑ, nmₑ, false)), _real_blocks(_order_blocks(Yₒ, nmₒ, false))

  # The results, or the zeroed arrays given in `out` (views with unit stride down the columns, such as blocks of one
  # array): K̂_S and the blocks (1, 1), (1, 2), (2, 2) of K̂_G, or K̂_S alone without stokes
  nK = stokes ? 4 : 1
  K̂e = out === nothing ? [zeros(ComplexF64, nₑ, nₑ) for _ = 1 : nK] : collect(out)
  length(K̂e) == nK || throw(ArgumentError("out must hold $nK arrays"))
  K̂N = zeros(ComplexF64, nₒ, nₒ)

  # X[p, j′, s]: row p of P K for the source (i′, j′) of the ring s of the batch, for each operator of K̂e
  B = min(_RING_BATCH, Nr)
  Xe = [zeros(ComplexF64, nₑ, Nθ, B) for _ = 1 : nK]
  XN = zeros(ComplexF64, nₒ, Nθ, B)
  flags = FFTW.ESTIMATE | FFTW.UNALIGNED
  fftₑ = _source_fft(Xe[1], flags)
  fftₒ = hyper ? _source_fft(XN, flags) : nothing

  # Per chunk of columns of a ring: the workspace of the kernel and the columns, transformed by one FFT
  chunks = _ring_chunks(Nθ)
  nb = length(chunks[1])
  plan = plan_fft!(zeros(ComplexF64, Nr, Nθ, nb), 2; flags=flags)
  # (without stokes, the columns of K_G go to one scratch column bG)
  bufs = [(_workspace(G), [zeros(ComplexF64, Nr, Nθ, nb) for _ = 1 : nK], zeros(ComplexF64, Nr, Nθ, hyper ? nb : 1),
           zeros(ComplexF64, Nr, Nθ), zeros(ComplexF64, Nr, Nθ)) for _ in chunks]
  R = _ring_table(G)

  pairs = [[(Xe[t], K̂e[t], cₑ) for t = 1 : nK]; hyper ? [(XN, K̂N, cₒ)] : []]
  for rings in Iterators.partition(1 : Nr, B)
    for (s, i′) in enumerate(rings)
      _ring_table!(R, G, i′)
      columns === nothing || _ring_columns!(columns, G, R, i′)
      Threads.@threads for c in eachindex(chunks)
        ws, Ue, UN, bN, bG = bufs[c]
        for js in Iterators.partition(chunks[c], nb)
          for (b, j′) in enumerate(js)
            q = i′ + (j′ - 1) * Nr
            if columns !== nothing
              for t in eachindex(Ue)
                copyto!(view(Ue[t], :, :, b), view(columns.U[t], :, :, j′))
              end
            elseif stokes
              _kernel_column!(view(Ue[1], :, :, b), hyper ? view(UN, :, :, b) : bN, view(Ue[2], :, :, b),
                              view(Ue[3], :, :, b), view(Ue[4], :, :, b), G, q, ws, R)
            else
              _kernel_column!(view(Ue[1], :, :, b), bN, bG, bG, bG, G, q, ws, R, Val(false))
            end
          end
          for (U, X) in zip(Ue, Xe)
            plan * U
            _project_rows!(X, s, js, U, rₑ)
          end
          if hyper
            plan * UN
            _project_rows!(XN, s, js, UN, rₒ)
          end
        end
      end
    end
    # The rows of the batch: inverse FFT in the source angle, and the radial basis at the rings of the batch
    nr = length(rings)
    for (X, K̂, cb) in pairs
      _source_fft!(X, X === XN ? fftₒ : fftₑ, nr)
      _accumulate_rows!(K̂, X, cb, rings)
    end
  end

  # With `out`, the results are in its arrays (gathering views into K̂_G below would copy them)
  out === nothing || return nothing
  stokes || return K̂e[1], [], nothing
  K̂_G = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
  K̂_G[1, 1], K̂_G[1, 2], K̂_G[2, 2] = K̂e[2], K̂e[3], K̂e[4]
  K̂_G[2, 1] = K̂_G[1, 2]
  return K̂e[1], (hyper ? K̂N : []), K̂_G

end
