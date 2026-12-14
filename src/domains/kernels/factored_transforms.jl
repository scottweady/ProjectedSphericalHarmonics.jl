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
