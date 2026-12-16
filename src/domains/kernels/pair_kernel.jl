# ---- The kernels of a mapped domain pair by pair, generic in the precision and the device --------------------------
# The columns of the grid operators K_S, K_G[1, 1], K_G[1, 2], K_G[2, 2] for the sources of one ring i′, as one
# KernelAbstractions kernel with one work item per pair (target p = (i, j), source q = (i′, j′)), in the real type T
# on any backend (the CPU, or a GPU: Metal, CUDA). T is Float64, Float32, or a double-word type built from Float32
# (such as MultiFloats' Float32x2, about 47 bits), which gives near-Float64 accuracy on GPUs without Float64. The
# kernel computes the same sums as `_kernel_column!`:
#
# * P, Q from the divided differences of the inverse map (`_inverse_pq`), with the points z, h, g stored as two numbers
#   of type T each (hi + lo), so that the differences of close points are exact (Sterbenz's lemma) in Float32 too.
#   The cut of `_cut_split` is applied as in `_divdiff`.
# * The H⁰, H⁺, H⁻ by the backward recurrence of `_recur_H!` (with the reciprocals computed on the fly, so with no
#   limit on its length), fused with the sums over k by Horner's rule in descending k, which is the order of the
#   recurrence: with ω = μ̄ e^{2iθⱼ} the phases of the tables enter through the base, and no arrays are needed.
# * H⁰ normalized by H⁰₀ = (2/π)K(s) from the arithmetic-geometric mean, and H⁺, H⁻ through H⁰ (`_plus_minus_scale`).
#
# The sums are truncated where |μ|^k falls below the rounding of T (`_pair_cutoffs`). In Float32 the result is
# accurate to about 1e-6 (|μ| ≤ 0.5: 5e-7; |μ| ≈ 0.9: 1e-5). The choices that need few digits (the truncation orders,
# and the weight of the cut) are made on the leading part of the values (`_lead`, Float32 for a double-word type), and
# the kernel uses no Float64 constants or integer-to-T conversions, which a GPU without Float64 cannot compile.

using KernelAbstractions
const KA = KernelAbstractions
import FFTL

# The leading part of x, in a hardware type (for the decisions above); x in Float64 on the host. For a double-word type
# of Float32 (hi + lo), Float32(x) is hi and x - hi is lo
_lead(x::Union{Float32, Float64}) = x
_lead(x::AbstractFloat) = Float32(x)
_leadtype(::Type{T}) where T = typeof(_lead(one(T)))
_to64(x::Union{Float32, Float64}) = Float64(x)
_to64(x::AbstractFloat) = (h = Float32(x); Float64(h) + Float64(Float32(x - h)))
_c64(z::Complex) = ComplexF64(_to64(real(z)), _to64(imag(z)))

# log of the size below which the terms |μ|^k are dropped, and below which the recurrence is accurate enough (for |μ|^κ):
# about u/10 and u/1000 for the unit roundoff u of T
_pair_cutoffs(::Type{Float64}) = (log(1e-17), log(1e-19))
_pair_cutoffs(::Type{Float32}) = (log(3f-8), log(1f-9))
_pair_cutoffs(::Type{T}) where T = (u = 2.0^(-precision(T)); (log(u / 30), log(u / 3000)))

# H⁰₀(s) = ₂F₁(1/2, 1/2; 1; s) = (2/π) K(s) = 1/AGM(1, √(1 - s)). The AGM converges quadratically: 8 steps reach
# 1e-30 for s ≤ 0.9999 (a fixed count: no test against eps(T), and no divergence between work items)
@inline function _agm_H0(s::T) where T
  o = one(T)
  a, b = o, sqrt(max(o - s, zero(T)))
  for _ = 1 : 8
    a, b = (a + b) * T(0.5f0), sqrt(a * b)
  end
  return (o + o) / (a + b)
end

@kernel inbounds=true function _pair_kernel!(US, U11, U12, U22, @Const(zh), @Const(zl), @Const(hh), @Const(hl),
                                             @Const(gh), @Const(gl), @Const(ad), @Const(cd), @Const(ζ), @Const(J),
                                             @Const(e1), @Const(C), i′::Int32, Nr::Int32, Nθ::Int32, K::Int32,
                                             m₀::L, m₁::L, LK::L, LR::L, stokes::Bool) where L
  i, j, jp = @index(Global, NTuple)
  p = i + (j - 1) * Nr
  q = i′ + (jp - 1) * Nr
  Δ = mod(j - jp, Nθ) + 1
  zc = zero(eltype(US))
  T = typeof(real(zc))
  o = one(T)
  half, three_half = T(0.5f0), T(1.5f0)

  # P, Q (`_inverse_pq`, `_divdiff`)
  if p == q
    A, Cq = ad[p], cd[p]
  else
    dz = (zh[p] - zh[q]) + (zl[p] - zl[q])
    dh = (hh[p] - hh[q]) + (hl[p] - hl[q])
    dg = (gh[p] - gh[q]) + (gl[p] - gl[q])
    v = conj(dz) / abs2(dz)
    A, Cq = dh * v, conj(dg * v)
  end
  d = o / (abs2(A) - abs2(Cq))
  P, Q = conj(A) * d, -Cq * d
  if p != q && isfinite(m₀)
    ol = one(L)
    v₀, v₁ = m₀^2 / (ol + m₀^2), m₁^2 / (ol + m₁^2)
    x = (_lead(abs2(Q) / (abs2(P) + abs2(Q))) - v₀) / (v₁ - v₀)
    if x > zero(L)
      τ = T(x >= ol ? ol : ol / (ol + exp(ol / x - ol / (ol - x))))
      Δζ = ζ[p] - ζ[q]
      P, Q = P + τ * Q * conj(Δζ) / Δζ, (o - τ) * Q
    end
  end
  P² = abs2(P)
  μ = Q * conj(P) / P²
  s = abs2(μ)

  # The orders kept, |k| ≤ kk, and the start Nm of the recurrence
  Kₚ = κ = Int32(0)
  sl = _lead(s)
  if sl > L(1f-30)
    Lμ = log(sl) / 2
    Kₚ = min(K, unsafe_trunc(Int32, ceil(LK / Lμ)))
    κ = unsafe_trunc(Int32, ceil(LR / Lμ)) + Int32(2)
  end
  kk = min(K, Kₚ + Int32(1))
  nmax = kk + Int32(1)
  Nm = max(nmax + Int32(2), cld(κ + nmax, Int32(2)) + Int32(4))
  base = K + Int32(1)

  # The recurrences of `_recur_H!` from Nm down (x: H⁰, y: H⁺, z: H⁻, unnormalized), and the Horner sums
  #   Sp = Σₙ xₙ ωⁿ C₊ₙ, Sm = Σₙ xₙ ω̄ⁿ C₋ₙ (n ≥ 0)                                  for s₀,
  #   A1 = Σₙ zₙ ω̄ⁿ⁻¹ C₁₋ₙ, A4 = Σₙ zₙ ωⁿ⁻¹ Cₙ₋₁ (n ≥ 1), A2, A3 the same with yₙ, Cₙ₊₁ (n ≥ 0)   for s₊, s₋
  # (the index m also as mT in T, counted down, for its arithmetic)
  ej = e1[j]                                    # e^{2iθⱼ}
  ω = conj(μ) * ej
  ω̄ = conj(ω)
  x₁ = y₁ = z₁ = o
  x₂ = y₂ = z₂ = zero(T)
  Sm = Sp = A1 = A2 = A3 = A4 = zc
  cur_p = cur_m = up_p = up_m = zc
  x₀ = x1n = x2n = y₀ = y1n = z1n = z2n = zero(T)
  mT = T(Float32(Nm))
  s2 = s + s
  rA = o / (-half - mT)                         # 1/(p - m + 1) for H⁺ (p = -3/2), at m + 1
  rB = o / (half - mT)                          # and for H⁰ (p = -1/2), at m
  for m = Nm : Int32(-1) : Int32(1)
    rC = o / (three_half - mT)                  # for H⁻ (p = 1/2) at m; for H⁺ at m - 1, H⁰ at m - 1
    a = mT * (o + s)
    x = (a * x₁ + (s * (mT + half)) * x₂) * rB
    x₂, x₁ = x₁, x
    if stokes
      y = ((a + s2) * y₁ + (s * (mT + three_half)) * y₂) * rA
      z = ((a - s2) * z₁ + (s * (mT - half)) * z₂) * rC
      y₂, y₁ = y₁, y
      z₂, z₁ = z₁, z
    else
      y = z = zero(T)
    end
    rA, rB = rB, rC
    mT -= o
    n = m - Int32(1)                            # x, y, z are now the order n
    n == Int32(2) && (x2n = x; z2n = z)
    n == Int32(1) && (x1n = x; y1n = y; z1n = z)
    n == Int32(0) && (x₀ = x; y₀ = y)
    if n <= nmax
      lo_p = lo_m = zc
      if n >= Int32(1)
        lo_p = C[i, base + n - Int32(1), Δ]
        lo_m = C[i, base + Int32(1) - n, Δ]
        if stokes
          A1 = A1 * ω̄ + z * lo_m
          A4 = A4 * ω + z * lo_p
        end
      end
      if n <= kk
        Sm = Sm * ω̄ + x * cur_m
        Sp = Sp * ω + x * cur_p
      end
      if stokes && n <= kk - Int32(1)
        A2 = A2 * ω + y * up_p
        A3 = A3 * ω̄ + y * up_m
      end
      up_p, up_m = cur_p, cur_m
      cur_p, cur_m = lo_p, lo_m
    end
  end

  c₀ = _agm_H0(s) / x₀
  h = J[q] / sqrt(P²)
  k₀ = h * (c₀ * (Sm + Sp - x₀ * up_p))         # the k = 0 term is in both sums
  US[i, j, jp] = k₀
  if stokes
    c₊, c₋ = _plus_minus_scale(c₀, s, x₀, x1n, x2n, y₀, y1n, z1n, z2n)
    s₊ = c₋ * μ * A1 + c₊ * ej * A2
    s₋ = c₊ * conj(ej) * A3 + c₋ * conj(μ) * A4
    P̂² = P * P / P²
    e, ē = h * P̂² * s₊, h * conj(P̂²) * s₋
    quarter = T(0.25f0)
    U11[i, j, jp] = three_half * k₀ + (e + ē) * quarter
    U22[i, j, jp] = three_half * k₀ - (e + ē) * quarter
    U12[i, j, jp] = (e - ē) * Complex{T}(zero(T), -quarter)
  end
end

# The columns of a ring by `_pair_kernel!` in type T on `backend`, in Ud on the device (Nr × Nθ × Nθ, the column of the
# source (i′, j′) in Ud[:, :, j′]). With `transforms = :device` the transforms follow on the device
# (`_domain_operators_device`); with `:host`, the columns are copied to U on the host (ComplexF64) for the transforms of
# `_domain_operators`. The point data and buffers are made once
_pairs_dev(backend, x) = (y = KA.allocate(backend, eltype(x), size(x)); copyto!(y, x); y)
_two_float(T, x) = (hi = Complex{T}.(x); (hi, Complex{T}.(x .- _c64.(hi))))

struct _PairColumns{T, L, B, P, D}
  backend::B
  pts::P                                        # zh, zl, hh, hl, gh, gl, ad, cd, ζ, J, e1 on the device
  C::D                                          # the ring table C[i, k + K + 1, Δ], Complex{T}, on the device
  Ch::Array{Complex{T}, 3}
  Ud::Vector{D}                                 # the columns on the device (K_S, then K_G[1, 1], [1, 2], [2, 2])
  Uh::Array{Complex{T}, 3}                      # one column block on the host, in T (:host only)
  U::Vector{Array{ComplexF64, 3}}               # the columns on the host (:host only)
  cut::NTuple{2, L}
  stokes::Bool
  device::Bool                                  # transforms = :device
end

function _PairColumns(G::MappedKernels{_InverseDD}, ::Type{T}, backend; stokes=true, transforms=:device) where T
  transforms ∈ (:device, :host) || throw(ArgumentError("transforms must be :device or :host, not :$transforms"))
  device = transforms === :device
  dd = G.map
  Nr, Nθ, K = G.Nr, G.Nθ, G.K
  L = _leadtype(T)
  dev(x) = _pairs_dev(backend, x)
  (zh, zl), (hh, hl), (gh, gl) = _two_float(T, dd.z), _two_float(T, dd.h), _two_float(T, dd.g)
  pts = dev.((zh, zl, hh, hl, gh, gl, Complex{T}.(dd.a), Complex{T}.(dd.c), Complex{T}.(G.ζ), T.(G.J),
              Complex{T}.(G.phases[K + 2, :])))
  nU = device ? 0 : stokes ? 4 : 1
  # (all four are arguments of the kernel; without stokes the last three are not written, and one array serves)
  Ud = stokes ? [KA.allocate(backend, Complex{T}, Nr, Nθ, Nθ) for _ = 1 : 4] :
       (U₁ = KA.allocate(backend, Complex{T}, Nr, Nθ, Nθ); U₀ = KA.allocate(backend, Complex{T}, 1, 1, 1); [U₁, U₀, U₀, U₀])
  return _PairColumns{T, L, typeof(backend), typeof(pts), typeof(Ud[1])}(backend, pts,
    KA.allocate(backend, Complex{T}, Nr, 2K + 1, Nθ), zeros(Complex{T}, Nr, 2K + 1, Nθ), Ud,
    zeros(Complex{T}, device ? (0, 0, 0) : (Nr, Nθ, Nθ)), [zeros(ComplexF64, Nr, Nθ, Nθ) for _ = 1 : nU], L.(dd.cut),
    stokes, device)
end

# The columns of ring i′ into W.Ud (on the device, not waited for), from its table R (`_ring_table!`)
function _ring_kernel!(W::_PairColumns{T, L}, G::MappedKernels, R::_RingTable, i′) where {T, L}
  Nr, Nθ, K = G.Nr, G.Nθ, G.K
  R.ring[] == i′ || error("the ring table is for ring $(R.ring[]), not $i′")
  @inbounds for Δ = 1 : Nθ, k = 1 : 2K + 1, i = 1 : Nr
    W.Ch[i, k, Δ] = Complex{T}(complex(R.Cr[i, k, Δ], R.Ci[i, k, Δ]))
  end
  copyto!(W.C, W.Ch)
  LK, LR = _pair_cutoffs(T)
  _pair_kernel!(W.backend)(W.Ud..., W.pts..., W.C, Int32(i′), Int32(Nr), Int32(Nθ), Int32(K), W.cut..., L(LK), L(LR),
                           W.stokes; ndrange=(Nr, Nθ, Nθ))
  return W
end

# The same, and the columns copied to W.U on the host (ComplexF64)
function _ring_columns!(W::_PairColumns, G::MappedKernels, R::_RingTable, i′)
  W.device && throw(ArgumentError("the columns of a _PairColumns with transforms = :device stay on the device"))
  _ring_kernel!(W, G, R, i′)
  KA.synchronize(W.backend)
  for t in eachindex(W.U)
    copyto!(W.Uh, W.Ud[t])
    W.U[t] .= _c64.(W.Uh)                       # to ComplexF64, for the transforms on the host
  end
  return W
end

# The `columns` of `_domain_operators` for (precision, backend), or nothing. The transforms go to the device on a GPU,
# and stay on the host (threaded, Float64) on the CPU backend, unless `transforms` says otherwise
_pair_columns(G, ::Nothing, stokes, transforms=nothing) = nothing
_pair_columns(G, (T, backend), stokes, transforms=nothing) =
  _PairColumns(G, T, backend; stokes=stokes, transforms=something(transforms, backend isa KA.CPU ? :host : :device))

# ---- The operators with the transforms on the device ---------------------------------------------------------------
# `_domain_operators` with every step after the ring tables on the device, in the type T of W: per ring, the columns
# (`_ring_kernel!`), their FFT in θ (FFTL) and their projection on the radial basis (`_project_rows_kernel!`), the rows
# X[p, j′, s] of P K; every `_RING_BATCH` rings, the inverse FFT of the rows in the source angle (FFTL) and their sum
# into K̂ with the radial basis at the rings (`_accumulate_kernel!`). K̂ is accumulated on the device, in T, and
# copied to the host (ComplexF64) at the end. The products are KernelAbstractions kernels, so that they run in any
# T (a double-word type has no BLAS)

# X[p, j′, s] = Σᵢ U[i, nm(p), j′] Bt[p, i], with Bt[p, i] = Y[i, p] dw[i] (real)
@kernel inbounds=true function _project_rows_kernel!(X, @Const(U), @Const(Bt), @Const(nmp), s::Int32, Nr::Int32)
  p, j′ = @index(Global, NTuple)
  nm = nmp[p]
  acc = zero(eltype(X))
  for i = Int32(1) : Nr
    acc += U[i, nm, j′] * Bt[p, i]
  end
  X[p, j′, s] = acc
end

# K[q, p′] += Σₛ X[q, nm(p′), s] Yc[rings[s], p′]
@kernel inbounds=true function _accumulate_kernel!(K, @Const(X), @Const(Yc), @Const(nmp), @Const(rings), nr::Int32)
  q, p′ = @index(Global, NTuple)
  nm = nmp[p′]
  acc = K[q, p′]
  for s = Int32(1) : nr
    acc += X[q, nm, s] * Yc[rings[s], p′]
  end
  K[q, p′] = acc
end

function _domain_operators_device(G::MappedKernels, Y, dw, even, W::_PairColumns{T}; out=nothing,
                                  stokes::Bool=true) where T
  W.stokes == stokes || throw(ArgumentError("the _PairColumns were made with stokes = $(W.stokes)"))
  backend = W.backend
  Nr, _, Nθ = size(Y)
  Yₑ, nmₑ = _mode_basis(Y, even)
  all(iszero ∘ imag, Yₑ) || throw(ArgumentError("the transforms on the device need a real radial basis"))
  nₑ = length(even)
  dev(x) = _pairs_dev(backend, x)
  Bt = dev(T.(permutedims(real.(Yₑ) .* dw)))     # (nₑ, Nr): the rows of P (the basis is real: no conjugate)
  Yc = dev(T.(real.(Yₑ)))                         # (Nr, nₑ): the columns of Q
  nmp = dev(Int32.(nmₑ))
  nK = stokes ? 4 : 1
  Kd = [KA.zeros(backend, Complex{T}, nₑ, nₑ) for _ = 1 : nK]
  B = min(_RING_BATCH, Nr)
  Xd = [KA.zeros(backend, Complex{T}, nₑ, Nθ, B) for _ = 1 : nK]
  ringsd = KA.allocate(backend, Int32, B)
  pU = FFTL.plan_fft!(W.Ud[1], 2)
  pX = FFTL.plan_bfft!(Xd[1], 2)
  proj, accum = _project_rows_kernel!(backend), _accumulate_kernel!(backend)
  R = _ring_table(G)
  for rings in Iterators.partition(1 : Nr, B)
    for (s, i′) in enumerate(rings)
      _ring_table!(R, G, i′)
      _ring_kernel!(W, G, R, i′)
      for t = 1 : nK
        pU * W.Ud[t]
        proj(Xd[t], W.Ud[t], Bt, nmp, Int32(s), Int32(Nr); ndrange=(nₑ, Nθ))
      end
      KA.synchronize(backend)                     # (before the next ring's table is uploaded)
    end
    copyto!(ringsd, Int32[i <= length(rings) ? rings[i] : 1 for i = 1 : B])
    for t = 1 : nK
      pX * Xd[t]
      accum(Kd[t], Xd[t], Yc, nmp, ringsd, Int32(length(rings)); ndrange=(nₑ, nₑ))
    end
  end
  KA.synchronize(backend)

  K̂e = out === nothing ? [zeros(ComplexF64, nₑ, nₑ) for _ = 1 : nK] : collect(out)
  length(K̂e) == nK || throw(ArgumentError("out must hold $nK arrays"))
  for t = 1 : nK
    K̂e[t] .= _c64.(Array(Kd[t]))
    Kd[t] = KA.zeros(backend, Complex{T}, 0, 0)  # (frees the device array before the next is copied)
  end
  out === nothing || return nothing
  stokes || return K̂e[1], [], nothing
  K̂_G = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
  K̂_G[1, 1], K̂_G[1, 2], K̂_G[2, 2] = K̂e[2], K̂e[3], K̂e[4]
  K̂_G[2, 1] = K̂_G[1, 2]
  return K̂e[1], [], K̂_G
end
