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
#   limit on its length), started from the ratios Hₙ₊₁/Hₙ of `_StartTable` just above the orders kept, and fused with
#   the sums over k by Horner's rule in descending k, which is the order of the recurrence: with ω = μ̄ e^{2iθⱼ} the
#   phases of the tables enter through the base, and no arrays are needed.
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

# log of |μ|^m below which the steps m of a double-word kernel are made in its leading type (`_pair_kernel!`)
const _PAIR_SWITCH = Ref(log(1e-8))

# The start of the recurrences (`_StartTable`) in T as the kernel reads it: rows 1 : n the coefficients, row n + 1
# (α, β, on), row n + 2 (sa, sb, 0)
function _start_rows(::Type{T}, K, LK, smax) where T
  S = _StartTable(K, Float64(LK), Float64(smax))
  return T.([S.c; S.α S.β (_PAIR_START[] ? 1.0 : 0.0); S.sa S.sb 0.0])
end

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

# The steps m = m₁, m₁ - 1, …, m₂ of the recurrences and Horner sums of `_pair_kernel!`, in the arithmetic of R (the
# kernel's T, or the leading type L for the first steps: see there), from and to the state st
@inline function _pair_steps(::Type{R}, st, m₁, m₂, C, i, base, Δ, s::R, ω::Complex{R}, nmax, kk, stokes) where R
  x₁, x₂, Tp, Tm, z₁, z₂, Sm, Sp, A1, A2, A3, A4, cur_p, cur_m, up_p, up_m, x₀, x1n, x2n, z1n, z2n, mT, rB = st
  o, zc = one(R), zero(Complex{R})
  half = R(0.5f0)
  three_half = R(1.5f0)
  ω̄ = conj(ω)
  s2 = s + s
  for m = m₁ : Int32(-1) : m₂
    rC = o / (three_half - mT)                  # for H⁻ (p = 1/2) at m; for H⁰ at m - 1
    a = mT * (o + s)
    x = (a * x₁ + (s * (mT + half)) * x₂) * rB
    x₂, x₁ = x₁, x
    if stokes
      z = ((a - s2) * z₁ + (s * (mT - half)) * z₂) * rC
      z₂, z₁ = z₁, z
    else
      z = zero(R)
    end
    rB = rC
    mT -= o
    n = m - Int32(1)                            # x, z are now the order n
    n == Int32(2) && (x2n = x; z2n = z)
    n == Int32(1) && (x1n = x; z1n = z)
    n == Int32(0) && (x₀ = x)
    if n <= nmax
      lo_p = lo_m = zc
      if n >= Int32(1)
        lo_p = Complex{R}(C[i, base + n - Int32(1), Δ])
        lo_m = Complex{R}(C[i, base + Int32(1) - n, Δ])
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
        # H⁺ from H⁰ upwards (`_HPLUS_UP`), as suffix sums: with aₙ = ωⁿ C₁₊ₙ,
        #   Σₙ H⁺ₙ aₙ = H⁺₀ T₀ + ω Σⱼ ωʲ (H⁰ⱼ₊₁ + s H⁰ⱼ₊₂) Tⱼ₊₁,   Tₙ = C₁₊ₙ - ω Tₙ₊₁,
        # the second sum by Horner's rule in A2 (and the same with ω̄, C₋₁₋ₙ for A3)
        Tp = up_p - ω * Tp
        Tm = up_m - ω̄ * Tm
        if n >= Int32(1)
          D = x₁ + s * x₂                       # H⁰ₙ + s H⁰ₙ₊₁ (unnormalized)
          A2 = A2 * ω + D * Tp
          A3 = A3 * ω̄ + D * Tm
        end
      end
      up_p, up_m = cur_p, cur_m
      cur_p, cur_m = lo_p, lo_m
    end
  end
  return (x₁, x₂, Tp, Tm, z₁, z₂, Sm, Sp, A1, A2, A3, A4, cur_p, cur_m, up_p, up_m, x₀, x1n, x2n, z1n, z2n, mT, rB)
end

# The state of `_pair_steps` in another type
@inline _pair_state(::Type{R}, st) where R = map(v -> v isa Complex ? Complex{R}(v) : R(v), st)

@kernel inbounds=true function _pair_kernel!(US, U11, U12, U22, @Const(zh), @Const(zl), @Const(hh), @Const(hl),
                                             @Const(gh), @Const(gl), @Const(ad), @Const(cd), @Const(ζ), @Const(J),
                                             @Const(e1), @Const(C), @Const(rt), i′::Int32, Nr::Int32, Nθ::Int32,
                                             K::Int32,
                                             m₀::L, m₁::L, LK::L, LR::L, LS::L, stokes::Bool) where L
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

  # The start of the recurrences (`_StartTable`): the values at Nm, Nm + 1 are (1, r), with r the ratio at Nm of each
  # family, r₀ = (p - Nm)/(Nm + 1) where the orders kept end before K (from Nm = nmax + 2), or that of the table where
  # they reach K (from Nm = K + 4); else (1, 0) as by Miller's algorithm, from Nm above
  nt = size(rt, 1) % Int32
  rx = rz = zero(T)                             # (H⁰, H⁻; H⁺ comes from H⁰)
  if rt[nt - Int32(1), 3] != zero(T)
    tab = Kₚ == K && sl >= _lead(rt[nt, 1]) && sl <= _lead(rt[nt, 2])
    if Kₚ < K || tab
      Nm = tab ? K + Int32(4) : nmax + Int32(2)
      mN = T(Float32(Nm))
      dN = o / (mN + o)
      rx, rz = (-half - mN) * dN, (half - mN) * dN
      if tab
        α, β, n = rt[nt - Int32(1), 1], rt[nt - Int32(1), 2], nt - Int32(2)
        rx = _start_eval(rt, n, α, β, s, 1, rx)
        stokes && (rz = _start_eval(rt, n, α, β, s, 3, rz))
      end
    end
  end

  # The recurrences of `_recur_H!` from Nm down (x: H⁰, z: H⁻, unnormalized; H⁺ from H⁰), and the Horner sums
  #   Sp = Σₙ xₙ ωⁿ C₊ₙ, Sm = Σₙ xₙ ω̄ⁿ C₋ₙ (n ≥ 0)                                  for s₀,
  #   A1 = Σₙ zₙ ω̄ⁿ⁻¹ C₁₋ₙ, A4 = Σₙ zₙ ωⁿ⁻¹ Cₙ₋₁ (n ≥ 1), and those of H⁺ₙ, Cₙ₊₁ (n ≥ 0; see `_pair_steps`)   for s₊, s₋
  # (`_pair_steps`; the index m also as mT in T, counted down, for its arithmetic). With a double-word T, the steps
  # m > ms are made in L: a rounding of L at the step m reaches the sums scaled by about |μ|^m (the Horner terms of the
  # orders n ≥ m, and the part of the recurrences that is not their own solution, which falls by |μ|² per step), so
  # from |μ|^ms ≈ e^LS on the steps need the precision of T. The state carried into T is exact but for the sums and
  # the recurrences (the reciprocals and the table entries already read are made again in T)
  ej = e1[j]                                    # e^{2iθⱼ}
  ω = conj(μ) * ej
  mT = T(Float32(Nm))
  st = (o, rx, zc, zc, o, rz, zc, zc, zc, zc, zc, zc, zc, zc, zc, zc, zero(T), zero(T), zero(T), zero(T), zero(T), mT,
        o / (half - mT))
  ms = Nm
  if T !== L && sl > L(1f-30)
    # (|μ|^ms = e^LS; an earlier switch in the start of the recurrences, above nmax, costs the Stokes kernels digits)
    ms = max(Int32(3), min(Nm, unsafe_trunc(Int32, ceil(LS / (log(sl) / 2)))))
  end
  if ms < Nm
    stL = _pair_steps(L, _pair_state(L, st), Nm, ms + Int32(1), C, i, base, Δ, L(s), Complex{L}(ω), nmax, kk, stokes)
    # in T: the sums and recurrences as they are, but the reciprocals and the table entries of the next steps exact
    x₁, x₂, Tp, Tm, z₁, z₂, Sm, Sp, A1, A2, A3, A4, _, _, _, _, x₀, x1n, x2n, z1n, z2n, _, _ = _pair_state(T, stL)
    mT = T(Float32(ms))
    tab(k, n) = n >= Int32(1) && n <= nmax ? C[i, base + k, Δ] : zc       # (as read at the order n)
    st = (x₁, x₂, Tp, Tm, z₁, z₂, Sm, Sp, A1, A2, A3, A4, tab(ms - Int32(1), ms), tab(Int32(1) - ms, ms),
          tab(ms, ms + Int32(1)), tab(-ms, ms + Int32(1)), x₀, x1n, x2n, z1n, z2n, mT, o / (half - mT))
  end
  st = _pair_steps(T, st, ms, Int32(1), C, i, base, Δ, s, ω, nmax, kk, stokes)
  _, _, Tp, Tm, _, _, Sm, Sp, A1, A2, A3, A4, _, _, up_p, _, x₀, x1n, _, z1n, z2n, _, _ = st

  c₀ = _agm_H0(s) / x₀
  h = J[q] / sqrt(P²)
  k₀ = h * (c₀ * (Sm + Sp - x₀ * up_p))         # the k = 0 term is in both sums
  US[i, j, jp] = k₀
  if stokes
    c₋ = c₀ * (x₀ + x1n) / (z1n + s * z2n)       # (`_plus_minus_scale`)
    hp = x₀ + (s + s) * x1n                       # H⁺₀/c₀ = (H⁰₀ + 2s H⁰₁)/c₀
    s₊ = c₋ * μ * A1 + c₀ * ej * (hp * Tp + ω * A2)
    s₋ = c₀ * conj(ej) * (hp * Tm + conj(ω) * A3) + c₋ * conj(μ) * A4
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

struct _PairColumns{T, L, B, P, D, D′}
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
  host::Int                                     # columns per ring made on the host (device only): -1 balanced, or n
  tab::Any                                      # the ring tables made on the device (`_DeviceTables`), or nothing
  rt::D′                                        # the start of the recurrences (`_start_rows`), on the device
end

function _PairColumns(G::MappedKernels{_InverseDD}, ::Type{T}, backend; stokes=true, transforms=:device,
                      host_columns=0, tables=:device) where T
  tables ∈ (:device, :host) || throw(ArgumentError("tables must be :device or :host, not :$tables"))
  transforms ∈ (:device, :host) || throw(ArgumentError("transforms must be :device or :host, not :$transforms"))
  device = transforms === :device
  host = host_columns === :auto ? -1 : Int(host_columns)
  -1 <= host < G.Nθ || throw(ArgumentError("host_columns must be :auto or 0, …, $(G.Nθ - 1), not $host_columns"))
  device || host == 0 || throw(ArgumentError("host_columns needs the transforms on the device"))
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
  rt = dev(_start_rows(T, K, _pair_cutoffs(T)[1], G.smax))
  return _PairColumns{T, L, typeof(backend), typeof(pts), typeof(Ud[1]), typeof(rt)}(backend, pts,
    KA.allocate(backend, Complex{T}, Nr, 2K + 1, Nθ), zeros(Complex{T}, Nr, 2K + 1, Nθ), Ud,
    zeros(Complex{T}, device ? (0, 0, 0) : (Nr, Nθ, Nθ)), [zeros(ComplexF64, Nr, Nθ, Nθ) for _ = 1 : nU], L.(dd.cut),
    stokes, device, host, device && host == 0 && tables === :device ? _DeviceTables(G, T, backend) : nothing, rt)
end

# ---- The ring tables on the device ------------------------------------------------------------------------------
# The table of ring i′ (as `_ring_table!` makes it on the host) in T on the device: for each shift k and order nm,
# Cx[i, nm, k] = dw[i′] Σᵣ vᵣ Y[i′, lᵣ, nm] Y[i, l′ᵣ, nm′ᵣ] over the entries r of Ŝ for k with the order nm (the radial
# basis is real), then the backward FFT in nm (FFTL) and the layout C[i, k, Δ] of `_pair_kernel!`. The entries are
# grouped by (k, nm): those of the group s = (k + K) Nθ + nm are ptr[s] : ptr[s + 1] - 1
struct _DeviceTables{I, V, Y, A, P}
  ptr::I
  l::I
  l′::I
  nm′::I
  v::V
  Y::Y                                          # Y[i, l, nm], real, in T
  Cx::A                                         # (Nr, Nθ, 2K + 1)
  Cy::A
  plan::P
end

function _DeviceTables(G::MappedKernels, ::Type{T}, backend) where T
  Nr, Nθ = G.Nr, G.Nθ
  nk = length(G.shifts)
  all(iszero ∘ imag, G.Y) || throw(ArgumentError("the ring tables on the device need a real radial basis"))
  group(kc, nm) = (kc - 1) * Nθ + nm
  counts = zeros(Int, nk * Nθ)
  for (kc, e) in enumerate(G.shifts), nm in e.nm
    counts[group(kc, nm)] += 1
  end
  ptr = cumsum([1; counts])
  E = ptr[end] - 1
  l, l′, nm′, v = zeros(Int32, E), zeros(Int32, E), zeros(Int32, E), zeros(Complex{T}, E)
  pos = ptr[1 : end - 1]
  for (kc, e) in enumerate(G.shifts), r in eachindex(e.v)  # (the order of the host's sums within a group)
    g = group(kc, e.nm[r])
    o = pos[g]
    pos[g] += 1
    l[o], l′[o], nm′[o], v[o] = e.l[r], e.l′[r], e.nm′[r], Complex{T}(e.v[r])
  end
  dev(x) = _pairs_dev(backend, x)
  Cx = KA.zeros(backend, Complex{T}, Nr, Nθ, nk)
  return _DeviceTables(dev(Int32.(ptr)), dev(l), dev(l′), dev(nm′), dev(v), dev(T.(real.(G.Y))), Cx, similar(Cx),
                       FFTL.plan_bfft(Cx, 2))
end

@kernel inbounds=true function _table_sums_kernel!(Cx, @Const(Y), @Const(ptr), @Const(l), @Const(l′), @Const(nm′),
                                                   @Const(v), i′::Int32, w, Nθ::Int32)
  i, nm, kc = @index(Global, NTuple)
  g = (kc - Int32(1)) * Nθ + nm
  acc = zero(eltype(Cx))
  for r = ptr[g] : ptr[g + 1] - Int32(1)
    acc += v[r] * (Y[i′, l[r], nm] * Y[i, l′[r], nm′[r]])
  end
  Cx[i, nm, kc] = acc * w
end

@kernel inbounds=true function _table_layout_kernel!(C, @Const(Cy))
  i, kc, Δ = @index(Global, NTuple)
  C[i, kc, Δ] = Cy[i, Δ, kc]
end

# The table of ring i′ into W.C (on the device, not waited for)
function _device_table!(W::_PairColumns{T}, G::MappedKernels, i′) where T
  D = W.tab
  Nr, Nθ, nk = size(D.Cx)
  _table_sums_kernel!(W.backend)(D.Cx, D.Y, D.ptr, D.l, D.l′, D.nm′, D.v, Int32(i′), T(G.dw[i′]), Int32(Nθ);
                                 ndrange=(Nr, Nθ, nk))
  mul!(D.Cy, D.plan, D.Cx)
  _table_layout_kernel!(W.backend)(W.C, D.Cy; ndrange=(Nr, nk, Nθ))
  return W
end

# The table R of ring i′ (`_ring_table!`) into W.Ch, on the host, in the type of W (threaded over Δ)
function _stage_table!(W::_PairColumns{T}, R::_RingTable, i′) where T
  R.ring[] == i′ || error("the ring table is for ring $(R.ring[]), not $i′")
  Ch, Cr, Ci = W.Ch, R.Cr, R.Ci
  Threads.@threads for Δ in axes(Ch, 3)
    @inbounds for k in axes(Ch, 2), i in axes(Ch, 1)
      Ch[i, k, Δ] = Complex{T}(complex(Cr[i, k, Δ], Ci[i, k, Δ]))
    end
  end
  return W
end

# The staged table of ring i′ uploaded (after the work queued on the device that reads it) and its columns 1 : J into
# W.Ud (on the device, not waited for)
function _launch_ring!(W::_PairColumns{T, L}, G::MappedKernels, i′, J=G.Nθ; upload=true) where {T, L}
  Nr, Nθ, K = G.Nr, G.Nθ, G.K
  upload && copyto!(W.C, W.Ch)
  LK, LR = _pair_cutoffs(T)
  _pair_kernel!(W.backend)(W.Ud..., W.pts..., W.C, W.rt, Int32(i′), Int32(Nr), Int32(Nθ), Int32(K), W.cut..., L(LK),
                           L(LR), L(_PAIR_SWITCH[]), W.stokes; ndrange=(Nr, Nθ, J))
  return W
end

# Submit the work queued on `backend` without waiting for it (a backend that holds launches back in a batch, as Metal
# does, would otherwise start them only at the next synchronize; see the Metal extension)
_flush(backend) = nothing

# The columns of ring i′ into W.Ud (on the device, not waited for), from its table R (`_ring_table!`)
_ring_kernel!(W::_PairColumns, G::MappedKernels, R::_RingTable, i′) = _launch_ring!(_stage_table!(W, R, i′), G, i′)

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
# With `host_columns = :auto` (`domain(…; hybrid = true)`), the host makes some of the columns of each ring, balanced
# against the device (see `_domain_operators_device`); by default it makes none
_pair_columns(G, ::Nothing, stokes, transforms=nothing, host_columns=nothing) = nothing
function _pair_columns(G, (T, backend), stokes, transforms=nothing, host_columns=nothing)
  cpu = backend isa KA.CPU
  transforms = something(transforms, cpu ? :host : :device)
  host_columns = something(host_columns, 0)
  transforms === :host && host_columns === :auto && (host_columns = 0)   # (all on the host already)
  return _PairColumns(G, T, backend; stokes=stokes, transforms=transforms, host_columns=host_columns)
end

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

# ---- Columns made on the host while the device makes the others ------------------------------------------------
# The last columns J + 1 : Nθ of a ring are made by `_kernel_column!` (Float64, threaded) into `slab` (in T, the layout
# of W.Ud) and copied to W.Ud, while the device makes the columns 1 : J. The slabs are allocated at the first use
struct _HostColumns{T}
  ws::Vector{Any}                               # per thread chunk: the workspace of `_kernel_column!`,
  cols::Vector{Vector{Matrix{ComplexF64}}}      # the four columns (K_S, K_G[1, 1], [1, 2], [2, 2]),
  bN::Vector{Matrix{ComplexF64}}                # and a scratch column for K_N
  slab::Vector{Array{Complex{T}, 3}}
end

function _HostColumns(G::MappedKernels, ::Type{T}, nK) where T
  n = Threads.nthreads()
  return _HostColumns{T}(Any[_workspace(G) for _ = 1 : n], [[zeros(ComplexF64, G.Nr, G.Nθ) for _ = 1 : 4] for _ = 1 : n],
                         [zeros(ComplexF64, G.Nr, G.Nθ) for _ = 1 : n], Array{Complex{T}, 3}[])
end

function _host_columns!(H::_HostColumns{T}, G::MappedKernels, R::_RingTable, i′, js, nK, stokes) where T
  Nr, Nθ = G.Nr, G.Nθ
  isempty(H.slab) && append!(H.slab, [Array{Complex{T}, 3}(undef, Nr, Nθ, Nθ) for _ = 1 : nK])
  chunks = collect(Iterators.partition(js, cld(length(js), length(H.ws))))
  Threads.@threads for c in eachindex(chunks)
    ws, U, bN = H.ws[c], H.cols[c], H.bN[c]
    for j′ in chunks[c]
      q = i′ + (j′ - 1) * Nr
      if stokes
        _kernel_column!(U[1], bN, U[2], U[3], U[4], G, q, ws, R)
      else
        _kernel_column!(U[1], bN, U[2], U[2], U[2], G, q, ws, R, Val(false))
      end
      for t = 1 : nK
        S, u = H.slab[t], U[t]
        @inbounds for j = 1 : Nθ, i = 1 : Nr
          S[i, j, j′] = Complex{T}(u[i, j])
        end
      end
    end
  end
  return H
end

# The number of columns per ring for the host, from the costs per column of the host (c) and of the device (g) and
# the host's other work per ring (b, chiefly the next ring's table): b + n c = (Nθ - n) g
mutable struct _Balance
  n::Int        # columns on the host
  c::Float64    # host, s per column
  g::Float64    # device, s per column (its other work per ring included)
end

function _rebalance!(bal::_Balance, Nθ, elapsed, wait, tc)
  J = Nθ - bal.n
  bal.n > 0 && (bal.c = bal.c == 0 ? tc / bal.n : (bal.c + tc / bal.n) / 2)
  gm = elapsed / J
  if wait > 0.02elapsed                         # the host waited for the device: its time is measured
    bal.g = bal.g == 0 ? gm : (bal.g + gm) / 2
  else                                          # the device had time to spare: it is faster than gm, by an unknown amount
    bal.g = bal.g == 0 ? gm : 0.9min(bal.g, gm)
  end
  b = elapsed - wait - tc
  bal.c > 0 && (bal.n = clamp(round(Int, (Nθ * bal.g - b) / (bal.g + bal.c)), 0, Nθ - 1))
  return bal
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
  # Out-of-place plans into buffers made once (FFTL's in-place plans on a device go through a new array per call)
  Vd, Zd = similar(W.Ud[1]), similar(Xd[1])
  pU = FFTL.plan_fft(W.Ud[1], 2)
  pX = FFTL.plan_bfft(Xd[1], 2)
  proj, accum = _project_rows_kernel!(backend), _accumulate_kernel!(backend)
  # The transforms of the ring s of a batch (its columns in W.Ud), and those of the batch
  function transform!(s)
    for t = 1 : nK
      mul!(Vd, pU, W.Ud[t])
      proj(Xd[t], Vd, Bt, nmp, Int32(s), Int32(Nr); ndrange=(nₑ, Nθ))
    end
  end
  function accumulate!(rings)
    copyto!(ringsd, Int32[i <= length(rings) ? rings[i] : 1 for i = 1 : B])
    for t = 1 : nK
      mul!(Zd, pX, Xd[t])
      accum(Kd[t], Zd, Yc, nmp, ringsd, Int32(length(rings)); ndrange=(nₑ, nₑ))
    end
  end

  hybrid = W.host != 0
  R = W.tab === nothing ? _ring_table(G) : nothing
  if W.tab !== nothing
    # The tables on the device too: the host only queues the work, which Metal holds to a few command buffers at once
    for rings in Iterators.partition(1 : Nr, B)
      for (s, i′) in enumerate(rings)
        _device_table!(W, G, i′)
        _launch_ring!(W, G, i′; upload=false)
        transform!(s)
        _flush(backend)
      end
      accumulate!(rings)
    end
  elseif !hybrid
    # The table of a ring is made on the host while the device works on the previous ring, and uploaded once the device
    # is done with it: on an empty queue, as an upload may wait for the work queued before it (Metal's large ones do)
    for rings in Iterators.partition(1 : Nr, B)
      for (s, i′) in enumerate(rings)
        _ring_table!(R, G, i′)
        _stage_table!(W, R, i′)
        KA.synchronize(backend)
        _launch_ring!(W, G, i′)
        transform!(s)
        _flush(backend)
      end
      accumulate!(rings)
    end
  else
    # Per ring, while the device makes the columns 1 : J (and transforms the previous ring), the host makes the table
    # of the next ring and the columns J + 1 : Nθ of this one (`_host_columns!`, with this ring's table: two tables
    # alternate); its columns are then copied to the device and the ring is transformed there. The host waits for the
    # device once per ring, after its own work: the times measured set the next ring's J (`_rebalance!`), or W.host
    # fixes Nθ - J
    bal = _Balance(W.host > 0 ? W.host : max(1, Nθ ÷ 32), 0.0, 0.0)
    H = _HostColumns(G, T, nK)
    Rn = _ring_table(G)
    _ring_table!(R, G, 1)
    _stage_table!(W, R, 1)
    t₀ = time()
    nhs = 0
    for rings in Iterators.partition(1 : Nr, B)
      for (s, i′) in enumerate(rings)
        nh = bal.n
        nhs += nh
        J = Nθ - nh
        _launch_ring!(W, G, i′, J)
        _flush(backend)
        Rᵢ = R
        if i′ < Nr                                # the next ring's table (W.Ch is free: its upload is done)
          R, Rn = Rn, R
          _ring_table!(R, G, i′ + 1)
          _stage_table!(W, R, i′ + 1)
        end
        tc = nh > 0 ? @elapsed(_host_columns!(H, G, Rᵢ, i′, J + 1 : Nθ, nK, stokes)) : 0.0
        t₁ = time()
        KA.synchronize(backend)
        t₂ = time()
        W.host < 0 && _rebalance!(bal, Nθ, t₂ - t₀, t₂ - t₁, tc)
        t₀ = t₂
        if nh > 0
          o, n = Nr * Nθ * J, Nr * Nθ * nh
          for t = 1 : nK
            copyto!(W.Ud[t], o + 1, H.slab[t], o + 1, n)
          end
        end
        transform!(s)
        s == length(rings) && accumulate!(rings)
        _flush(backend)
      end
    end
    @debug "columns per ring made on the host: $(round(nhs / Nr; digits=1)) of $Nθ on average, $(bal.n) at the end"
  end
  KA.synchronize(backend)

  K̂e = out === nothing ? [Matrix{ComplexF64}(undef, nₑ, nₑ) for _ = 1 : nK] : collect(out)   # (each entry written)
  length(K̂e) == nK || throw(ArgumentError("out must hold $nK arrays"))
  for t = 1 : nK
    Kh, Kt = Array(Kd[t]), K̂e[t]
    Threads.@threads for j in axes(Kh, 2)          # (to ComplexF64, a column per task)
      @inbounds for i in axes(Kh, 1)
        Kt[i, j] = _c64(Kh[i, j])
      end
    end
    Kd[t] = KA.zeros(backend, Complex{T}, 0, 0)  # (frees the device array before the next is copied)
  end
  out === nothing || return nothing
  stokes || return K̂e[1], [], nothing
  K̂_G = Matrix{Matrix{ComplexF64}}(undef, 2, 2)
  K̂_G[1, 1], K̂_G[1, 2], K̂_G[2, 2] = K̂e[2], K̂e[3], K̂e[4]
  K̂_G[2, 1] = K̂_G[1, 2]
  return K̂e[1], [], K̂_G
end
