# ---- The kernel coefficients of a map that is not conformal: the series H ---------------------------
# The kernels of a map that is not conformal are sums over k of cₖ(μ) times the disk's operators of
# e^{2ikϕ}/|Δζ| (see `mapped_kernels.jl`).
#
# With z = e^{-2iϕ}, g₀ = (1 + μz)^{-1/2} (1 + μ̄/z)^{-1/2} and g₊ = z⁻¹ (1 + μz)^{1/2} (1 + μ̄/z)^{-3/2}, so with
# the binomial coefficients aⱼ, bⱼ, cⱼ of the powers -1/2, 1/2, -3/2 and s = |μ|²,
#   c⁰ₖ = μ̄ᵏ H⁰ₖ(s) (k ≥ 0, and c⁰₋ₖ = conj(c⁰ₖ)),           H⁰ₙ = Σⱼ aⱼ aⱼ₊ₙ sʲ,
#   c⁺ₖ = μ̄ᵏ⁻¹ H⁺ₖ₋₁(s) (k ≥ 1),  c⁺ₖ = μ¹⁻ᵏ H⁻₁₋ₖ(s) (k ≤ 0),  H⁺ₙ = Σⱼ bⱼ cⱼ₊ₙ sʲ,  H⁻ₙ = Σⱼ bⱼ₊ₙ cⱼ sʲ,
#   c⁻ₖ = conj(c⁺₋ₖ).
# The H are smooth on [0, max |μ|²] (singular at s = 1, a fold). For each pair only the orders with |μ|^|k| above
# rounding are summed, and the H they use are computed by a three-term recurrence (`_recur_H!`), or, for |μ| close to 1,
# from one Chebyshev series each on [0, max |μ|²] (`_clenshaw!`).

# H number h: H⁰ₙ is h = n + 1 (n = 0 … K), H⁺ₙ is K + 2 + n (n = 0 … K - 1), H⁻ₙ is 2K + 1 + n (n = 1 … K + 1)
_nH(K) = 3K + 2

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
    Hs = Vector{Any}(undef, d + 1)              # (the series at the nodes, threaded)
    Threads.@threads for i in eachindex(θs)
      Hs[i] = H(K, smax * (1 + cos(θs[i])) / 2)
    end
    Hm = [Hs[i][h] for h = 1 : nH, i = 1 : d + 1]
    cheb = Hm * [(m == 0 ? 1 : 2) / (d + 1) * cos(m * θs[i]) for i = 1 : d + 1, m = 0 : d]
    scale = maximum(abs, cheb)
    tail = maximum(abs, cheb[:, end - 1 : end])
    # The values carry rounding errors of about 1e-16 relative, so the coefficients level off there
    (tail < 1e-14 * scale || d == 256) && return cheb[:, 1 : something(findlast(m -> maximum(abs, cheb[:, m]) > 1e-16 * scale, 1 : d + 1), 1)]
  end
end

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

# The normalizing factors c₊, c₋ of H⁺, H⁻ (H⁺ₙ = c₊ w⁺ₙ, H⁻ₙ = c₋ w⁻ₙ for the unnormalized w of the recurrence), from
# that of H⁰ (c₀), through the identities
#   H⁺₀ + H⁺₁ = H⁰₁ + s H⁰₂,   H⁻₁ + s H⁻₂ = H⁰₀ + H⁰₁
# (from (1 + μ̄ e^{2iϕ}) g₊ = (e^{2iϕ} + μ) g₀). Normalizing by H⁺₀ = H⁻₀ = (2/π)(2E(s) - K(s)) instead loses digits near
# its zero, s ≈ 0.83 (|μ| ≈ 0.91): w⁺₀ carries an error of about eps |w⁺₁|, 8e-13 relative there against 8e-15 here.
# The sums above do not vanish (H⁰ₙ alternate in sign, and |H⁰ₙ| > s|H⁰ₙ₊₁|)
@inline _plus_minus_scale(c₀, s, w⁰₀, w⁰₁, w⁰₂, w⁺₀, w⁺₁, w⁻₁, w⁻₂) =
  (c₀ * (w⁰₁ + s * w⁰₂) / (w⁺₀ + w⁺₁), c₀ * (w⁰₀ + w⁰₁) / (w⁻₁ + s * w⁻₂))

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
  h0, _ = _harmonic_H0(s, min(_NPOW, cld(κ, 2) + 1))
  c₀ = h0 / w[1]
  c₊, c₋ = _plus_minus_scale(c₀, s, w[1], w[2], w[3], w[N + 1], w[N + 2], w[2N + 2], w[2N + 3])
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

# ---- The start of the recurrences ----------------------------------------------------------------------------------
# Miller's start (Hₙ₊₁ = 0 at N) is wrong by O(1), and the recurrence has to run from far enough beyond the orders kept
# for the error to decay: the other solution falls by s per step, but grows like (m/n)^{q - p} relative to the H (by
# (m/n)² for H⁺), so N ≈ (κ + nmax)/2, up to 4 nmax for |μ| ≈ 0.95. Started from the ratio r = Hₙ₊₁/Hₙ at N instead,
# with a relative error ε, the error at the orders n < N is about ε s^{N - n} (N/n)^{q - p}, weighted by |μ|ⁿ in the sums:
#
# * where |μ|^nmax is below the terms dropped (Kₚ < K), N = nmax + 2 and r₀ = (p - N)/(N + 1), the ratio at s = 0, with
#   ε ≈ e² s/((1 - s) N²) < 1e-3 at an order whose weight is already below the drop;
# * where the sums reach the order K (Kₚ = K, s ≥ s_c = e^{2 LK/(K - 1)}), N = K + 4 and r(s) from a Chebyshev series
#   in t = √(1 - s) on [s_c, s_max] (`_StartTable`), accurate to the terms dropped.
#
# The table holds the three families' r at N: H⁰, H⁺, H⁻ (p = -1/2, -3/2, 1/2; q = -1/2, 1/2, -3/2)
const _START_P = (-0.5, -1.5, 0.5)
const _START_Q = (-0.5, 0.5, -1.5)

# Whether the recurrences start so (or by Miller's algorithm only, as a reference)
const _PAIR_START = Ref(true)

# H⁺ from H⁰ upwards, by H⁺₀ = H⁰₀ + 2s H⁰₁ ((2/π)(2E - K) with (2/π)E = H⁰₀ + s H⁰₁) and
#   H⁺ₙ₊₁ = H⁰ₙ₊₁ + s H⁰ₙ₊₂ - H⁺ₙ
# (from (1 + μ̄ e^{2iϕ}) g₊ = (e^{2iϕ} + μ) g₀), instead of its own backward recurrence: an error of that recurrence
# reaches the order n as about s^{m - n} (m/n)² of its size at m, so its rounding leaves about eps/(1 - s)³ at the low
# orders, while the step above neither grows nor decays an error (and H⁰'s recurrence has no such factor)
const _HPLUS_UP = Ref(true)

# Hₙ₊₁/Hₙ at n = N for the family f, by Miller's algorithm in R from far enough that the start's error is below 1e-24
# (in Float64 the rounding leaves about 1e-15, and a series fitted to such values about 1e-14: the table is made in
# BigFloat of 128 bits)
function _start_ratio(s::R, N::Int, f::Int) where R
  p, q = R(_START_P[f]), R(_START_Q[f])
  sf = Float64(s)
  M = N + 20                                     # s^{M - N} (M/N)² < 1e-24
  for _ = 1 : 4
    sf > 0 && (M = N + 20 + ceil(Int, (log(1e-24) - 2log(M / N)) / log(sf)))
  end
  h₁, h₂ = one(R), zero(R)                       # w_m, w_{m+1}
  for m = M : -1 : N + 1
    h = ((m * (1 + s) - s * (p - q)) * h₁ + s * (m + 1 + q) * h₂) / (p - m + 1)
    h₂, h₁ = h₁, h
    if abs(h₁) > 1e100                           # (rescaled: only the ratio is kept)
      h₁, h₂ = h₁ * R(1e-100), h₂ * R(1e-100)
    end
  end
  return h₂ / h₁
end

# The ratios r(s) of the three families at N = K + 4 for s ∈ [sa, sb]: r - r₀ (about 1e-3; fitted to r itself, of size 1,
# the rounding of the coefficients' sums would add up to 1e-14) as Chebyshev series in t = √(1 - s), mapped to
# x = α t - β ∈ [-1, 1], truncated where the coefficients fall below tol. Empty (sa > sb) where no pair needs it
struct _StartTable
  N::Int
  sa::Float64
  sb::Float64
  α::Float64
  β::Float64
  c::Matrix{Float64}                             # c[m + 1, f] of Tₘ(x) in r - r₀
end

function _StartTable(K::Int, LK::Float64, smax::Float64; tol=10exp(LK), d=64)
  N = K + 4
  sa = exp(2LK / (K - 1)) * (1 - 1e-3)           # (Kₚ = K from about here, with a margin for its rounding)
  sb = isfinite(smax) ? smax + 1e-4 * (1 - smax) : NaN
  isfinite(sb) && sb > sa && sb < 1 || return _StartTable(N, 2.0, -1.0, 0.0, 0.0, zeros(1, 3))
  ta, tb = sqrt(1 - sb), sqrt(1 - sa)
  θ = [π * (i + 0.5) / (d + 1) for i = 0 : d]
  v = setprecision(BigFloat, 128) do
    [Float64(_start_ratio(1 - (big(ta) + (tb - ta) * (1 + cos(θi)) / 2)^2, N, f) - (big(_START_P[f]) - N) / (N + 1))
     for θi in θ, f = 1 : 3]
  end
  c = [(m == 0 ? 1 : 2) / (d + 1) * sum(v[i, f] * cos(m * θ[i]) for i = 1 : d + 1) for m = 0 : d, f = 1 : 3]
  n = something(findlast(m -> maximum(abs, view(c, m, :)) > tol / 4, 1 : d + 1), 1)
  return _StartTable(N, sa, sb, 2 / (tb - ta), (ta + tb) / (tb - ta), c[1 : n, :])
end

# The ratio at s from the table, r₀ + the series (in T, with t = √(1 - s) in T: the ratio needs the precision of T)
@inline function _start_eval(c, n, α, β, s::T, f, r₀::T) where T
  x = α * sqrt(one(T) - s) - β
  b₁ = b₂ = zero(T)
  @inbounds for m = n : oftype(n, -1) : oftype(n, 2)
    b₁, b₂ = c[m, f] + (x + x) * b₁ - b₂, b₁
  end
  return @inbounds r₀ + (c[1, f] + x * b₁ - b₂)
end


# Σₘ cheb[h, m + 1] Tₘ(x) by Clenshaw's recurrence
@inline function _chebval(cheb, h, d, x)
  b₁ = b₂ = 0.0
  @inbounds for m = d : -1 : 2
    b₁, b₂ = cheb[h, m] + 2x * b₁ - b₂, b₁
  end
  return @inbounds cheb[h, 1] + x * b₁ - b₂
end
