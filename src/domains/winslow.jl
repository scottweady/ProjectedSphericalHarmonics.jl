
using LinearAlgebra

# ---- The Winslow (elliptic grid generation) map ------------------------------------------------------
# The inverse map ζ(z): Ω → disk is harmonic, with boundary values e^{it} at γ(t). The disk is convex, so by the
# Radó–Kneser–Choquet theorem ζ is a diffeomorphism for any simply connected Ω; its inverse F is the map from the
# disk.
#
# The real and imaginary parts of ζ(z) are harmonic: each is Re H for a holomorphic H = C[φ], C the Cauchy
# integral over the boundary, with a real density φ solving the second-kind equation (I/2 + K) φ = g (K the double
# layer). H and H′ are evaluated from their boundary values by the barycentric Cauchy formula, accurate up to the
# boundary. F and its derivatives at a point w of the disk follow from the inverse: z = F(w) by Newton's method for
# ζ(z) = w, and with α = ∂ζ, β = ∂̄ζ at z, J = |α|² - |β|²: ∂F = conj(α)/J, ∂̄F = -β/J.

# The upsampled boundary: points, derivative times the trapezoid weight, and the matrix of I/2 + K
struct _WinslowBoundary
  γ::Vector{ComplexF64}
  γ′h::Vector{ComplexF64}
  A::Matrix{Float64}
end

function _WinslowBoundary(γs; α=4)
  γs = vec(ComplexF64.(γs))
  γ′ = derivative_fourier(γs, 2π)
  γ″ = derivative_fourier(γs, 2π, 2)
  γ, γ′, γ″ = α == 1 ? (γs, γ′, γ″) : (upsample(γs, α), upsample(γ′, α), upsample(γ″, α))
  N = length(γ)
  h = 2π / N
  A = Matrix{Float64}(undef, N, N)
  Threads.@threads for j = 1 : N
    @inbounds for i = 1 : N
      A[i, j] = i == j ? 0.5 + imag(γ″[i] / (2γ′[i])) * h / 2π : imag(γ′[j] * h / (γ[j] - γ[i])) / 2π
    end
  end
  return _WinslowBoundary(γ, γ′ .* h, A)
end

# Boundary values of H = C[φ] and of H′: H⁺(w₀) = φ(w₀) + (1/2πi) ∫ (φ(w) - φ(w₀))/(w - w₀) dw (a smooth integrand,
# φ′ on the diagonal), H′ = (dH⁺/dt)/γ′
function _boundary_trace(B::_WinslowBoundary, φ)
  N = length(B.γ)
  φ′h = real.(derivative_fourier(complex.(φ), 2π)) .* (2π / N)
  H = Vector{ComplexF64}(undef, N)
  Threads.@threads for i = 1 : N
    acc = complex(φ′h[i])
    @inbounds for j = 1 : N
      j == i && continue
      acc += (φ[j] - φ[i]) * B.γ′h[j] / (B.γ[j] - B.γ[i])
    end
    H[i] = φ[i] + acc / (2π * im)
  end
  return H, derivative_fourier(H, 2π) .* (2π / N) ./ B.γ′h
end

# The boundary and the traces of Hξ, Hξ′, Hη, Hη′, where ζ(z) = Re Hξ + i Re Hη
function _winslow_traces(γs, α)
  B = _WinslowBoundary(γs; α)
  A = lu(B.A)
  t = 2π .* (0 : length(B.γ) - 1) ./ length(B.γ)
  Hξ, Hξ′ = _boundary_trace(B, A \ cos.(t))
  Hη, Hη′ = _boundary_trace(B, A \ sin.(t))
  return (; B.γ, B.γ′h, Hξ, Hξ′, Hη, Hη′)
end

# ---- The map ------------------------------------------------------------------------------------------

"""
    WinslowMap

The Winslow map of the disk onto a domain, as computed by `winslowmap`: it keeps the boundary values of the harmonic
inverse map. `F(ζ)` evaluates it at points of the closed disk, by Newton's method on the inverse; `∂(F, ζ)` and
`∂̄(F, ζ)` are its Wirtinger derivatives.
"""
struct WinslowMap
  # Boundary points and γ′ times the trapezoid weight, then the traces, as separate real and imaginary parts (for SIMD)
  xr::Vector{Float64}; xi::Vector{Float64}
  wr::Vector{Float64}; wi::Vector{Float64}
  ar::Vector{Float64}; ai::Vector{Float64}      # Hξ
  br::Vector{Float64}; bi::Vector{Float64}      # Hξ′
  cr::Vector{Float64}; ci::Vector{Float64}      # Hη
  dr::Vector{Float64}; di::Vector{Float64}      # Hη′
  γ̂::Vector{ComplexF64}                         # Fourier coefficients of γ, by fftfreq (values on the rim)
  ks::Vector{Int}
  hnear²::Float64                               # within this squared distance of a node, a point counts as inside
  z₀::ComplexF64                                # F(0)
  k::Float64                                    # sup |∂̄F/∂F| over the disk
end

function WinslowMap(T, z₀)
  # conj(∂̄ζ)/∂ζ is holomorphic in Ω, so sup |∂̄F/∂F| = sup |∂̄ζ/∂ζ| is attained on the boundary
  k = maximum(abs(conj(T.Hξ′[j]) + im * conj(T.Hη′[j])) / abs(T.Hξ′[j] + im * T.Hη′[j]) for j in eachindex(T.γ))
  N = length(T.γ)
  ri(u) = (real(u), imag(u))
  return WinslowMap(ri(T.γ)..., ri(T.γ′h)..., ri(T.Hξ)..., ri(T.Hξ′)..., ri(T.Hη)..., ri(T.Hη′)...,
                    fft(T.γ) ./ N, round.(Int, fftfreq(N, N)), (4maximum(abs, T.γ′h))^2, z₀, k)
end

# The traces Hξ, Hξ′, Hη, Hη′ at z by the barycentric Cauchy formula, and whether z is inside (or within a few nodes'
# spacing of the boundary), in one loop
@inline function _traces(F::WinslowMap, z::ComplexF64)
  zr, zi = reim(z)
  sr = si = Ar = Ai = Br = Bi = Cr = Ci = Dr = Di = 0.0
  m2 = Inf
  (; xr, xi, wr, wi, ar, ai, br, bi, cr, ci, dr, di) = F
  @inbounds @simd for j in eachindex(xr)
    δr = xr[j] - zr; δi = xi[j] - zi
    d2 = δr * δr + δi * δi
    m2 = min(m2, d2)
    v = 1 / d2
    qr = (wr[j] * δr + wi[j] * δi) * v          # q = γ′h/(γ - z)
    qi = (wi[j] * δr - wr[j] * δi) * v
    sr += qr; si += qi
    Ar += ar[j] * qr - ai[j] * qi; Ai += ar[j] * qi + ai[j] * qr
    Br += br[j] * qr - bi[j] * qi; Bi += br[j] * qi + bi[j] * qr
    Cr += cr[j] * qr - ci[j] * qi; Ci += cr[j] * qi + ci[j] * qr
    Dr += dr[j] * qr - di[j] * qi; Di += dr[j] * qi + di[j] * qr
  end
  if !isfinite(sr)                               # z is a boundary node
    j = argmin(i -> abs2(complex(xr[i], xi[i]) - z), eachindex(xr))
    Hξ, Hξ′, Hη, Hη′ = complex(ar[j], ai[j]), complex(br[j], bi[j]), complex(cr[j], ci[j]), complex(dr[j], di[j])
    inside = true
  else
    s = complex(sr, si)
    # Σ γ′h/(γ - z) = 2πi inside and 0 outside, except within a few h of the boundary
    inside = abs(s - 2π * im) < π || m2 < F.hnear²
    Hξ, Hξ′, Hη, Hη′ = complex(Ar, Ai) / s, complex(Br, Bi) / s, complex(Cr, Ci) / s, complex(Dr, Di) / s
  end
  return Hξ, Hξ′, Hη, Hη′, inside
end

# ζ(z), ∂ζ, ∂̄ζ, and whether z is inside
@inline function _inverse(F::WinslowMap, z::ComplexF64)
  Hξ, Hξ′, Hη, Hη′, inside = _traces(F, z)
  return real(Hξ) + im * real(Hη), (Hξ′ + im * Hη′) / 2, (conj(Hξ′) + im * conj(Hη′)) / 2, inside
end

# z = F(w) by Newton's method from z, or from zsafe if z is outside. The steps are halved until the residual decreases,
# so that they do not leave the domain (where ζ(z) is meaningless). Returns z, ∂F, ∂̄F, converged
@inline function _newton(F::WinslowMap, w, z, zsafe; rtol=1e-12, maxit=60)
  ζ, a, b, inside = _inverse(F, z); n = 1
  if !inside
    z = zsafe
    ζ, a, b, _ = _inverse(F, z); n += 1
  end
  r = w - ζ
  while abs(r) > rtol && n < maxit
    δ = (conj(a) * r - b * conj(r)) / (abs2(a) - abs2(b))
    moved = false
    for _ = 1 : 40
      zn = z + δ
      ζn, an, bn, inside = _inverse(F, zn); n += 1
      if inside && abs(w - ζn) < abs(r)
        z, a, b, r, moved = zn, an, bn, w - ζn, true
        break
      end
      abs(δ) < 1e-15 * max(1, abs(z)) && break
      δ /= 2
    end
    moved || break                               # no further decrease: at rounding, or stuck
  end
  J = abs2(a) - abs2(b)
  A, B = conj(a) / J, -b / J
  return z + A * r + B * conj(r), A, B, abs(r) <= 1e-9
end

# The same, by continuation in w from the known point (w₀, z₀) if Newton's method fails from the guess z
function _solve(F::WinslowMap, w, z, w₀, z₀; rtol=1e-12, depth=0)
  z₁, A, B, ok = _newton(F, w, z, z₀; rtol)
  (ok || depth > 30) && return z₁, A, B, ok
  wm = (w + w₀) / 2
  zm, _, _, ok = _solve(F, wm, z₀, w₀, z₀; rtol, depth=depth + 1)
  ok || return zm, A, B, false
  return _solve(F, w, zm, wm, zm; rtol, depth=depth + 1)
end

_winslow_fail(w) = throw(ArgumentError("winslowmap: Newton's method did not converge at ζ = $w"))

# F, ∂F, ∂̄F at a point w of the closed disk: marching out along its ray, or on the rim from the samples
function _at(F::WinslowMap, w)
  w = ComplexF64(w)
  r = abs(w)
  r <= 1 + 1e-10 || throw(ArgumentError("the Winslow map is defined on the closed disk, not at ζ = $w"))
  if r >= 1 - 1e-13
    t = angle(w)
    z = sum(F.γ̂[j] * cis(F.ks[j] * t) for j in eachindex(F.ks))
    _, a, b, _ = _inverse(F, z)
    J = abs2(a) - abs2(b)
    return z, conj(a) / J, -b / J
  end
  z, A, B, ok = _solve(F, 0.0im, F.z₀, 0.0im, F.z₀)
  n = ceil(Int, 8r)
  for i = 1 : n
    w₀, w₁ = w * ((i - 1) / n), w * (i / n)
    Δ = w₁ - w₀
    z, A, B, ok = _solve(F, w₁, z + A * Δ + B * conj(Δ), w₀, z; rtol=i == n ? 1e-13 : 1e-9)
    ok || _winslow_fail(w)
  end
  return z, A, B
end

function _at(F::WinslowMap, x::AbstractArray)
  z, A, B = similar(x, ComplexF64), similar(x, ComplexF64), similar(x, ComplexF64)
  Threads.@threads for i in eachindex(x)
    z[i], A[i], B[i] = _at(F, x[i])
  end
  return z, A, B
end

(F::WinslowMap)(x::Union{Number, AbstractArray}) = _at(F, x)[1]
∂(F::WinslowMap, x::Number) = _at(F, x)[2]
∂̄(F::WinslowMap, x::Number) = _at(F, x)[3]

# ∂F and ∂̄F at the points x
_derivatives(F::WinslowMap, x) = _at(F, x)[2 : 3]

# ---- Divided differences --------------------------------------------------------------------------------
# Mean-value Wirtinger divided differences, P = ∫₀¹ ∂F(ζ_q + t(ζ_p - ζ_q)) dt and likewise Q with ∂̄F, by a Gauss rule
# along the segment. The points are found in order from ζ_q, each from the extrapolation of the previous ones. The
# identity F(ζ_p) - F(ζ_q) = P Δζ + Q conj(Δζ) holds for the exact mean values, so its residual measures the error: the
# rule is raised until it is small, starting from the one accepted for the previous pair.
const _WINSLOW_NG = (8, 12, 16, 24, 32, 48, 64)
_winslow_rules() = [vec.(legpts(ng, [0.0, 1.0])) for ng in _WINSLOW_NG]

# P, Q for one segment, from (w₀, z₀, A₀, B₀) to (w₁, z₁) (w, F, ∂F, ∂̄F at the ends): also the index of the rule to
# start from for the next segment and the relative residual
function _mean_values(F::WinslowMap, w₀, z₀, A₀, B₀, w₁, z₁, rules, level; tol=1e-9)
  Δ = w₁ - w₀
  iszero(Δ) && return A₀, B₀, level, 0.0
  while true
    tg, wg = rules[level]
    P = Q = zero(ComplexF64)
    scale = 0.0
    t, z, d = 0.0, z₀, A₀ * Δ + B₀ * conj(Δ)     # the previous point on the segment: t, z, dz/dt
    tₗ, zₗ = NaN, z₀                              # and the one before
    for g in eachindex(tg)
      h = tg[g] - t
      guess = z + d * h
      isnan(tₗ) || (guess += (zₗ - z - d * (tₗ - t)) / (tₗ - t)^2 * h^2)
      zn, A, B, ok = _solve(F, w₀ + tg[g] * Δ, guess, w₀ + t * Δ, z)
      ok || _winslow_fail(w₀ + tg[g] * Δ)
      P += wg[g] * A; Q += wg[g] * B; scale += wg[g] * abs(A)
      tₗ, zₗ = t, z
      t, z, d = tg[g], zn, A * Δ + B * conj(Δ)
    end
    res = abs(z₁ - z₀ - P * Δ - Q * conj(Δ)) / (scale * max(abs(Δ), 0.05))
    if res < tol || level == length(rules)
      return P, Q, (res < 1e-2 * tol ? max(level - 1, 1) : level), res
    end
    level += 1
  end
end

# P[p, q], Q[p, q] of all the pairs of points ζ (symmetric in p, q), with Z, A, B = F, ∂F, ∂̄F there
function _mean_value_tables(F::WinslowMap, ζ, (Z, A, B)=_at(F, ζ))
  N = length(ζ)
  P = Matrix{ComplexF64}(undef, N, N)
  Q = Matrix{ComplexF64}(undef, N, N)
  rules = _winslow_rules()
  res = zeros(N)
  Threads.@threads :dynamic for s = 1 : cld(N, 2)
    for q in unique((s, N + 1 - s))              # a long column with a short one
      P[q, q], Q[q, q] = A[q], B[q]
      level = 1
      for p = q + 1 : N
        Pv, Qv, level, e = _mean_values(F, ζ[q], Z[q], A[q], B[q], ζ[p], Z[p], rules, level)
        P[p, q] = P[q, p] = Pv
        Q[p, q] = Q[q, p] = Qv
        res[q] = max(res[q], e)
      end
    end
  end
  maximum(res) < 1e-7 || @warn "winslowmap: the divided differences are accurate to $(maximum(res)) only"
  return P, Q
end

# The mean values have |μ| = |Q/P| < 1 near the diagonal, where μ → ∂̄F/∂F and |∂̄F/∂F| ≤ k < 1, but not always for
# distant pairs: ∂F may turn along the segment and cancel in P. The split is not unique: for any a, P + a conj(Δζ) and
# Q - aΔζ satisfy the same identity. With a = τQ/Δζ, μ ↦ (1 - τ)μ/(1 + τμe^{-2iϕ}), e^{-2iϕ} = conj(Δζ)/Δζ: for τ = 1 it is
# 0, and P the conformal divided difference ΔF/Δζ (never 0, F is one-to-one); and |μ| < 1 does not increase for any τ
# in [0, 1]. τ is a smooth step in |μ| from 0 at m₀ > k to 1 at m₁ < 1, so that it is 0 about the diagonal and only the
# pairs of large |μ| change, to |μ| < m₁.
function _cut_split(P, Q, Δ, (m₀, m₁))
  isfinite(m₀) || return P, Q
  v(m) = m^2 / (1 + m^2)
  x = (abs2(Q) / (abs2(P) + abs2(Q)) - v(m₀)) / (v(m₁) - v(m₀))
  x <= 0 && return P, Q
  τ = x >= 1 ? 1.0 : 1 / (1 + exp(1 / x - 1 / (1 - x)))
  return P + τ * Q * conj(Δ) / Δ, (1 - τ) * Q
end

# The cutoff (m₀, m₁) for the pairs P, Q: none if |μ| ≤ m₁ for all of them
function _cutoff(F::WinslowMap, P, Q)
  m₀, m₁ = F.k + (1 - F.k) / 20, 1 - (1 - F.k) / 8
  return all(abs(Q[i]) <= m₁ * abs(P[i]) for i in eachindex(P, Q)) ? (Inf, Inf) : (m₀, m₁)
end

# P, Q looked up in the tables (for MappedKernels), and the cutoff that was applied to them
struct _TabulatedDD
  P::Matrix{ComplexF64}
  Q::Matrix{ComplexF64}
  cut::Tuple{Float64, Float64}
end
_TabulatedDD(P, Q) = _TabulatedDD(P, Q, (Inf, Inf))
_divdiff(T::_TabulatedDD, p, q, ζ, η, mws) = (T.P[p, q], T.Q[p, q])
_map_workspace(::_TabulatedDD) = nothing

# ---- Divided differences from the inverse map ----------------------------------------------------------------
# The inverse map is harmonic, ζ(z) = h(z) + conj(g(z)) with h = (Hξ + iHη)/2 and g = (Hξ - iHη)/2 holomorphic in Ω. Its
# holomorphic divided differences A = Δh/Δz, C = conj(Δg/Δz) give Δζ = A Δz + C conj(Δz) exactly, and inverting,
#   Δz = P Δζ + Q conj(Δζ),   P = conj(A)/(|A|² - |C|²),   Q = -C/(|A|² - |C|²),
# which on the diagonal (A = ∂ζ, C = ∂̄ζ) are ∂F and ∂̄F. P and Q are smooth (real-analytic) in both points and cost O(1)
# per pair from h, g at the grid points, where the mean values cost a Newton solve per Gauss point. Since ζ is a
# univalent harmonic map onto a convex domain, h - e^{iφ}g is univalent for every φ (the shear theorem of Clunie and
# Sheil-Small), so |Δg| < |Δh| and |μ| = |Q/P| = |C|/|A| < 1 for every pair; the cutoff of `_cut_split` is kept as a guard.
struct _InverseDD
  z::Vector{ComplexF64}
  h::Vector{ComplexF64}
  g::Vector{ComplexF64}
  a::Vector{ComplexF64}                          # ∂ζ = h′ and ∂̄ζ = conj(g′) at z
  c::Vector{ComplexF64}
  cut::Tuple{Float64, Float64}
  smax::Float64                                  # max |Q/P|² over the pairs without a cut (NaN with one)
end

@inline function _inverse_pq(T::_InverseDD, p, q)
  if p == q
    A, C = T.a[p], T.c[p]
  else
    # the quotients by multiplication (the points are distinct and of moderate size, so the scaling of the complex
    # division is not needed)
    Δ = T.z[p] - T.z[q]
    v = conj(Δ) / abs2(Δ)
    A, C = (T.h[p] - T.h[q]) * v, conj((T.g[p] - T.g[q]) * v)
  end
  d = 1 / (abs2(A) - abs2(C))
  return conj(A) * d, -C * d
end

@inline function _divdiff(T::_InverseDD, p, q, ζ, η, mws)
  P, Q = _inverse_pq(T, p, q)
  (p == q || !isfinite(T.cut[1])) && return P, Q
  return _cut_split(P, Q, ζ - η, T.cut)
end
_map_workspace(::_InverseDD) = nothing

# h, g, ∂ζ, ∂̄ζ at the points z = F(ζ) of the grid, and the cutoff (none unless some |μ| > m₁, see `_cutoff`)
function _InverseDD(F::WinslowMap, z::AbstractVector)
  z = ComplexF64.(z)
  h, g, a, c = (similar(z) for _ = 1 : 4)
  Threads.@threads for i in eachindex(z)
    Hξ, Hξ′, Hη, Hη′, _ = _traces(F, z[i])
    h[i], g[i] = (Hξ + im * Hη) / 2, (Hξ - im * Hη) / 2
    a[i], c[i] = (Hξ′ + im * Hη′) / 2, (conj(Hξ′) + im * conj(Hη′)) / 2
  end
  T = _InverseDD(z, h, g, a, c, (Inf, Inf), NaN)
  m₀, m₁ = F.k + (1 - F.k) / 20, 1 - (1 - F.k) / 8
  N = length(z)
  # A cut if some |Q| > m₁|P|; without one, max |μ|² = max |Q/P|² is kept for `MappedKernels`. As Q/P = -C/conj(A)
  # (`_inverse_pq`), |Q/P|² = |g(p) - g(q)|²/|h(p) - h(q)|² for p ≠ q, and |c|²/|a|² for p = q: the scan is over real
  # arrays (SIMD), and stops at the first column q with a cut
  hr, hi, gr, gi = real.(h), imag.(h), real.(g), imag.(g)
  big = Threads.Atomic{Bool}(false)
  smax = zeros(N)
  Threads.@threads for q = 1 : N
    big[] && continue
    hqr, hqi, gqr, gqi = hr[q], hi[q], gr[q], gi[q]
    r = 0.0
    @inbounds @simd for p = 1 : N
      dhr, dhi, dgr, dgi = hr[p] - hqr, hi[p] - hqi, gr[p] - gqr, gi[p] - gqi
      x = (dgr * dgr + dgi * dgi) / (dhr * dhr + dhi * dhi)
      r = ifelse(p != q && x > r, x, r)
    end
    smax[q] = r = max(r, abs2(c[q]) / abs2(a[q]))
    r > m₁^2 && (big[] = true)
  end
  return big[] ? _InverseDD(z, h, g, a, c, (m₀, m₁), NaN) : _InverseDD(z, h, g, a, c, (Inf, Inf), maximum(smax))
end

function _TabulatedDD(F::WinslowMap, ζ, ZAB)
  P, Q = _mean_value_tables(F, ζ, ZAB)
  cut = _cutoff(F, P, Q)
  if isfinite(cut[1])
    for q in eachindex(ζ), p in eachindex(ζ)
      p == q || ((P[p, q], Q[p, q]) = _cut_split(P[p, q], Q[p, q], ζ[p] - ζ[q], cut))
    end
  end
  return _TabulatedDD(P, Q, cut)
end

"""
    winslowmap(γ; tol=1e-8) -> F::WinslowMap

The Winslow map of the disk onto the inside of the closed curve `γ` (samples at equispaced parameter values,
counterclockwise, or a function of ``t``: see `boundary_samples`): the map ``F`` with ``F(e^{it}) = γ(t)`` whose inverse is harmonic. It is one-to-one for any smooth
simply connected domain. The boundary is upsampled until the boundary values of the derivative of the inverse map
change by less than `tol` (relative) when the number of nodes is doubled.
"""
function winslowmap(γ; tol=1e-8)

  γ = boundary_samples(γ)
  N = length(γ)

  α, T, err = 1, _winslow_traces(γ, 1), Inf
  while 2α * N <= max(4096, 2N)
    T₂ = _winslow_traces(γ, 2α)
    err = max(maximum(abs.(T₂.Hξ′[1 : 2 : end] .- T.Hξ′)), maximum(abs.(T₂.Hη′[1 : 2 : end] .- T.Hη′))) /
          max(maximum(abs, T₂.Hξ′), maximum(abs, T₂.Hη′))
    err < tol && break
    α, T = 2α, T₂
  end
  err < tol || @warn "winslowmap: the boundary is resolved to $err only (tol = $tol)"

  # The Jacobian of the inverse map must be positive up to the boundary
  Jmin = minimum(abs2(T.Hξ′[j] + im * T.Hη′[j]) - abs2(conj(T.Hξ′[j]) + im * conj(T.Hη′[j])) for j in eachindex(T.γ)) / 4
  Jmin > 0 || throw(ArgumentError("the Winslow map of γ is not resolved (the Jacobian of its inverse reaches $Jmin)"))

  # F(0), from the centroid of the samples if it is inside, else from the boundary node by marching in along a ray
  F = WinslowMap(T, sum(γ) / N)
  _, _, _, inside = _inverse(F, F.z₀)
  z₀, _, _, ok = inside ? _newton(F, 0.0im, F.z₀, F.z₀; rtol=1e-13) : (F.z₀, 0, 0, false)
  ok || ((z₀, _, _, ok) = _solve(F, 0.0im, T.γ[1], 1.0 + 0.0im, T.γ[1]; rtol=1e-13))
  ok || _winslow_fail(0)
  return WinslowMap(T, z₀)

end
