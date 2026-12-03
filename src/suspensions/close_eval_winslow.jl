using FFTW
using LinearAlgebra: mul!

#=
Close evaluation of the Stokes single layer of a Winslow domain (`domain`) at points off the domain.

The density f = f̃/ω has the even PSH coefficients f̃ on the source domain. Targets are sorted by
g = min_t |x - γ(t)|/|γ′(t)|, the distance to the boundary in units of the boundary parameter, against the azimuthal
spacing h_L = 2π/(2L+1) of a grid of degree L:

- g ≥ c h_M (c = `close_radius`): not corrected.
- g ≥ 3 h_L for L = 64, 128, 256 or 512 (the smallest that is enough): node sum on the grid of degree L.
- closer: the target is x = F(ξ), |ξ| > 1, with F continued off the disk. With the divided differences
  x - F(η) = PΔ + Q Δ̄, Δ = ξ - η, the kernels are Σₖ cₖ(μ) e^{2ikϕ}/|Δ| times smooth factors (μ = Q/P, see
  `MappedKernels`), and the integral of e^{2ikϕ}/|Δ| against each y_ℓ^m/ω is the closed form ψ_ℓ^{m,2k}(ξ) of
  `exterior_map`. The product of cₖ with the density is expanded in the even PSH of a finer disk (`Mq`), as it needs
  more modes than the density where the map is strongly deformed.
- closer, where the continuation is rejected: node sum on the grid of degree 512, with a warning.

The continuation. The inverse map is harmonic, ζ(z) = A(z) + conj(B(z)) with A, B holomorphic, and on the boundary
z = γ(t), A and B are Fourier series in t. They are evaluated at complex t: q = e^{it}, |q| > 1 outside. This continues the
Winslow map itself, so that F is smooth across the rim; F outside follows by Newton's method for ζ = ξ, as inside.
=#

# Continuation of the Winslow map off the disk: the coefficients of qⁿ and q⁻ⁿ (n = 0 … nmax) of γ, A and B
struct _WinslowExtension
  g₊::Vector{ComplexF64}; g₋::Vector{ComplexF64}
  a₊::Vector{ComplexF64}; a₋::Vector{ComplexF64}
  b₊::Vector{ComplexF64}; b₋::Vector{ComplexF64}
  qmax::Float64                  # the series are used for |q| < qmax
end

const _EXT_TOL = 1e-13           # relative size at which the Fourier coefficients are cut off

function _WinslowExtension(F::WinslowMap)
  N = length(F.xr)
  Hξ, Hη = complex.(F.ar, F.ai), complex.(F.cr, F.ci)
  u = (complex.(F.xr, F.xi), (Hξ .+ im .* Hη) ./ 2, (Hξ .- im .* Hη) ./ 2)
  nyq = (N - 1) ÷ 2
  pos(v) = [v[n + 1] for n = 0 : nyq]
  neg(v) = [n == 0 ? zero(ComplexF64) : v[N - n + 1] for n = 0 : nyq]
  c = [(v̂ = fft(v) ./ N; (pos(v̂), neg(v̂))) for v in u]
  scale(p) = max(maximum(abs, p[1]), maximum(abs, p[2]))

  # The size (relative) of the coefficients left out, with the rounding: the tail at the last frequencies if unresolved
  tail = _EXT_TOL
  for p in c
    k = max(1, floor(Int, 0.9nyq)) : nyq
    tail = max(tail, maximum(abs, p[1][k .+ 1]) / scale(p))
  end
  # B = 0 for a circle: the cutoff is relative to the largest of the three series
  S = maximum(scale, c)
  last_(v) = something(findlast(x -> abs(x) > _EXT_TOL * S, v), 1)
  n = maximum(max(last_(p[1]), last_(p[2])) for p in c)
  cut(v) = [abs(x) > _EXT_TOL * S ? x : zero(x) for x in v[1 : n]]
  nmax₊ = maximum(last_(p[1]) for p in c) - 1

  # Neglected terms grow like qⁿ: keep them below 1e-9
  qmax = nmax₊ <= 1 ? Inf : (1e-9 / tail)^(1 / nmax₊)
  return _WinslowExtension(cut(c[1][1]), cut(c[1][2]), cut(c[2][1]), cut(c[2][2]), cut(c[3][1]), cut(c[3][2]), qmax)
end

# γ, A, B and their derivatives in t at q = e^{it}
@inline function _ext_series(E::_WinslowExtension, q)
  q⁻ = 1 / q
  p, m = one(q), one(q)
  g = a = b = g′ = a′ = b′ = zero(q)
  @inbounds for n = 0 : length(E.g₊) - 1
    gp, gm, ap, am, bp, bm = E.g₊[n + 1] * p, E.g₋[n + 1] * m, E.a₊[n + 1] * p, E.a₋[n + 1] * m, E.b₊[n + 1] * p, E.b₋[n + 1] * m
    g += gp + gm; a += ap + am; b += bp + bm
    g′ += n * (gp - gm); a′ += n * (ap - am); b′ += n * (bp - bm)
    p *= q; m *= q⁻
  end
  return g, a, b, im * g′, im * a′, im * b′
end

# F(w), ∂F, ∂̄F for |w| ≥ 1, and whether the continuation is accepted there
function _ext_at(E::_WinslowExtension, w)
  t = complex(angle(w), -log(abs(w)))
  ok = false
  for _ = 1 : 40
    _, a, b, _, a′, b′ = _ext_series(E, cis(t))
    r = w - a - conj(b)
    (ok = abs(r) < 1e-12) && break
    J = abs2(a′) - abs2(b′)
    J > 0 || break
    δ = (conj(a′) * r - conj(b′) * conj(r)) / J
    abs(δ) > 0.2 && (δ *= 0.2 / abs(δ))
    t += δ
    abs(imag(t)) < 1 || break
  end
  z, a, b, z′, a′, b′ = _ext_series(E, cis(t))
  α, β = a′ / z′, conj(b′ / z′)
  J = abs2(α) - abs2(β)
  return z, conj(α) / J, -β / J, ok && J > 0 && abs(cis(t)) < E.qmax
end

# The point ξ with F(ξ) = x, and whether it was found with the continuation accepted there, from the parameter t₀ of a
# boundary point near x
function _ext_preimage(E::_WinslowExtension, x, t₀)
  t = complex(t₀)
  for _ = 1 : 40
    q = cis(t)
    z, a, b, z′, a′, b′ = _ext_series(E, q)
    r = x - z
    if abs(r) < 1e-13 * max(1, abs(x))
      J = abs2(a′) - abs2(b′)
      return a + conj(b), J > 0 && abs(q) < E.qmax && imag(t) < 0
    end
    δ = r / z′
    abs(δ) > 0.1 && (δ *= 0.1 / abs(δ))
    t += δ
    abs(imag(t)) < 1 || break
  end
  return complex(NaN), false
end

# A tensor grid on the disk (degrees Mr, Mm) with the values of the map, and the radial basis of a set of modes
struct _CloseGrid
  Nr::Int
  Nθ::Int
  ζ::Vector{ComplexF64}
  dw::Vector{Float64}            # weights of dη/ω, per ring
  z::Vector{ComplexF64}
  A::Vector{ComplexF64}          # ∂F, ∂̄F and the Jacobian
  B::Vector{ComplexF64}
  J::Vector{Float64}
  Y::Matrix{Float64}             # Y[i, p] = y_p(rᵢ) of the source modes
  nm::Vector{Int}                # and their columns in the FFT
end

_mode_list(Mℓ, Mm) = [(l, m) for m in [0 : Mm; -Mm : -1] for l in abs(m) : Mℓ if iseven(l + m)]
_radial(modes, r) = reduce(hcat, [sqrt(2) .* Plm_norm(l, abs(m), sqrt.(1 .- r .^ 2)) for (l, m) in modes])

function _CloseGrid(F::WinslowMap, Mr, Mm, modes)
  Nr, Nθ = Mr + 1, 2Mm + 1
  r, _, ζ, _, dw, _ = diskpts(Nr, Nθ)
  ζ = vec(ComplexF64.(ζ))
  z, A, B = _at(F, ζ)
  return _CloseGrid(Nr, Nθ, ζ, vec(dw), z, A, B, abs2.(A) .- abs2.(B), _radial(modes, vec(r)), [mod(m, Nθ) + 1 for (_, m) in modes])
end

const _CLOSE_LEVELS = (64, 128, 256, 512)
const _CLOSE_C = 3.0           # relative error of the sums about e^{-2πc}

"""
    WinslowGeometry

What is needed to evaluate the Stokes single layer of a Winslow domain at points near it: the continuation of the map off
the disk, the boundary, and the finer grids of the node sums, which are made when first needed. Kept by the domain
(see `exterior_geometry`).
"""
struct WinslowGeometry
  F::WinslowMap
  E::_WinslowExtension
  modes::Vector{Tuple{Int, Int}}            # the source modes, in the order of idx_even
  Mq::Tuple{Int, Int}                       # degrees of the disk of the products
  γ::Vector{ComplexF64}                     # boundary samples, and |γ′|
  γ′::Vector{Float64}
  R::Float64                                # bounding radius
  cache::Dict{Any, Any}
  lk::ReentrantLock
end

function WinslowGeometry(Ω::Domain)
  F = Ω.f
  E = _WinslowExtension(F)
  CI = CartesianIndices(Ω.shp)
  modes = [(Int(Ω.Lspan[CI[c][1]]), Int(Ω.Mspan[CI[c][2]])) for c in Ω.idx_even]
  t = 2π .* (0 : 2047) ./ 2048
  s = [_ext_series(E, cis(complex(x))) for x in t]
  γ = first.(s)
  return WinslowGeometry(F, E, modes, (max(2Ω.Mℓ, 64), max(2Ω.Mₘ, 64)), γ, abs.(getindex.(s, 4)), maximum(abs, γ),
                         Dict{Any, Any}(), ReentrantLock())
end

_cached(f, G::WinslowGeometry, key) = lock(() -> get!(f, G.cache, key), G.lk)

# The grid of the products: with the radial basis of its own modes, and that of the source modes on it
struct _ProductGrid
  g::_CloseGrid
  modes::Vector{Tuple{Int, Int}}
  pre::Vector{Float64}
  Yₛ::Matrix{Float64}
  nmₛ::Vector{Int}
end

# The grid of degree L of the node sums, and that of the products
_sum_grid(G::WinslowGeometry, L) = _cached(() -> _CloseGrid(G.F, L, L, G.modes), G, L)::_CloseGrid
function _product_grid(G::WinslowGeometry)
  _cached(G, :product) do
    modes = _mode_list(G.Mq...)
    g = _CloseGrid(G.F, G.Mq..., modes)
    Yₛ = _radial(G.modes, vec(abs.(g.ζ[1 : g.Nr])))
    _ProductGrid(g, modes, [sqrt(π) / 4 * (-1)^((l - m) ÷ 2) * _yrim(l, m) for (l, m) in modes], Yₛ, [mod(m, g.Nθ) + 1 for (_, m) in G.modes])
  end::_ProductGrid
end

# The Chebyshev series of the H (see `MappedKernels`) for |μ|² ≤ s, rounded up, so that targets share them
function _H_series(G::WinslowGeometry, s)
  μ = clamp(ceil(sqrt(s) * (1 + 1e-10) / 0.05) * 0.05, 0.05, 0.985)
  μ = max(μ, sqrt(s) * (1 + 1e-10))
  K = min(200, ceil(Int, log(1e-14) / log(μ)) + 2)
  return _cached(() -> (K, μ^2, _harmonic_chebyshev(K + 2, μ^2)), G, (:H, μ))::Tuple{Int, Float64, Matrix{Float64}}
end

# T[[t, Nt + t], :] from the kernel values v = (11, 12, 22) on a grid (weights included): Σ_q v_q y_p(ζ_q)
function _fill_rows!(T, t, v, plan, Nr, Nθ, Y, nm)
  Nt, Ne = size(T, 1) ÷ 2, size(T, 2) ÷ 2
  for (e, w) in enumerate(v)
    plan * w
    @inbounds for p = 1 : Ne
      acc = zero(ComplexF64)
      c = nm[p]
      @simd for i = 1 : Nr
        acc += Y[i, p] * w[i, c]
      end
      if e == 1
        T[t, p] = acc
      elseif e == 2
        T[t, Ne + p] = acc
        T[Nt + t, p] = acc
      else
        T[Nt + t, Ne + p] = acc
      end
    end
  end
end

# Rows of targets by the node sum on a grid
function _sum_rows!(T, ts, xs, g::_CloseGrid)
  plan = plan_bfft!(zeros(ComplexF64, g.Nr, g.Nθ), 2; flags=FFTW.ESTIMATE | FFTW.UNALIGNED)
  Threads.@threads :dynamic for k in eachindex(ts)
    v = ntuple(_ -> Matrix{ComplexF64}(undef, g.Nr, g.Nθ), 3)
    x = xs[ts[k]]
    @inbounds for q in eachindex(g.z)
      i = mod1(q, g.Nr)
      dx, dy = reim(x - g.z[q])
      ρi = 1 / sqrt(dx^2 + dy^2)
      W = g.dw[i] * g.J[q] * ρi / 4π
      v[1][q] = W * (1 + (dx * ρi)^2)
      v[2][q] = W * dx * dy * ρi^2
      v[3][q] = W * (1 + (dy * ρi)^2)
    end
    _fill_rows!(T, ts[k], v, plan, g.Nr, g.Nθ, g.Y, g.nm)
  end
end

# P, Q of the pairs (ξ, η) for the points η of a grid: the mean values of ∂F, ∂̄F along the segment, cut at the rim.
# Also sup |∂̄F/∂F| over the parts outside and at ξ; nothing if the continuation is rejected somewhere
function _exterior_pq(G::WinslowGeometry, ξ, g::_CloseGrid, rules)
  F, E = G.F, G.E
  zξ, aξ, bξ, ok = _ext_at(E, ξ)
  ok || return nothing
  tg, wg = rules[3]                                       # 16 points outside
  P, Q = similar(g.ζ), similar(g.ζ)
  k = max(F.k, abs(bξ / aξ))
  level = 2
  for i in eachindex(g.ζ)
    η = g.ζ[i]
    d = ξ - η
    β = real(conj(d) * η)
    s = (-β + sqrt(β^2 + abs2(d) * (1 - abs2(η)))) / abs2(d)
    rim = η + s * d
    rim /= abs(rim)
    zr, ar, br = _at(F, rim)
    Pi, Qi, level, _ = _mean_values(F, η, g.z[i], g.A[i], g.B[i], rim, zr, rules, max(level, 2); tol=1e-11)
    Po = Qo = zero(ComplexF64)
    for j in eachindex(tg)
      _, a, b, ok = _ext_at(E, rim + tg[j] * (ξ - rim))
      ok || return nothing
      Po += wg[j] * a
      Qo += wg[j] * b
      k = max(k, abs(b / a))
    end
    P[i], Q[i] = s * Pi + (1 - s) * Po, s * Qi + (1 - s) * Qo
  end
  k < 0.95 || return nothing
  m₀, m₁ = k + (1 - k) / 20, 1 - (1 - k) / 8
  if any(abs(Q[i]) > m₁ * abs(P[i]) for i in eachindex(P))
    for i in eachindex(P)
      P[i], Q[i] = _cut_split(P[i], Q[i], ξ - g.ζ[i], (m₀, m₁))
    end
  end
  return P, Q
end

# Rows of one target by the continuation; false if it is rejected
function _exterior_rows!(T, t, ξ, G::WinslowGeometry, plans)
  (; g, modes, pre, Yₛ, nmₛ) = _product_grid(G)
  rules = _winslow_rules()
  PQ = try
    _exterior_pq(G, ξ, g, rules)
  catch e
    e isa ArgumentError || rethrow()                      # Newton's method did not converge on a segment
    nothing
  end
  PQ === nothing && return false
  P, Q = PQ
  Nr, Nθ = g.Nr, g.Nθ
  N = Nr * Nθ
  μ = Q ./ P
  K, smax, cheb = _H_series(G, maximum(abs2, μ))
  K₂ = K + 2
  nH = _nH(K₂)

  H = Matrix{Float64}(undef, nH, N)
  b₁, b₂ = zeros(nH), zeros(nH)
  for q = 1 : N
    _clenshaw!(view(H, :, q), b₁, b₂, cheb, 2abs2(μ[q]) / smax - 1)
  end

  Mq = G.Mq[2]
  kmax = Mq + 2K
  R = exterior_radial_table(G.Mq[1], kmax, abs(ξ))
  ϑ = angle(ξ)
  S0, Sp, Sm = (zeros(ComplexF64, N) for _ = 1 : 3)
  μn = ones(ComplexF64, N)                                # μ^|k|
  μp = zeros(ComplexF64, N)                               # μ^(|k| - 1)
  W = Matrix{ComplexF64}(undef, Nr, Nθ)
  # k = 0, then ±1, ±2, …
  for n = 0 : K
    n > 0 && (copyto!(μp, μn); μn .*= μ)
    for k in (n == 0 ? (0,) : (n, -n))
      # The product weights of e^{2ikϕ}/|Δ| on the grid
      fill!(W, 0)
      @inbounds for (p, (l, m)) in enumerate(modes)
        M = m + 2k
        ψ = pre[p] * _χ(M) * cis(M * ϑ) * R[l + 1, abs(M) + 1]
        c = g.nm[p]
        for i = 1 : Nr
          W[i, c] += ψ * g.Y[i, p] * g.dw[i]
        end
      end
      plans[1] * W
      @inbounds for q = 1 : N
        m, w = μn[q], W[q]
        if k >= 0
          c₀ = conj(m) * H[k + 1, q]
          c₊ = k >= 1 ? conj(μp[q]) * H[K₂ + 1 + k, q] : μ[q] * H[2K₂ + 2, q]
          c₋ = conj(m * μ[q]) * H[2K₂ + 2 + k, q]
        else
          c₀ = m * H[1 - k, q]
          c₊ = m * μ[q] * H[2K₂ + 2 - k, q]
          c₋ = μp[q] * H[K₂ + 1 - k, q]
        end
        S0[q] += c₀ * w
        Sp[q] += c₊ * w
        Sm[q] += c₋ * w
      end
    end
  end

  v = ntuple(_ -> Matrix{ComplexF64}(undef, Nr, Nθ), 3)
  @inbounds for q = 1 : N
    h = g.J[q] / abs(P[q])
    P̂² = P[q]^2 / abs2(P[q])
    s, e, ē = h * S0[q], h * P̂² * Sp[q], h * conj(P̂²) * Sm[q]
    v[1][q] = 1.5s + (e + ē) / 4
    v[2][q] = (e - ē) * (-im / 4)
    v[3][q] = 1.5s - (e + ē) / 4
  end
  _fill_rows!(T, t, v, plans[2], Nr, Nθ, Yₛ, nmₛ)
  return true
end

"""
    exterior_map(G::WinslowGeometry, Ω, x, ws)

Dense map from the even PSH coefficients [f̃ₓ[even]; f̃ᵧ[even]] of f·ω on a Winslow domain to the velocity (ux; uy) at
points `x` near the domain and outside it (body frame, unit viscosity), as for an ellipse. `ws` are the distances and
parameters of `_boundary_distance` at `x`.
"""
function exterior_map(G::WinslowGeometry, Ω, x::AbstractVector, ws)
  Nt, Ne = length(x), length(G.modes)
  T = zeros(ComplexF64, 2Nt, 2Ne)
  h(L) = 2π / (2L + 1)
  level = map(ws) do (g, _)
    k = findfirst(L -> g >= _CLOSE_C * h(L), _CLOSE_LEVELS)
    k === nothing ? 0 : _CLOSE_LEVELS[k]
  end

  # The closest targets, by the continuation
  near = findall(iszero, level)
  if !isempty(near)
    g = _product_grid(G).g
    flags = FFTW.ESTIMATE | FFTW.UNALIGNED
    plans = (plan_fft!(zeros(ComplexF64, g.Nr, g.Nθ), 2; flags), plan_bfft!(zeros(ComplexF64, g.Nr, g.Nθ), 2; flags))
    done = zeros(Bool, length(near))
    Threads.@threads :dynamic for k in eachindex(near)
      t = near[k]
      ξ, ok = _ext_preimage(G.E, x[t], ws[t][2])
      done[k] = ok && abs(ξ) > 1 && _exterior_rows!(T, t, ξ, G, plans)
    end
    for k in findall(.!done)
      level[near[k]] = last(_CLOSE_LEVELS)
    end
    all(done) || @warn "close evaluation: the map of the domain does not continue to some targets too close " *
      "for the finest node sum; their velocities may be inaccurate" maxlog=1
  end

  for L in unique(level)
    L == 0 && continue
    _sum_rows!(T, findall(==(L), level), x, _sum_grid(G, L))
  end
  return T
end

# g = min_t |x - γ(t)|/|γ′(t)|, and the parameter of the boundary sample nearest to x
function _boundary_distance(G::WinslowGeometry, x)
  g², d², jd = Inf, Inf, 1
  @inbounds for j in eachindex(G.γ)
    d = abs2(x - G.γ[j])
    g² = min(g², d / G.γ′[j]^2)
    d < d² && ((d², jd) = (d, j))
  end
  return sqrt(g²), 2π * (jd - 1) / length(G.γ)
end

# Whether x is inside the domain
function _inside(G::WinslowGeometry, x, (g, t₀))
  if g < 0.02                                             # near the boundary: the side of the nearest point
    z, _, _, z′, _, _ = _ext_series(G.E, cis(complex(t₀)))
    t = t₀ + real((x - z) / z′)
    z, _, _, z′, _, _ = _ext_series(G.E, cis(complex(t)))
    return imag((x - z) / z′) >= 0
  end
  s = 0.0
  for j in eachindex(G.γ)
    s += angle((G.γ[j == length(G.γ) ? 1 : j + 1] - x) / (G.γ[j] - x))
  end
  return s > π
end

function close_eval_plan(G::WinslowGeometry, xcm, θcm, Ω; close_radius=CLOSE_RADIUS)
  δ = close_radius * 2π / (2Ω.Mₘ + 1)
  reach = 2G.R + δ * maximum(G.γ′)
  zb = vec(Ω.z)
  plan = CloseEvalPair[]
  for i in eachindex(xcm), j in eachindex(xcm)
    (i == j || abs(xcm[i] - xcm[j]) > reach) && continue
    z = cis(-θcm[j]) .* (xcm[i] .+ cis(θcm[i]) .* zb .- xcm[j])
    ws = Vector{Tuple{Float64, Float64}}(undef, length(z))
    Threads.@threads for k in eachindex(z)
      ws[k] = _boundary_distance(G, z[k])
    end
    any(_inside(G, z[k], ws[k]) for k in eachindex(z) if abs(z[k]) <= G.R) && throw(ArgumentError("bodies $i and $j overlap"))
    tidx = findall(w -> w[1] < δ, ws)
    isempty(tidx) && continue
    push!(plan, CloseEvalPair(i, j, tidx, exterior_map(G, Ω, z[tidx], ws[tidx])))
  end
  return plan
end
