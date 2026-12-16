using LinearAlgebra

# ---- Curved open surfaces ---------------------------------------------------------------------------------------------
# A surface Γ = X(disk) in ℝ³, X smooth and one-to-one up to the rim with DX of rank 2, is discretized through a map
# v : disk → Γ, the Winslow map v = X∘φ⁻¹ with φ the harmonic map of Γ onto the disk (`map = :winslow`, below; its
# inverse is harmonic, as for the planar `winslowmap`), or v = X itself (`map = :direct`). The chord between two points
# is exactly
#   v(ζ) - v(ζ′) = M Δζ,   M = ∫₀¹ Dv(ζ′ + tΔζ) dt   (3×2, smooth in the pair; Δζ as the real 2-vector),
# so |Δx|² = Δζᵀ G Δζ with G = MᵀM symmetric positive definite. With L = √G (symmetric), Δζ ↦ LΔζ is the real-linear
# map Δζ ↦ P Δζ + Q conj(Δζ) with P = (L₁₁ + L₂₂)/2 real and Q = (L₁₁ - L₂₂)/2 + i L₁₂, so |Δx| = |PΔζ + Q conj(Δζ)|
# and the single layer is that of a planar map with these divided differences: `MappedKernels` applies unchanged. The
# area element is J = √det(DvᵀDv) (|∂v|² - |∂̄v|² for a planar v).
#
# Stokes: with w = LΔζ (|w| = |Δx|), the 3×2 matrix U = ML⁻¹ has orthonormal columns (UᵀU = L⁻¹GL⁻¹ = I) and Δx = Uw,
# so the 3D Stokeslet is
#   I/|Δx| + Δx Δxᵀ/|Δx|³ = I/|w| + U (w wᵀ/|w|³) Uᵀ,
# where w wᵀ/|w|³ is the r̂r̂ᵀ/r part of the planar kernel of the map Δζ ↦ PΔζ + Q conj(Δζ), which `MappedKernels`
# already forms (g11 - s, g12, g22 - s). U is smooth in the pair (on the diagonal, the polar factor of Dv: a frame of
# the tangent plane), so each entry of the 3×3 operator is a planar grid operator times smooth factors.

# P, Q from the 3×2 matrix with columns a, b (the symmetric square root of the 2×2 form G)
function _surface_PQ(a, b)
  g11, g12, g22 = dot(a, a), dot(a, b), dot(b, b)
  s = sqrt(g11 * g22 - g12^2)
  t = sqrt(g11 + g22 + 2s)
  L11, L12, L22 = (g11 + s) / t, g12 / t, (g22 + s) / t
  return complex((L11 + L22) / 2), complex((L11 - L22) / 2, L12)
end

_area_element(a, b) = sqrt(max(dot(a, a) * dot(b, b) - dot(a, b)^2, 0.0))

# ---- The Winslow map of the surface: its harmonic inverse ----------------------------------------------------------
# φ : disk → disk solves div(C∇φ) = 0, C = J G⁻¹ (G = DXᵀDX, J = √det G), φ(e^{iσ}) = e^{it(σ)}: φ∘X⁻¹ is harmonic on Γ
# for the Laplace–Beltrami operator. Spectral collocation on a polar grid: radii rᵢ = cos(jπ/N), j = 0 … (N - 1)/2 (the
# Chebyshev points of the doubled diameter, N odd, so r = 0 is not a node; r₁ = 1 is the rim), angles θₖ = 2π(k - 1)/Nθ.
# Index (i, k) ↦ i + (k - 1)Nr.
struct _PolarGrid
  N::Int                      # Chebyshev degree on [-1, 1] (odd)
  Nr::Int
  Nθ::Int
  r::Vector{Float64}
  θ::Vector{Float64}
  Dx::Matrix{Float64}
  Dy::Matrix{Float64}
  bw::Vector{Float64}         # barycentric weights of the N + 1 Chebyshev points
  x::Vector{Float64}          # the N + 1 Chebyshev points
end

function _cheb(N)
  x = cos.(π .* (0 : N) ./ N)
  c = [2; ones(N - 1); 2] .* (-1) .^ (0 : N)
  X = repeat(x, 1, N + 1)
  dX = X .- X'
  D = (c * (1 ./ c)') ./ (dX + I)
  D .-= Diagonal(vec(sum(D, dims=2)))
  return D, x
end

function _fourier_diff(n)
  h = 2π / n
  D = zeros(n, n)
  for j = 1 : n, k = 1 : n
    j == k && continue
    D[j, k] = 0.5 * (-1)^(j - k) * cot((j - k) * h / 2)
  end
  return D
end

function _PolarGrid(N::Int, Nθ::Int)
  isodd(N) || throw(ArgumentError("N must be odd"))
  iseven(Nθ) || throw(ArgumentError("Nθ must be even"))
  Dc, x = _cheb(N)
  Nr = (N + 1) ÷ 2
  r = x[1 : Nr]
  θ = 2π .* (0 : Nθ - 1) ./ Nθ
  Nt = Nr * Nθ
  idx(i, k) = i + (mod1(k, Nθ) - 1) * Nr
  Dr = zeros(Nt, Nt)
  for k = 1 : Nθ, i = 1 : Nr
    row = idx(i, k)
    for j = 0 : N
      if j < Nr
        Dr[row, idx(j + 1, k)] += Dc[i, j + 1]
      else                    # x_j = -r_{N-j}: the point at θ + π
        Dr[row, idx(N - j + 1, k + Nθ ÷ 2)] += Dc[i, j + 1]
      end
    end
  end
  Dθ = kron(_fourier_diff(Nθ), Matrix(I, Nr, Nr))
  c, s = repeat(cos.(θ)', Nr)[:], repeat(sin.(θ)', Nr)[:]
  rr = repeat(r, Nθ)
  Dx = Diagonal(c) * Dr - Diagonal(s ./ rr) * Dθ
  Dy = Diagonal(s) * Dr + Diagonal(c ./ rr) * Dθ
  bw = [0.5; ones(N - 1); 0.5] .* (-1) .^ (0 : N)
  return _PolarGrid(N, Nr, Nθ, r, θ, Dx, Dy, bw, x)
end

# Orthonormal basis of the grid fields without the Nyquist mode cos(Nθ θ/2) at each radius
function _no_nyquist_basis(g::_PolarGrid)
  n = g.Nθ
  v = [(-1)^(k - 1) / sqrt(n) for k = 1 : n]                  # the Nyquist mode on the grid
  B = (qr(v).Q * Matrix(1.0I, n, n))[:, 2 : n]                 # its orthogonal complement in ℝⁿ
  return kron(B, Matrix(1.0I, g.Nr, g.Nr))
end

_gridpoints(g::_PolarGrid) = [g.r[i] * cis(g.θ[k]) for k = 1 : g.Nθ for i = 1 : g.Nr]

# Interpolation weights W (Nr × Nθ, complex) with f(z) = Σ W .* fft(F, 2) for F the grid values as Nr × Nθ
function _interp_weights(g::_PolarGrid, z)
  ρ, θ = abs(z), angle(z)
  n = g.Nθ
  ms = [m <= n ÷ 2 ? m : m - n for m = 0 : n - 1]
  function trig(t)
    e = [cis(ms[k] * t) / n for k = 1 : n]
    e[n ÷ 2 + 1] = cos(n ÷ 2 * t) / n
    e
  end
  e₊, e₋ = trig(θ), trig(θ + π)
  # barycentric weights in x = ρ over the N + 1 Chebyshev points
  d = ρ .- g.x
  j0 = findfirst(t -> abs(t) < 1e-15, d)
  b = j0 === nothing ? g.bw ./ d : (v = zeros(g.N + 1); v[j0] = 1; v)
  b ./= sum(b)
  W = zeros(ComplexF64, g.Nr, n)
  for j = 0 : g.N
    if j < g.Nr
      W[j + 1, :] .+= b[j + 1] .* e₊
    else
      W[g.N - j + 1, :] .+= b[j + 1] .* e₋
    end
  end
  return W
end

_interp(W, F̂) = sum(W .* F̂)
_fft2(g::_PolarGrid, v) = fft(reshape(v, g.Nr, g.Nθ), 2)

# The harmonic map φ of the surface X(r), r in the unit disk, onto the unit disk, with the boundary values e^{it(σ)}:
# its values and gradient on the polar grid, and the Fourier coefficients of those per radius for interpolation
function _surface_harmonic_map(X, DX; N=47, Nθ=48, t=identity)
  g = _PolarGrid(N, Nθ)
  zs = _gridpoints(g)
  Nt = length(zs)
  C11, C12, C22 = zeros(Nt), zeros(Nt), zeros(Nt)
  for (n, z) in enumerate(zs)
    a, b = DX(z)
    g11, g12, g22 = dot(a, a), dot(a, b), dot(b, b)
    J = sqrt(g11 * g22 - g12^2)
    J > 0 || throw(ArgumentError("surface: DX has rank < 2 at r = $z"))
    C11[n], C12[n], C22[n] = g22 / J, -g12 / J, g11 / J
  end
  Dx, Dy = g.Dx, g.Dy
  L = Dx * (Diagonal(C11) * Dx + Diagonal(C12) * Dy) + Dy * (Diagonal(C12) * Dx + Diagonal(C22) * Dy)
  bnd = [1 + (k - 1) * g.Nr for k = 1 : g.Nθ]        # rim nodes (i = 1)

  # Nested first derivatives annihilate the Nyquist mode in θ, so the unknowns are restricted to fields without it
  # (φ = V c) and the collocation equations are solved in the least-squares sense
  V = _no_nyquist_basis(g)
  A = L
  A[bnd, :] .= 0
  for n in bnd; A[n, n] = 1; end
  rhs = zeros(ComplexF64, Nt)
  rhs[bnd] .= cis.(t.(g.θ))
  φ = V * ((A * V) \ rhs)
  ∂φ = (Dx * φ, Dy * φ)

  minjac = minimum(imag.(conj.(∂φ[1]) .* ∂φ[2]))
  minjac > 0 || throw(ArgumentError("surface: the harmonic map is not resolved (its Jacobian reaches $minjac): " *
                                    "raise N and Nθ"))
  return (; grid=g, z=zs, φ, ∂φ, F̂=(_fft2(g, φ), _fft2(g, ∂φ[1]), _fft2(g, ∂φ[2])), X, DX)
end

# φ⁻¹(ζ) by Newton, from the nearest grid value
function _invert(H, ζ; tol=1e-14, maxit=50)
  g = H.grid
  F̂φ, F̂x, F̂y = H.F̂
  z = H.z[argmin(abs.(H.φ .- ζ))]
  for _ = 1 : maxit
    W = _interp_weights(g, z)
    f = _interp(W, F̂φ) - ζ
    fx, fy = _interp(W, F̂x), _interp(W, F̂y)
    δ = [real(fx) real(fy); imag(fx) imag(fy)] \ [real(f), imag(f)]
    z -= complex(δ[1], δ[2])
    abs(z) > 1.05 && (z *= 1.05 / abs(z))       # the interpolant extends smoothly a little past the rim
    norm(δ) < tol && return z
  end
  @warn "surface: Newton's method for the inverse of the harmonic map did not converge at ζ = $ζ"
  return z
end

# Dv = (∂ξv, ∂ηv) of v = X∘φ⁻¹ (six real fields) on a polar grid in ζ, as half-spectrum Fourier coefficients per radius
# (doubled for 0 < m < Nθ/2), for `_jacobian!`
struct _PhiInterp
  g::_PolarGrid
  C::Array{ComplexF64, 3}     # C[i, m + 1, f]
end

function _phi_interpolant(H; N=H.grid.N, Nθ=H.grid.Nθ)
  g = H.grid
  g2 = _PolarGrid(N, Nθ)
  zs = _gridpoints(g2)
  vals = zeros(length(zs), 6)
  Threads.@threads for n in eachindex(zs)
    r = _invert(H, zs[n])
    W = _interp_weights(g, r)
    φx, φy = _interp(W, H.F̂[2]), _interp(W, H.F̂[3])
    Ai = inv([real(φx) real(φy); imag(φx) imag(φy)])          # D(φ⁻¹) = (Dφ)⁻¹
    a, b = H.DX(r)
    vals[n, 1 : 3] .= a .* Ai[1, 1] .+ b .* Ai[2, 1]
    vals[n, 4 : 6] .= a .* Ai[1, 2] .+ b .* Ai[2, 2]
  end
  n2 = Nθ ÷ 2
  C = zeros(ComplexF64, g2.Nr, n2 + 1, 6)
  for f = 1 : 6
    c = fft(reshape(vals[:, f], g2.Nr, Nθ), 2) ./ Nθ
    C[:, :, f] .= c[:, 1 : n2 + 1]
    C[:, 2 : n2, f] .*= 2
  end
  return _PhiInterp(g2, C)
end

# The Jacobian Dv at ζ into out[1:6] (∂ξv, then ∂ηv), with a workspace from `_jacobian_workspace`: from the
# interpolant of the Winslow map, or from DX for the direct map
_jacobian_workspace(Φ::_PhiInterp) = (zeros(Φ.g.N + 1), zeros(ComplexF64, Φ.g.Nθ ÷ 2 + 1))

function _jacobian!(out, Φ::_PhiInterp, ζ, (b, e))
  g, C = Φ.g, Φ.C
  ρ, θ = abs(ζ), angle(ζ)
  N, Nr = g.N, g.Nr
  hit = 0
  @inbounds for j = 1 : N + 1
    d = ρ - g.x[j]
    abs(d) < 1e-15 && (hit = j)
    b[j] = g.bw[j] / d
  end
  if hit > 0
    b .= 0; b[hit] = 1
  end
  b ./= sum(b)
  n2 = length(e) - 1
  @inbounds for m = 0 : n2
    e[m + 1] = cis(m * θ)
  end
  @inbounds for f = 1 : 6
    acc = zero(ComplexF64)
    for m = 0 : n2
      sgn = iseven(m) ? 1.0 : -1.0
      s = zero(ComplexF64)
      for i = 1 : Nr
        s += (b[i] + sgn * b[N + 2 - i]) * C[i, m + 1, f]
      end
      acc += e[m + 1] * s
    end
    out[f] = real(acc)
  end
  return out
end

struct _DirectJacobian{F}
  DX::F
end
_jacobian_workspace(::_DirectJacobian) = nothing
function _jacobian!(out, D::_DirectJacobian, ζ, ws)
  a, b = D.DX(ζ)
  out[1 : 3] .= a
  out[4 : 6] .= b
  return out
end

# ---- The mean-value split ---------------------------------------------------------------------------------------------
const _SURFACE_RULES = (8, 12, 16, 24, 32, 48)

# Mean-value tables P, Q (via `_surface_PQ`) over the pairs of points ζ, x = v(ζ), with the Gauss rule on each chord
# raised until the residual of Δx = MΔζ is below tol (relative to |M| and to a length that is not small, as Δx carries
# the rounding errors of the points). With `frames`, also the orthonormal frames U[:, :, p, q] = ML⁻¹. Returns P, Q, the
# largest residual, U (or nothing) and the cutoff applied
function _mean_value_tables(Dv, ζ, x; tol=1e-11, frames=false, cut=:auto)
  Np = length(ζ)
  rules = [vec.(legpts(n, [0.0, 1.0])) for n in _SURFACE_RULES]
  P = Matrix{ComplexF64}(undef, Np, Np)
  Q = Matrix{ComplexF64}(undef, Np, Np)
  res = zeros(Np)
  U = frames ? Array{Float64, 4}(undef, 3, 2, Np, Np) : nothing
  # Column q from q to Np: pair the columns q and Np + 1 - q to balance the work
  Threads.@threads :dynamic for s = 1 : cld(Np, 2)
    ws, out = _jacobian_workspace(Dv), zeros(6)
    a₁, b₁ = zeros(3), zeros(3)
    for q in unique((s, Np + 1 - s))
      _jacobian!(out, Dv, ζ[q], ws)
      P[q, q], Q[q, q] = _surface_PQ(out[1 : 3], out[4 : 6])
      frames && _surface_frame!(U, q, q, out[1 : 3], out[4 : 6], P[q, q], Q[q, q])
      level = 1
      for p = q + 1 : Np
        Δ = ζ[p] - ζ[q]
        Δx = x[p] .- x[q]
        while true
          tg, wg = rules[level]
          a₁ .= 0; b₁ .= 0
          for k in eachindex(tg)
            _jacobian!(out, Dv, ζ[q] + tg[k] * Δ, ws)
            @views a₁ .+= wg[k] .* out[1 : 3]
            @views b₁ .+= wg[k] .* out[4 : 6]
          end
          r = norm(Δx .- a₁ .* real(Δ) .- b₁ .* imag(Δ)) / ((norm(a₁) + norm(b₁)) * max(abs(Δ), 0.05))
          if r < tol || level == length(rules)
            res[q] = max(res[q], r)
            r < 1e-2 * tol && level > 1 && (level -= 1)
            break
          end
          level += 1
        end
        P[p, q], Q[p, q] = _surface_PQ(a₁, b₁)
        P[q, p], Q[q, p] = P[p, q], Q[p, q]
        frames && _surface_frame!(U, p, q, a₁, b₁, P[p, q], Q[p, q])
      end
    end
  end
  # |μ| = |Q/P| < 1 for every pair (= 1 only where M has rank one), but with no uniform bound. The guard of the planar
  # Winslow split (`_cut_split`): with k the largest diagonal |μ| (the pointwise dilatation of v in the metric of the
  # surface), m₀ = k + (1 - k)/20, m₁ = 1 - (1 - k)/8, the pairs with |μ| > m₀ are moved smoothly towards the conformal
  # divided difference, to |μ| < m₁. Applied only if some pair has |μ| > m₁ (`cut = :auto`), or with `cut = (m₀, m₁)`.
  # PΔζ + Q conj(Δζ) is unchanged as a complex number, so the frames U = ML⁻¹ (from the unmodified L) still map it to Δx
  k = maximum(abs(Q[i, i]) / abs(P[i, i]) for i = 1 : Np)
  m₀, m₁ = cut === :auto ? (k + (1 - k) / 20, 1 - (1 - k) / 8) : Float64.(cut)
  if cut !== :auto || any(abs(Q[i]) > m₁ * abs(P[i]) for i in eachindex(P))
    for q = 1 : Np, p = 1 : Np
      p == q && continue
      P[p, q], Q[p, q] = _cut_split(P[p, q], Q[p, q], ζ[p] - ζ[q], (m₀, m₁))
    end
  else
    m₀, m₁ = Inf, Inf
  end
  return P, Q, maximum(res), U, (m₀, m₁)
end

# The orthonormal frame U = ML⁻¹ of the pair (p, q) (and (q, p)), M = [a b], L = [P + Re Q, Im Q; Im Q, P - Re Q]
function _surface_frame!(U, p, q, a, b, P, Q)
  L11, L22, L12 = real(P + Q), real(P - Q), imag(Q)
  d = L11 * L22 - L12^2
  @inbounds for k = 1 : 3
    U[k, 1, p, q] = U[k, 1, q, p] = (a[k] * L22 - b[k] * L12) / d
    U[k, 2, p, q] = U[k, 2, q, p] = (b[k] * L11 - a[k] * L12) / d
  end
end

# ---- The discretization -----------------------------------------------------------------------------------------------
"""
    surface(X, DX, Mℓ, Mₘ; map=:winslow, N=47, Nθ=48, t=identity, operators=:all, cut=:auto, tol)
    surface(X, DX, M; kwargs...)

Discretization of the open surface ``Γ = X(\\mathbb{D})`` in ℝ³, for the Laplace single layer (`𝒮`, `𝒮⁻¹`) and the
free-space Stokes single layer (`𝒮_st`, `𝒮_st⁻¹` with three-component tuples, `stokes_resistance_matrix`).

# Arguments
- `X` : the parametrization, `X(r)` the point of ``Γ`` (three reals) for `r` in the closed unit disk (complex). It must
  be smooth and one-to-one up to the rim, with derivatives of rank 2, but need not be conformal
- `DX` : its derivatives, `DX(r) = (∂X/∂ξ, ∂X/∂η)` at ``r = ξ + iη``
- `Mℓ`, `Mₘ` : maximum radial degree and azimuthal order

# Keywords
- `map` : the map ``v : \\mathbb{D} → Γ`` of the grid. `:winslow` (default) takes the Winslow map of the surface,
  ``v = X ∘ φ^{-1}``, whose inverse is harmonic on ``Γ`` for the Laplace–Beltrami operator (as `domain` does for planar
  domains): ``∇⋅(J G^{-1} ∇φ) = 0`` in the disk (``G = ∇X^T∇X``, ``J = \\sqrt{\\det G}``), ``φ(e^{iσ}) = e^{it(σ)}``.
  The result does not depend on how `X` parametrizes ``Γ``, only on the rim speed `t`. `:direct` takes ``v = X``, and
  is accurate only for parametrizations that are close to conformal
- `N`, `Nθ` : the grid of ``φ``, solved by spectral collocation: Chebyshev degree `N` (odd) on the diameter,
  so ``(N + 1)/2`` radii, and `Nθ` angles
- `t` : the boundary values of ``φ``, ``φ(e^{iσ}) = e^{it(σ)}``, with ``t`` increasing by ``2π``
- `operators` : `:all` builds the Laplace and Stokes operators, `:laplace` the Laplace single layer alone
- `cut` : the guard on the dilatation of the kernel (see below): `:auto`, or the thresholds `(m₀, m₁)` to force it
- `tol` : the accuracy of the mean-value Jacobians (below); `1e-11` for the Winslow map, whose own resolution is about
  that, and `1e-13` for the direct map

The kernel is that of a planar map, ``|v(ζ) - v(ζ′)| = |pΔζ + q\\overline{Δζ}|``, with ``p``, ``q`` from the
mean-value Jacobian ``\\mathbf{M} = ∫_0^1 ∇v(ζ′ + sΔζ)\\, ds`` along the chord, ``v(ζ) - v(ζ′) = \\mathbf{M}Δζ``:
``p = (L_{11} + L_{22})/2``, ``q = (L_{11} - L_{22})/2 + iL_{12}`` for ``\\mathbf{L} = (\\mathbf{M}^T\\mathbf{M})^{1/2}``.
``\\mathbf{M}`` is computed by Gauss–Legendre quadrature on each chord, refined until the residual of
``v(ζ) - v(ζ′) = \\mathbf{M}Δζ`` is small. ``|q/p| < 1`` for every pair; if some pair is close to 1 (or with
`cut = (m₀, m₁)`), the pairs with ``|q/p| > m₀`` are moved smoothly toward the conformal divided difference, as for
`domain`. For Stokes, the Stokeslet is ``I/|w| + \\mathbf{U}(ww^T/|w|^3)\\mathbf{U}^T`` with
``w = \\mathbf{L}Δζ`` and the frame ``\\mathbf{U} = \\mathbf{M}\\mathbf{L}^{-1}``.

# Returns
- a `Domain`. `Ω.z` holds the points of ``Γ`` as 3-vectors, `Ω.dz` the area weights; `Ω.f` is the map ``v`` and
  `Ω.df` its derivatives ``ζ ↦ (∂_ξ v, ∂_η v)``. With `operators = :all`, `Ω.K̂_G` is the ``3n × 3n`` Stokeslet on the
  stacked coefficients of the three components (``n`` even modes).

Functions on the surface are sampled at `Ω.z`, and densities have the ``1/w`` edge singularity, as on planar domains.
Evaluation off the surface, close evaluation and the hypersingular operator are not available.

!!! warning "Experimental"
    Curved surfaces are experimental: their accuracy and interface may change. The operators are dense, and the
    mean-value tables take most of the time (seconds at `M = 24`).
"""
function surface(X, DX, Mℓ::Int, Mₘ::Int; map::Symbol=:winslow, N::Int=47, Nθ::Int=48, t=identity,
                 operators::Symbol=:all, cut=:auto, tol::Real=(map === :direct ? 1e-13 : 1e-11))
  operators ∈ (:all, :laplace) || throw(ArgumentError("operators must be :all or :laplace, not :$operators"))
  map ∈ (:winslow, :direct) || throw(ArgumentError("map must be :winslow or :direct, not :$map"))
  stokes = operators === :all
  D = disk(Mℓ, Mₘ)
  ζ = vec(D.ζ)
  Np = length(ζ)

  # The points x = v(ζ), the area element J = dA_Γ/dA_ζ, and the Jacobian Dv for the mean values
  x = Vector{Vector{Float64}}(undef, Np)
  J = zeros(Np)
  if map === :winslow
    H = _surface_harmonic_map(X, DX; N, Nθ, t)
    Threads.@threads for n = 1 : Np
      r = _invert(H, ζ[n])
      W = _interp_weights(H.grid, r)
      φx, φy = _interp(W, H.F̂[2]), _interp(W, H.F̂[3])
      a, b = DX(r)
      J[n] = _area_element(a, b) / imag(conj(φx) * φy)
      x[n] = collect(Float64, X(r))
    end
    Dv = _phi_interpolant(H)
    v = ζ -> collect(Float64, X(_invert(H, ζ)))
    dv = ζ -> (out = _jacobian!(zeros(6), Dv, ζ, _jacobian_workspace(Dv)); (out[1 : 3], out[4 : 6]))
  else
    Threads.@threads for n = 1 : Np
      J[n] = _area_element(DX(ζ[n])...)
      x[n] = collect(Float64, X(ζ[n]))
    end
    Dv = _DirectJacobian(DX)
    v, dv = X, DX
  end

  P, Q, res, U, cutoff = _mean_value_tables(Dv, ζ, x; frames=stokes, cut, tol)
  # With the Winslow map, the residual is limited by the resolution of the map (its interpolant against X∘φ⁻¹)
  res < 1e-9 || @warn "surface: the mean-value Jacobians are accurate to $res only" *
                      (map === :winslow ? " (resolve the Winslow map better: raise N and Nθ)" : "")

  even = findall(vec(D.even))
  Y, _ = _psh_factors(D)
  dw = vec(D.dw)
  G = MappedKernels(D, _TabulatedDD(P, Q, cutoff), J, Y, dw, even; name="surface map")
  K̂_S, _, _ = _domain_operators(G, Y, dw, even, Int[]; stokes=false)
  K̂_G = stokes ? _surface_stokeslet(G, U, Y, dw, even) : nothing

  z = reshape(x, size(D.ζ))
  dz = reshape(J, size(D.ζ)) .* D.dζ
  # K_S is formed from G when accessed; K_G (the planar 2×2 grid operator) does not apply
  return Domain(D, v, dv, z, dz, G, [], nothing, K̂_S, [], K̂_G, nothing)
end

surface(X, DX, M::Int; kwargs...) = surface(X, DX, M, M; kwargs...)

# A curved surface: its points are 3-vectors
_is_surface(Ω) = Ω isa Domain && eltype(getfield(Ω, :z)) <: AbstractVector

# ---- Stokes on the surface ----------------------------------------------------------------------------------------------
const _ST_PAIRS = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))

# The 3×3 Stokeslet in coefficient space, from the six distinct blocks: one ring of sources at a time (as
# `_domain_operators`), each column of the planar operators is mixed by the frames of its pairs, transformed and
# projected
function _surface_stokeslet(G::MappedKernels, U, Y, dw, even)

  Nr, _, Nθ = size(Y)
  N = Nr * Nθ
  Yₑ, nmₑ = _mode_basis(Y, even)
  Rₑ = Yₑ .* dw
  Ne = length(even)

  T = [Matrix{ComplexF64}(undef, N, Ne) for _ in _ST_PAIRS]
  plan = plan_fft!(zeros(ComplexF64, Nr, Nθ), 2; flags=FFTW.ESTIMATE | FFTW.UNALIGNED)
  chunks = collect(Iterators.partition(1 : Nθ, cld(Nθ, Threads.nthreads())))
  bufs = [(_workspace(G), [zeros(ComplexF64, Nr, Nθ) for _ = 1 : 5], [zeros(ComplexF64, Nr, Nθ) for _ in _ST_PAIRS])
          for _ in chunks]
  R = _ring_table(G)
  for i′ = 1 : Nr
    _ring_table!(R, G, i′)
    Threads.@threads for c in eachindex(chunks)
      ws, (bS, bN, b11, b12, b22), B = bufs[c]
      for j′ in chunks[c]
        q = i′ + (j′ - 1) * Nr
        _kernel_column!(bS, bN, b11, b12, b22, G, q, ws, R)
        @inbounds for p = 1 : N
          s = bS[p]
          t11, t12, t22 = b11[p] - s, b12[p], b22[p] - s
          for (k, (i, j)) in enumerate(_ST_PAIRS)
            ui1, ui2, uj1, uj2 = U[i, 1, p, q], U[i, 2, p, q], U[j, 1, p, q], U[j, 2, p, q]
            B[k][p] = (i == j ? s : zero(s)) + ui1 * uj1 * t11 + (ui1 * uj2 + ui2 * uj1) * t12 + ui2 * uj2 * t22
          end
        end
        for k in eachindex(B)
          plan * B[k]
          _project!(T[k], q, B[k], Rₑ, nmₑ, true, true)
        end
      end
    end
  end

  blocks = [_transform_columns(Tk, Yₑ, nmₑ, Nr, Nθ, false, true) for Tk in T]
  K = Matrix{ComplexF64}(undef, 3Ne, 3Ne)
  for (k, (i, j)) in enumerate(_ST_PAIRS)
    K[(i - 1) * Ne .+ (1 : Ne), (j - 1) * Ne .+ (1 : Ne)] .= blocks[k]
    K[(j - 1) * Ne .+ (1 : Ne), (i - 1) * Ne .+ (1 : Ne)] .= blocks[k]
  end
  return K

end

function _surface_stokes_check(Γ)
  Γ.K̂_G isa AbstractMatrix{ComplexF64} ||
    throw(ArgumentError("the Stokes operator of this surface was not built (operators = :laplace)"))
end

# u = 𝒮_st[f] on a surface, free space: u(x) = (1/8πμ) ∫_Γ (I/r + r rᵀ/r³) f(y) dA_y
function _surface_𝒮_st(f, Γ; μ=1.0)
  _surface_stokes_check(Γ)
  idx = findall(Γ.even)
  f̂ = reduce(vcat, [psh(_as_field(c, Γ) .* Γ.w, Γ, parity=:even)[idx] for c in f])
  û = (Γ.K̂_G * f̂) ./ (2μ)
  Ne = length(idx)
  return ntuple(3) do i
    v = zeros(ComplexF64, size(Γ.ζ)); v[idx] .= û[(i - 1) * Ne .+ (1 : Ne)]
    ipsh(v, Γ, parity=:even)
  end
end

function _surface_𝒮_st⁻¹(u, Γ; μ=1.0)
  _surface_stokes_check(Γ)
  idx = findall(Γ.even)
  û = reduce(vcat, [psh(_as_field(c, Γ), Γ, parity=:even)[idx] for c in u])
  f̂ = (factorization(Γ, Γ.K̂_G) \ û) .* (2μ)
  Ne = length(idx)
  return ntuple(3) do i
    v = zeros(ComplexF64, size(Γ.ζ)); v[idx] .= f̂[(i - 1) * Ne .+ (1 : Ne)]
    ipsh(v, Γ, parity=:even) ./ Γ.w
  end
end

"""
    stokes_resistance_matrix(Ω; μ=1.0, x₀=(0, 0, 0))

The 6×6 resistance matrix of the rigid body `Ω` in free space (viscosity `μ`): a curved surface from `surface`, or a
planar domain (the plane ``z = 0``). Row `i` is the motion (translations ``U_x, U_y, U_z``, then rotations
``Ω_x, Ω_y, Ω_z`` about `x₀`), column `k` the force on the fluid (``F_x, F_y, F_z``, then the torques about `x₀`).
Symmetric up to the discretization error (reciprocal theorem). For the unit disk it is
`diag(32/3, 32/3, 16, 32/3, 32/3, 32/3) μ`.
"""
function stokes_resistance_matrix(Ω; μ=1.0, x₀=(0.0, 0.0, 0.0))
  p = _is_surface(Ω) ? ntuple(k -> getindex.(Ω.z, k), 3) : (real.(Ω.z), imag.(Ω.z), zeros(size(Ω.z)))
  x = ntuple(k -> p[k] .- x₀[k], 3)
  e(k) = ntuple(i -> i == k ? 1.0 : 0.0, 3)
  motions = (e(1), e(2), e(3),
             (0.0, -x[3], x[2]), (x[3], 0.0, -x[1]), (-x[2], x[1], 0.0))      # e_k × x
  R = zeros(6, 6)
  for (i, v) in enumerate(motions)
    f = 𝒮_st⁻¹(v, Ω; μ)
    F = [real(integral(c, Ω)) for c in f]
    T = [real(integral(x[2] .* f[3] .- x[3] .* f[2], Ω)), real(integral(x[3] .* f[1] .- x[1] .* f[3], Ω)),
         real(integral(x[1] .* f[2] .- x[2] .* f[1], Ω))]
    R[i, :] .= [F; T]
  end
  return R
end
