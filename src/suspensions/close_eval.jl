using SpecialFunctions: loggamma, logabsgamma

#=
Close evaluation of the Stokes single layer of a body at points of another body near it: the part shared by all bodies.

The node sum of a source body is inaccurate at targets closer to it than a few grid spacings. `close_eval_plan` finds
those targets for each pair of bodies (i, j) and builds, once per solve, a dense map from the even PSH coefficients of
f·ω on body j to the velocity at the near targets of body i (`CloseEvalPair`). `close_eval_correct!` applies the maps
and subtracts the node sum at those targets. Each geometry supplies its own `close_eval_plan` and `exterior_map`:
disks and ellipses (`EllipseGeometry`, close_eval_ellipse.jl) and Winslow domains (`WinslowGeometry`,
close_eval_winslow.jl); `exterior_geometry` chooses it.

Both use the closed form of the single layer of the unit disk off the disk. For ξ = r e^{iϑ}, r > 1, the integral of
e^{inϕ}/|ξ - η| against y_ℓ^m(η)/ω(η) over the disk is

    ψ_ℓ^{m,n}(ξ) = (√π/4) χ_{m+n} (-1)^{(ℓ-m)/2} y_ℓ^m|_rim e^{i(m+n)ϑ} Γ((ℓ+k+1)/2) F_ℓ^k(r),

    F_ℓ^k(r) = r^{-ℓ-1} / (Γ((k-ℓ+1)/2) Γ(ℓ+3/2)) ₂F₁((ℓ+k+1)/2, (ℓ-k+1)/2; ℓ+3/2; 1/r²),

with ϕ = arg(ξ - η), k = |m+n| and χ_M = 1 for M ≥ 0, (-1)^M for M < 0. Terms with k > ℓ do not vanish outside the
disk. `exterior_radial_table` gives the radial factors Γ((ℓ+k+1)/2) F_ℓ^k(r).
=#

"""
Default near-target radius `c`, in units of the azimuthal node spacing h = 2π/(2Mₘ+1). Targets of body i are
corrected for source body j when they are closer to j than c h, with the distance measured by the geometry of j:
- disks and ellipses: |ξⱼ| - 1 < c h κ, in the normalized coordinates ξⱼ of j, with κ = max(a,b)/min(a,b);
- Winslow domains: min_t |x - γ(t)|/|γ′(t)| < c h, along the boundary γ of j (no κ).
So an ellipse from `ellipse` and the same ellipse from `domain` do not correct the same targets.

Measured relative error of the node quadrature at |ξ| - 1 = c h κ, for ellipses (smooth random density):

| a/b | M  | c = 4  | c = 6  | c = 8  |
|-----|----|--------|--------|--------|
| 1   | 16 | 4e-6   | 2e-7   | 1e-8   |
| 1   | 32 | 9e-9   | 8e-11  | 2e-12  |
| 10  | 16 | 2e-7   | 2e-9   | 5e-11  |
| 10  | 32 | 1e-9   | 5e-12  | 3e-14  |
"""
const CLOSE_RADIUS = 8.0

# Projected spherical harmonic on the rim (ϱ = 0), in the convention of `ylm`
_yrim(l, m) = sqrt(2) * Plm_norm(l, abs(m), 0.0)

_χ(M) = M < 0 ? (-1)^M : 1

"""
    exterior_radial_table!(G, L, kmax, r)

Fill G[ℓ+1, k+1] = Γ((ℓ+k+1)/2) F_ℓ^k(r) for ℓ ≤ L, k ≤ kmax, ℓ - k even (zero otherwise).

The ₂F₁ is evaluated through the quadratic transformation
₂F₁(a, b; a+b+½; 4w(1-w)) = ₂F₁(2a, 2b; a+b+½; w), w = (1 - x)/2, x = √(1 - 1/r²).
For k ≤ ℓ the transformed series has positive terms and w ≤ ½. For k ≥ ℓ+2 it terminates
and equals the normalized Gegenbauer polynomial C_N^{(ℓ+1)}(x)/C_N^{(ℓ+1)}(1),
N = k - ℓ - 1, computed for all k in one pass of the three-term recurrence. A direct
Float64 ₂F₁ is unusable for k > ℓ (large parameters of opposite sign).
"""
function exterior_radial_table!(G, L, kmax, r)

  x  = sqrt(1 - 1 / r^2)
  w  = (1 - x) / 2
  lr = log(r)
  fill!(G, 0)

  for l in 0 : L

    # Γ((ℓ+k+1)/2) / (Γ((k-ℓ+1)/2) Γ(ℓ+3/2)) r^{-ℓ-1}; (k-ℓ+1)/2 may be a negative half-integer
    lg3 = loggamma(l + 1.5)
    function prefactor(k)
      lg2, s2 = logabsgamma((k - l + 1) / 2)
      return s2 * exp(loggamma((l + k + 1) / 2) - lg2 - lg3 - (l + 1) * lr)
    end

    # k ≤ ℓ: positive series in w
    for k in (l % 2) : 2 : min(l, kmax)
      A, B, C = l + k + 1, l - k + 1, l + 1.5
      s = t = 1.0
      j = 0
      while true
        t *= (A + j) * (B + j) / ((C + j) * (j + 1)) * w
        s += t
        j += 1
        abs(t) < 1e-17 * s && break
      end
      G[l + 1, k + 1] = prefactor(k) * s
    end

    # k ≥ ℓ+2: R_j = C_j(x)/C_j(1), λ = ℓ+1,
    # R_j = 2x(j+λ-1)/(j+2λ-1) R_{j-1} - (j-1)/(j+2λ-1) R_{j-2}, R_0 = 1, R_1 = x
    λ = l + 1
    j, Rjm2, Rjm1 = 1, 1.0, x
    for k in l + 2 : 2 : kmax
      N = k - l - 1
      while j < N
        j += 1
        Rj = 2 * (j + λ - 1) / (j + 2λ - 1) * x * Rjm1 - (j - 1) / (j + 2λ - 1) * Rjm2
        Rjm2, Rjm1 = Rjm1, Rj
      end
      G[l + 1, k + 1] = prefactor(k) * Rjm1
    end

  end

  return G

end

exterior_radial_table(L, kmax, r) = exterior_radial_table!(zeros(L + 1, kmax + 1), L, kmax, r)

"""
    exterior_geometry(Ω)

Geometry of the domain for close evaluation: an `EllipseGeometry` for disks and ellipses, a `WinslowGeometry` for a
`domain` with the Winslow map (made once and kept by the domain), or `nothing` for the other maps (no close evaluation).
"""
exterior_geometry(::Disk)    = EllipseGeometry(1.0, 1.0)
function exterior_geometry(Ω::Domain)
  Ω.f isa WinslowMap || return getfield(Ω, :ext)
  cache, lk = getfield(Ω, :factors)
  return lock(() -> get!(() -> WinslowGeometry(Ω), cache, :close_eval), lk)
end

"Close-evaluation correction of the velocity at near targets `tidx` of body i due to body j."
struct CloseEvalPair
  i::Int
  j::Int
  tidx::Vector{Int}           # linear indices into Ω.z of the near targets of body i
  T::Matrix{ComplexF64}       # exterior_map at those targets (body j frame)
end

# The plan from `pair(i, j)` over the pairs of distinct bodies with centers at most `reach` apart, in parallel over the
# pairs. `pair` returns a `CloseEvalPair`, `nothing` (no near targets) or `:overlap`. Pairs are kept in the order
# (i, j), i outer; an overlap throws for the first such pair in that order.
function _close_eval_pairs(pair, xcm, reach)
  cand = [(i, j) for i in eachindex(xcm) for j in eachindex(xcm) if i != j && abs(xcm[i] - xcm[j]) <= reach]
  res = Vector{Union{CloseEvalPair, Nothing, Symbol}}(undef, length(cand))
  Threads.@threads :dynamic for q in eachindex(cand)
    res[q] = pair(cand[q]...)
  end
  k = findfirst(r -> r === :overlap, res)
  k === nothing || throw(ArgumentError("bodies $(cand[k][1]) and $(cand[k][2]) overlap"))
  return CloseEvalPair[r for r in res if r isa CloseEvalPair]
end

"""
    close_eval_plan(xcm, θcm, Ω; close_radius=CLOSE_RADIUS)

Find the targets of each body that are close to another body and precompute the closed-form
maps for them. Depends only on the geometry, so build once per solve.

# Arguments
- `xcm` : vector of N complex center positions
- `θcm` : vector of N orientations (radians)
- `Ω`   : domain discretization (shared by all bodies)
- `close_radius` : near-target radius in units of the azimuthal node spacing (see `CLOSE_RADIUS`)

# Returns
- vector of `CloseEvalPair`, or `nothing` if the closed form does not apply to Ω
"""
function close_eval_plan(xcm, θcm, Ω; close_radius=CLOSE_RADIUS)

  geom = exterior_geometry(Ω)
  geom === nothing && return nothing
  return close_eval_plan(geom, xcm, θcm, Ω; close_radius=close_radius)

end

"""
    close_eval_correct!(pot, sources, stoklets, plan, f̃_body, θcm, Ω)

Replace the node-quadrature contribution of body j at the near targets of body i by the
closed form, for every pair in `plan`. `pot`, `sources` and `stoklets` are the world-frame
FMM output and inputs (FMM normalization, G/(8π)); `f̃_body` are the even PSH coefficients
of f·ω in each body frame.
"""
function close_eval_correct!(pot, sources, stoklets, plan, f̃_body, θcm, Ω)

  Nz, even = length(Ω.z), Ω.idx_even
  ĉ = Dict(j => vcat(vec(f̃_body[j][1])[even], vec(f̃_body[j][2])[even]) for j in unique(p.j for p in plan))

  # Pairs in parallel, each into its own buffer (pairs sharing a target body would race on
  # `pot`), then added serially. Plain loops rather than BLAS/st3ddir: those run their own
  # threads, which contend with Julia's.
  corr = Vector{Matrix{Float64}}(undef, length(plan))
  Threads.@threads for q in eachindex(plan)
    p  = plan[q]
    nt = length(p.tidx)
    T, c = p.T, ĉ[p.j]

    v = zeros(ComplexF64, 2nt)
    @inbounds for k in axes(T, 2)
      ck = c[k]
      @simd for r in 1 : 2nt
        v[r] = muladd(T[r, k], ck, v[r])
      end
    end
    cθ, sθ = cos(θcm[p.j]), sin(θcm[p.j])

    out = Matrix{Float64}(undef, 2, nt)
    bj0 = (p.j - 1) * Nz
    @inbounds for (m, t) in enumerate(p.tidx)
      it = (p.i - 1) * Nz + t
      x1, x2 = sources[1, it], sources[2, it]

      # Node-quadrature contribution of body j, exactly as the fast sum sees it: G f/(8π)
      s1 = s2 = 0.0
      @simd for k in 1 : Nz
        jj = bj0 + k
        rx, ry = x1 - sources[1, jj], x2 - sources[2, jj]
        fx, fy = stoklets[1, jj], stoklets[2, jj]
        ρi = 1 / sqrt(rx^2 + ry^2)
        rf = (rx * fx + ry * fy) * ρi^3
        s1 += fx * ρi + rx * rf
        s2 += fy * ρi + ry * rf
      end

      vx, vy = real(v[m]), real(v[nt + m])
      out[1, m] = (cθ * vx - sθ * vy) / 2 - s1 / 8π
      out[2, m] = (sθ * vx + cθ * vy) / 2 - s2 / 8π
    end
    corr[q] = out
  end

  for (q, p) in enumerate(plan)
    bi = (p.i - 1) * Nz .+ p.tidx
    @views pot[1:2, bi] .+= corr[q]
  end

  return pot

end
