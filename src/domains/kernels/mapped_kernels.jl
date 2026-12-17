# ---- Maps that are not conformal --------------------------------------------------------------------
# For a smooth map F that is not conformal, Δz = P Δζ + Q conj(Δζ) with the Wirtinger divided differences P, Q
# (smooth), so with μ = Q/P and ϕ the angle of Δζ on the disk,
#   1/|Δz|        = (1/|P|)    g₀(ϕ)/|Δζ|,   g₀ = |1 + μe^{-2iϕ}|⁻¹,
#   e^{2iψ}/|Δz|  = (P²/|P|³)  g₊(ϕ)/|Δζ|,   g₊ = e^{2iϕ}(1 + μe^{-2iϕ})²/|1 + μe^{-2iϕ}|³,
#   e^{-2iψ}/|Δz| = (P̄²/|P|³)  g₋(ϕ)/|Δζ|,   g₋ = conj(g₊),
# with ψ the direction of Δz. Each g = Σₖ cₖ e^{2ikϕ}, and the operators are Σₖ cₖ(μ) times the disk's grid
# operators of e^{2ikϕ}/|Δζ| (single shifts 2k, |k| ≤ Mₘ), times J/|P| and the phases. A conformal map is μ = 0;
# an affine one, constant μ (the ellipse). The coefficients cₖ(μ), and the series H they are made of, are in
# `kernel_series.jl`.
#
# The map provides P, Q for the grid points p, q (`_divdiff`, with a workspace from `_map_workspace`): the Winslow map
# (`winslowmap`) by the divided differences of its harmonic inverse (`_InverseDD`).

# The nonzero entries of a disk operator Ŝ in coefficient space: Ŝ maps the mode (l, nm) to (l′, nm′) with the value v
struct _ShiftEntries
  l::Vector{Int}
  nm::Vector{Int}
  l′::Vector{Int}
  nm′::Vector{Int}
  v::Vector{ComplexF64}
end

struct MappedKernels{T} <: _DomainKernels
  Nr::Int
  Nθ::Int
  ζ::Vector{ComplexF64}
  map::T
  J::Vector{Float64}
  ks::Vector{Int}                       # the k with a nonempty disk operator, |k| ≤ K
  phases::Matrix{ComplexF64}            # phases[k + K + 1, j] = e^{2ikθⱼ}
  shifts::Vector{_ShiftEntries}         # the disk operator of e^{2ikϕ}/|ζ - η| in coefficient space, for k = -K, …, K
  Y::Array{ComplexF64, 3}               # the radial basis and weights of the grid (`_psh_factors`), for `_ring_table!`
  dw::Vector{Float64}
  K::Int
  smax::Float64                         # the H are interpolated on s ∈ [0, smax]
  cheb::Matrix{Float64}                 # Chebyshev coefficients: cheb[h, d + 1] of degree d for H number h
  start::_StartTable                    # the start of the recurrences where the orders kept reach K
end

# The disk operators of e^{2ikϕ}/|ζ - η| on the even modes, |k| ≤ Mₘ, which depend only on the grid: built once per
# (Mℓ, Mₘ). Each is diagonal in the degree and shifts the order by 2k, so they hold O(Mℓ²Mₘ) entries in all; their
# grid tables (`_ring_table!`) are formed one ring of sources at a time
const _HARMONIC_SHIFTS = Dict{Tuple{Int, Int}, Any}()
const _HARMONIC_SHIFTS_LOCK = ReentrantLock()

function _harmonic_shifts(D, even)
  lock(_HARMONIC_SHIFTS_LOCK) do
    get!(_HARMONIC_SHIFTS, (D.Mℓ, D.Mₘ)) do
      Mₘ = D.Mₘ
      Nr = D.Mℓ + 1
      Nf = nextpow(2, 4Mₘ + 4)
      kall = collect(-Mₘ : Mₘ)
      shifts = Vector{_ShiftEntries}(undef, length(kall))
      Threads.@threads for t in eachindex(kall)
        ĝ = zeros(ComplexF64, Nf)
        ĝ[mod(2kall[t], Nf) + 1] = 1
        Ŝ = laplace3d_angular_matrix(ĝ, D.Lspan, D.Mspan, even)
        rows, vals = rowvals(Ŝ), nonzeros(Ŝ)
        e = _ShiftEntries(Int[], Int[], Int[], Int[], ComplexF64[])
        for q = 1 : size(Ŝ, 2), r = nzrange(Ŝ, q)
          push!(e.l, mod1(even[q], Nr)); push!(e.nm, cld(even[q], Nr))
          push!(e.l′, mod1(even[rows[r]], Nr)); push!(e.nm′, cld(even[rows[r]], Nr))
          push!(e.v, vals[r])
        end
        shifts[t] = e
      end
      sel = findall(e -> !isempty(e.v), shifts)
      (kall[sel], shifts)
    end
  end
end

function MappedKernels(D, map, J, Y, dw, even; name="map")

  Nr, _, Nθ = size(Y)
  ζ = vec(D.ζ)
  N = length(ζ)

  # The largest |μ| over all pairs: the interval of the interpolation. |μ| ≥ 1 for some pair: the expansion in
  # e^{2ikϕ} does not converge there (a fold)
  # (known already for an `_InverseDD` without a cut)
  if map isa _InverseDD && isfinite(map.smax)
    smax = map.smax
  else
    μmax = zeros(N)
    Threads.@threads for q = 1 : N
      mws = _map_workspace(map)
      for p = 1 : N
        P, Q = _divdiff(map, p, q, ζ[p], ζ[q], mws)
        μmax[q] = max(μmax[q], abs2(Q / P))
      end
    end
    smax = maximum(μmax)
  end
  smax < 1 || throw(ArgumentError("the $name of γ is too deformed (|μ| = $(sqrt(smax)) ≥ 1 between two grid points): " *
                                  "use a less deformed curve or another map"))
  smax = max(smax * (1 + 1e-12), 1e-8)

  ks, shifts = _harmonic_shifts(D, even)
  K = Mₘ = D.Mₘ
  # e^{2ikθⱼ}, as the shift 2k of the order modulo Nθ (as `_circulants` gives it)
  phases = [_cis_frac(2k * (j - 1), Nθ) for k = -K : K, j = 1 : Nθ]
  return MappedKernels(Nr, Nθ, ζ, map, J, ks, phases, shifts, Y, Vector{Float64}(dw), K, smax,
                       _harmonic_chebyshev(K, smax), _StartTable(K, _LOG2_KEEP / 2, smax))

end

# The grid tables of the disk operators for the sources on one ring i′ (radius rᵢ′, all angles): C[i, k + K + 1, Δ]
# is the entry of the disk's grid operator of e^{2ikϕ}/|ζ - η| for the target (i, j) and the source (i′, j′),
# Δ = j - j′ mod Nθ, without its phase e^{2ikθⱼ} (see `_circulants`). Stored as real and imaginary parts, with the
# target radius i fastest, for the sums over k in `_kernel_column!`
struct _RingTable
  ring::Base.RefValue{Int}
  Cr::Array{Float64, 3}
  Ci::Array{Float64, 3}
  C::Array{ComplexF64, 3}       # C[i, nm, k + K + 1], each k contiguous for its FFT
  plan::Any
end

function _ring_table(G::MappedKernels)
  C = zeros(ComplexF64, G.Nr, G.Nθ, 2G.K + 1)
  return _RingTable(Ref(0), zeros(G.Nr, 2G.K + 1, G.Nθ), zeros(G.Nr, 2G.K + 1, G.Nθ), C,
                    plan_bfft!(C[:, :, 1], 2; flags=FFTW.ESTIMATE | FFTW.UNALIGNED))
end

# C[:, k, Δ] = Σₙₘ e^{i nm θ_Δ} Y_{nm′} Ŝ (conj(Y_{nm}[i′, :]) dw[i′]), over the entries of Ŝ for each k, threaded over k
function _ring_table!(R::_RingTable, G::MappedKernels, i′)
  Y, Nr, Nθ = G.Y, G.Nr, G.Nθ
  C = R.C
  wi = G.dw[i′]
  Threads.@threads for kc in eachindex(G.shifts)     # shifts are stored for k = -K, …, K
    Cₖ = view(C, :, :, kc)
    @inbounds begin
      fill!(Cₖ, 0)
      e = G.shifts[kc]
      for r in eachindex(e.v)
        nm, nm′, l′ = e.nm[r], e.nm′[r], e.l′[r]
        a = e.v[r] * conj(Y[i′, e.l[r], nm]) * wi
        @simd for i = 1 : Nr
          Cₖ[i, nm] += Y[i, l′, nm′] * a
        end
      end
      R.plan * Cₖ
      for Δ = 1 : Nθ, i = 1 : Nr
        R.Cr[i, kc, Δ], R.Ci[i, kc, Δ] = reim(Cₖ[i, Δ])
      end
    end
  end
  R.ring[] = i′
  return R
end

_workspace(G::MappedKernels) = (zeros(_nH(G.K)), zeros(3(G.K + _NPOW + 10)), zeros(_nH(G.K)), zeros(ComplexF64, G.K + 2),
                                _map_workspace(G.map), _LineWork(G.Nr, G.K))

# Buffers of `_kernel_column!` for one radial line of targets: the pairs' P, |μ|², μ, the three recurrences (x, y, z
# for H⁰, H⁺, H⁻; two values each), the H (W⁰[i, n + 1] = H⁰ₙ, W⁺[i, n + 1] = H⁺ₙ, W⁻[i, n + 1] = H⁻ₙ) and the six
# Horner sums of `_kernel_line!` (real and imaginary parts)
struct _LineWork
  P::Vector{ComplexF64}
  s::Vector{Float64}
  μr::Vector{Float64}
  μi::Vector{Float64}
  rec::Matrix{Float64}
  W⁰::Matrix{Float64}
  W⁺::Matrix{Float64}
  W⁻::Matrix{Float64}
  sums::Matrix{Float64}
end
_LineWork(Nr, K) = _LineWork(zeros(ComplexF64, Nr), zeros(Nr), zeros(Nr), zeros(Nr), zeros(Nr, 6),
                             (zeros(Nr, K + 3) for _ = 1 : 3)..., zeros(Nr, 12))
_has_hypersingular(::MappedKernels) = false

# Column q (a source point) of the grid operators K_S, K_G[1, 1], K_G[1, 2], K_G[2, 2] (kN is not written). The sums
# over k stop at |k| ≤ Kₚ + 1 with |μ|^Kₚ below rounding, and only the H they use are evaluated. The targets of one
# angle θⱼ (a radial line) are taken together, with the Kₚ and κ of the largest |μ| on the line, so that the
# recurrences and the sums run over the radius (vectorized). The recurrence run from N (Miller's algorithm) is accurate
# for |μ| close to 1 (1e-13 at |μ| = 0.95–0.98), so a line is summed pair by pair (with the H of the pairs with
# κ > 2_NPOW from their Chebyshev series) only where N exceeds the length of its table, _NREC. With Val(false), only
# K_S is computed on the lines summed by the recurrence (g11, g12, g22 are then scratch)
function _kernel_column!(kS, kN, g11, g12, g22, G::MappedKernels, q, ws, R::_RingTable,
                         ::Val{stokes}=Val(true)) where stokes
  lw, mws = ws[6], ws[5]
  Nr, Nθ, K = G.Nr, G.Nθ, G.K
  η = G.ζ[q]
  i′, j′ = mod1(q, Nr), cld(q, Nr)
  R.ring[] == i′ || error("the ring table is for ring $(R.ring[]), not $i′")
  J = G.J[q]
  for j = 1 : Nθ
    Δ = mod(j - j′, Nθ) + 1
    smax = 0.0
    @inbounds for i = 1 : Nr
      p = i + (j - 1) * Nr
      P, Q = _divdiff(G.map, p, q, G.ζ[p], η, mws)
      μ = Q * conj(P) / abs2(P)
      lw.P[i] = P
      lw.s[i] = abs2(μ)
      lw.μr[i], lw.μi[i] = reim(μ)
      smax = max(smax, abs2(μ))
    end
    # The orders Kₚ beyond which |μ|^Kₚ is below 1e-17 (the terms kept) and κ for 1e-19 (the recurrence)
    if smax < 1e-300
      Kₚ, κ = 0, 0
    else
      L = log(smax)
      Kₚ, κ = min(K, ceil(Int, _LOG2_KEEP / L)), ceil(Int, _LOG2_REC / L) + 2
    end
    nmax = min(K + 1, Kₚ + 3)
    if max(nmax + 2, cld(κ + nmax, 2) + 4) <= _NREC      # the recurrence's table is long enough
      stokes ? _kernel_line!(kS, g11, g12, g22, G, R, lw, j, Δ, J, Kₚ, κ) :
               _kernel_line_S!(kS, G, R, lw, j, Δ, J, Kₚ, κ)
    else
      _kernel_line_pairs!(kS, g11, g12, g22, G, R, ws, j, Δ, J)
    end
  end
end

# The start of the recurrences of line j (`_StartTable`) for nf of the families (H⁰, H⁺, H⁻): N, and the values at
# N, N + 1 in the columns 2f - 1, 2f of rec. (1, r₀) from N = nmax + 2 where the orders kept end before K; (1, r(s))
# from N = K + 4 where they reach K (r₀ for the pairs of the line below the table, whose terms beyond Kₚ are dropped);
# else (1, 0) from N of Miller's algorithm
function _line_start!(rec, s, G::MappedKernels, Kₚ, κ, nmax, nf)
  S, K, Nr = G.start, G.K, G.Nr
  N = max(nmax + 2, cld(κ + nmax, 2) + 4)
  tab = Kₚ == K && S.sa <= S.sb
  @inbounds for i = 1 : Nr
    tab &= s[i] <= S.sb
  end
  on = _PAIR_START[] && (Kₚ < K || tab)
  on && (N = tab ? K + 4 : nmax + 2)
  nc = size(S.c, 1)
  @inbounds for f = 1 : nf
    r₀ = (_START_P[f] - N) / (N + 1)
    for i = 1 : Nr
      rec[i, 2f - 1] = 1.0
      rec[i, 2f] = !on ? 0.0 : tab && s[i] >= S.sa ? _start_eval(S.c, nc, S.α, S.β, s[i], f, r₀) : r₀
    end
  end
  return N
end

# The kernels on line j by the recurrence and sums vectorized over the radius
function _kernel_line!(kS, g11, g12, g22, G::MappedKernels, T::_RingTable, lw::_LineWork, j, Δ, J, Kₚ, κ)
  Nr, K = G.Nr, G.K
  s, μr, μi = lw.s, lw.μr, lw.μi
  W⁰, W⁺, W⁻ = lw.W⁰, lw.W⁺, lw.W⁻
  rec, sums = lw.rec, lw.sums

  # The H of the orders up to n (H⁰, H⁺) and nmax (H⁻), by the recurrences of `_recur_H!` for H⁰, H⁻, run from N,
  # and H⁺ from H⁰ (below)
  n = min(K, Kₚ + 2)
  nmax = min(K + 1, Kₚ + 3)
  up = _HPLUS_UP[]
  N = _line_start!(rec, s, G, Kₚ, κ, nmax, 3)   # (x₁, x₂), (y₁, y₂), (z₁, z₂)
  R = _RECIP
  @inbounds begin
    for m = N : -1 : 1
      r₀, r₊, r₋ = R[m, 1], R[m, 2], R[m, 3]
      if up
        @simd ivdep for i = 1 : Nr
          sᵢ = s[i]
          a = m * (1 + sᵢ)
          x = (a * rec[i, 1] + (sᵢ * (m + 0.5)) * rec[i, 2]) * r₀
          z = ((a - 2sᵢ) * rec[i, 5] + (sᵢ * (m - 0.5)) * rec[i, 6]) * r₋
          rec[i, 2] = rec[i, 1]; rec[i, 1] = x
          rec[i, 6] = rec[i, 5]; rec[i, 5] = z
        end
      else
        @simd ivdep for i = 1 : Nr
          sᵢ = s[i]
          a = m * (1 + sᵢ)
          x = (a * rec[i, 1] + (sᵢ * (m + 0.5)) * rec[i, 2]) * r₀
          y = ((a + 2sᵢ) * rec[i, 3] + (sᵢ * (m + 1.5)) * rec[i, 4]) * r₊
          z = ((a - 2sᵢ) * rec[i, 5] + (sᵢ * (m - 0.5)) * rec[i, 6]) * r₋
          rec[i, 2] = rec[i, 1]; rec[i, 1] = x
          rec[i, 4] = rec[i, 3]; rec[i, 3] = y
          rec[i, 6] = rec[i, 5]; rec[i, 5] = z
        end
      end
      if m - 1 <= nmax
        @simd ivdep for i = 1 : Nr
          W⁰[i, m] = rec[i, 1]; W⁺[i, m] = rec[i, 3]; W⁻[i, m] = rec[i, 5]
        end
      end
    end
    # Normalized by H⁰₀ = (2/π)K(s) from the arithmetic-geometric mean (`_agm_H0`, to rounding for every s; the
    # Chebyshev series on [0, smax] of the lines with κ > 2_NPOW gave it to only 1e-14 at small s). H⁺ and H⁻ are
    # normalized through H⁰ (`_plus_minus_scale`), not by H⁺₀ = H⁻₀, which vanishes near |μ| = 0.91
    @simd ivdep for i = 1 : Nr
      rec[i, 1] = _agm_H0(s[i]) / W⁰[i, 1]
    end
    @simd ivdep for i = 1 : Nr
      rec[i, 3], rec[i, 5] = _plus_minus_scale(rec[i, 1], s[i], W⁰[i, 1], W⁰[i, 2], W⁰[i, 3],
                                               W⁺[i, 1], W⁺[i, 2], W⁻[i, 2], W⁻[i, 3])
    end
    for t = 1 : n + 1
      @simd ivdep for i = 1 : Nr
        W⁰[i, t] *= rec[i, 1]
      end
    end
    if up
      # H⁺ from H⁰ upwards: H⁺₀ = H⁰₀ + 2s H⁰₁ and H⁺ₙ₊₁ = H⁰ₙ₊₁ + s H⁰ₙ₊₂ - H⁺ₙ (`_hplus_up`)
      @simd ivdep for i = 1 : Nr
        W⁺[i, 1] = W⁰[i, 1] + 2s[i] * W⁰[i, 2]
      end
      for t = 1 : n - 1
        @simd ivdep for i = 1 : Nr
          W⁺[i, t + 1] = (W⁰[i, t + 1] + s[i] * W⁰[i, t + 2]) - W⁺[i, t]
        end
      end
    else
      for t = 1 : n
        @simd ivdep for i = 1 : Nr
          W⁺[i, t] *= rec[i, 3]
        end
      end
    end
    for t = 2 : nmax + 1
      @simd ivdep for i = 1 : Nr
        W⁻[i, t] *= rec[i, 5]
      end
    end

    # The sums over k by Horner's rule in μ or μ̄, in descending k (as `_pair_kernel!`; with the powers μᵏ formed and the
    # terms added in ascending k, each term carries a rounding of about k eps of its own size, which the cancellation
    # between the terms of the pairs close to the diagonal leaves standing: 4e-14 of K_S where |μ| ≈ 0.95). With
    # a∓ₖ = e^{∓2ikθ} C∓ₖ (a±₀ = e^{0} C₀):
    #   U = Σₖ μᵏ H⁰ₖ a₋ₖ,  V = Σₖ μ̄ᵏ H⁰ₖ a₊ₖ (k ≥ 1),  B₋ = Σₖ μᵏ H⁻ₖ₊₁ a₋ₖ,  B₊ = Σₖ μ̄ᵏ H⁻ₖ₊₁ a₊ₖ,
    #   G₋ = Σₖ μᵏ⁻¹ H⁺ₖ₋₁ a₋ₖ,  G₊ = Σₖ μ̄ᵏ⁻¹ H⁺ₖ₋₁ a₊ₖ (k ≥ 1),
    # and s₀ = U + V, s₊ = μ B₋ + G₊, s₋ = G₋ + μ̄ B₊
    kk = min(K, Kₚ + 1)
    Cr, Ci = T.Cr, T.Ci
    for c = 1 : 12
      @simd ivdep for i = 1 : Nr
        sums[i, c] = 0.0
      end
    end
    for k = kk : -1 : 0
      mr, mi = reim(G.phases[K + 1 - k, j])
      qr, qi = reim(G.phases[K + 1 + k, j])
      @simd ivdep for i = 1 : Nr
        ur, ui = μr[i], μi[i]
        c₋r, c₋i = Cr[i, K + 1 - k, Δ], Ci[i, K + 1 - k, Δ]
        c₊r, c₊i = Cr[i, K + 1 + k, Δ], Ci[i, K + 1 + k, Δ]
        a₋r, a₋i = mr * c₋r - mi * c₋i, mr * c₋i + mi * c₋r
        a₊r, a₊i = qr * c₊r - qi * c₊i, qr * c₊i + qi * c₊r
        h⁰, h⁻ = W⁰[i, k + 1], W⁻[i, k + 2]
        # U, B₋ (in μ), V, B₊ (in μ̄)
        x, y = sums[i, 1], sums[i, 2]
        sums[i, 1], sums[i, 2] = x * ur - y * ui + h⁰ * a₋r, x * ui + y * ur + h⁰ * a₋i
        x, y = sums[i, 5], sums[i, 6]
        sums[i, 5], sums[i, 6] = x * ur - y * ui + h⁻ * a₋r, x * ui + y * ur + h⁻ * a₋i
        h⁰ = k >= 1 ? h⁰ : 0.0
        x, y = sums[i, 3], sums[i, 4]
        sums[i, 3], sums[i, 4] = x * ur + y * ui + h⁰ * a₊r, -x * ui + y * ur + h⁰ * a₊i
        x, y = sums[i, 7], sums[i, 8]
        sums[i, 7], sums[i, 8] = x * ur + y * ui + h⁻ * a₊r, -x * ui + y * ur + h⁻ * a₊i
      end
      k >= 1 || break
      @simd ivdep for i = 1 : Nr
        ur, ui = μr[i], μi[i]
        c₋r, c₋i = Cr[i, K + 1 - k, Δ], Ci[i, K + 1 - k, Δ]
        c₊r, c₊i = Cr[i, K + 1 + k, Δ], Ci[i, K + 1 + k, Δ]
        a₋r, a₋i = mr * c₋r - mi * c₋i, mr * c₋i + mi * c₋r
        a₊r, a₊i = qr * c₊r - qi * c₊i, qr * c₊i + qi * c₊r
        h⁺ = W⁺[i, k]
        # G₋ (in μ), G₊ (in μ̄), of the powers k - 1: their last step is k = 1
        x, y = sums[i, 9], sums[i, 10]
        sums[i, 9], sums[i, 10] = x * ur - y * ui + h⁺ * a₋r, x * ui + y * ur + h⁺ * a₋i
        x, y = sums[i, 11], sums[i, 12]
        sums[i, 11], sums[i, 12] = x * ur + y * ui + h⁺ * a₊r, -x * ui + y * ur + h⁺ * a₊i
      end
    end
    @simd ivdep for i = 1 : Nr
      ur, ui = μr[i], μi[i]
      x, y = sums[i, 3], sums[i, 4]
      sums[i, 3], sums[i, 4] = x + sums[i, 1], y + sums[i, 2]                     # s₀ = U + V
      x, y = sums[i, 5], sums[i, 6]
      b₋r, b₋i = x * ur - y * ui, x * ui + y * ur                                   # μ B₋
      x, y = sums[i, 7], sums[i, 8]
      b₊r, b₊i = x * ur + y * ui, -x * ui + y * ur                                  # μ̄ B₊
      sums[i, 1], sums[i, 2] = sums[i, 3], sums[i, 4]
      sums[i, 3], sums[i, 4] = b₋r + sums[i, 11], b₋i + sums[i, 12]               # s₊
      sums[i, 5], sums[i, 6] = sums[i, 9] + b₊r, sums[i, 10] + b₊i                # s₋
    end

    for i = 1 : Nr
      p = i + (j - 1) * Nr
      P = lw.P[i]
      P² = abs2(P)
      h = J / sqrt(P²)
      P̂² = P^2 / P²
      s₀ = h * complex(sums[i, 1], sums[i, 2])
      e = h * P̂² * complex(sums[i, 3], sums[i, 4])
      ē = h * conj(P̂²) * complex(sums[i, 5], sums[i, 6])
      kS[p] = s₀
      g11[p] = 1.5 * s₀ + (e + ē) / 4
      g22[p] = 1.5 * s₀ - (e + ē) / 4
      g12[p] = (e - ē) * (-im / 4)
    end
  end
end

# The single layer alone on line j: the H⁰ recurrence and the sum s₀ of `_kernel_line!` (the same operations, so the
# same K_S), without H⁺, H⁻ and the sums of K_G
function _kernel_line_S!(kS, G::MappedKernels, T::_RingTable, lw::_LineWork, j, Δ, J, Kₚ, κ)
  Nr, K = G.Nr, G.K
  s, μr, μi = lw.s, lw.μr, lw.μi
  W⁰ = lw.W⁰
  rec, sums = lw.rec, lw.sums
  n = min(K, Kₚ + 2)
  nmax = min(K + 1, Kₚ + 3)
  N = _line_start!(rec, s, G, Kₚ, κ, nmax, 1)
  R = _RECIP
  @inbounds begin
    for m = N : -1 : 1
      r₀ = R[m, 1]
      @simd ivdep for i = 1 : Nr
        sᵢ = s[i]
        x = ((m * (1 + sᵢ)) * rec[i, 1] + (sᵢ * (m + 0.5)) * rec[i, 2]) * r₀
        rec[i, 2] = rec[i, 1]; rec[i, 1] = x
      end
      if m - 1 <= nmax
        @simd ivdep for i = 1 : Nr
          W⁰[i, m] = rec[i, 1]
        end
      end
    end
    @simd ivdep for i = 1 : Nr
      rec[i, 1] = _agm_H0(s[i]) / W⁰[i, 1]       # (as in `_kernel_line!`)
    end
    for t = 1 : n + 1
      @simd ivdep for i = 1 : Nr
        W⁰[i, t] *= rec[i, 1]
      end
    end

    # s₀ = U + V by Horner's rule (as in `_kernel_line!`)
    kk = min(K, Kₚ + 1)
    Cr, Ci = T.Cr, T.Ci
    for c = 1 : 4
      @simd ivdep for i = 1 : Nr
        sums[i, c] = 0.0
      end
    end
    for k = kk : -1 : 0
      mr, mi = reim(G.phases[K + 1 - k, j])
      qr, qi = reim(G.phases[K + 1 + k, j])
      @simd ivdep for i = 1 : Nr
        ur, ui = μr[i], μi[i]
        c₋r, c₋i = Cr[i, K + 1 - k, Δ], Ci[i, K + 1 - k, Δ]
        c₊r, c₊i = Cr[i, K + 1 + k, Δ], Ci[i, K + 1 + k, Δ]
        a₋r, a₋i = mr * c₋r - mi * c₋i, mr * c₋i + mi * c₋r
        a₊r, a₊i = qr * c₊r - qi * c₊i, qr * c₊i + qi * c₊r
        h⁰ = W⁰[i, k + 1]
        x, y = sums[i, 1], sums[i, 2]
        sums[i, 1], sums[i, 2] = x * ur - y * ui + h⁰ * a₋r, x * ui + y * ur + h⁰ * a₋i
        h⁰ = k >= 1 ? h⁰ : 0.0
        x, y = sums[i, 3], sums[i, 4]
        sums[i, 3], sums[i, 4] = x * ur + y * ui + h⁰ * a₊r, -x * ui + y * ur + h⁰ * a₊i
      end
    end
    @simd ivdep for i = 1 : Nr
      sums[i, 1] += sums[i, 3]
      sums[i, 2] += sums[i, 4]
    end

    for i = 1 : Nr
      p = i + (j - 1) * Nr
      kS[p] = (J / sqrt(abs2(lw.P[i]))) * complex(sums[i, 1], sums[i, 2])
    end
  end
end

# The kernels on line j pair by pair, each with its own Kₚ, and the H by recurrence or, for |μ| close to 1, from
# their Chebyshev series
function _kernel_line_pairs!(kS, g11, g12, g22, G::MappedKernels, R::_RingTable, ws, j, Δ, J)
  H, b₁, b₂, μⁿ, _, lw = ws
  Nr, K = G.Nr, G.K
  Ph, Cr, Ci = G.phases, R.Cr, R.Ci
  @inbounds for i = 1 : Nr
    p = i + (j - 1) * Nr
    P = lw.P[i]
    P² = abs2(P)
    μ = complex(lw.μr[i], lw.μi[i])
    m² = lw.s[i]
    if m² < 1e-300
      Kₚ, κ = 0, 0
    else
      L = log(m²)
      Kₚ, κ = min(K, ceil(Int, _LOG2_KEEP / L)), ceil(Int, _LOG2_REC / L) + 2
    end
    if κ <= 2_NPOW
      _recur_H!(H, b₁, m², K, Kₚ + 2, κ)
    else
      _clenshaw!(H, b₁, b₂, G.cheb, 2m² / G.smax - 1, K, Kₚ + 2)
    end
    μⁿ[1] = 1
    for n = 1 : min(K, Kₚ + 2) + 1
      μⁿ[n + 1] = μⁿ[n] * μ
    end
    s₀ = s₊ = s₋ = zero(ComplexF64)
    kk = min(K, Kₚ + 1)
    for k = -kk : kk
      a = Ph[k + K + 1, j] * complex(Cr[i, k + K + 1, Δ], Ci[i, k + K + 1, Δ])
      if k < 0
        s₀ += (μⁿ[1 - k] * H[1 - k]) * a
        s₊ += (μⁿ[2 - k] * H[2K + 2 - k]) * a
        s₋ += (μⁿ[-k] * H[K + 1 - k]) * a
      elseif k == 0
        s₀ += H[1] * a
        s₊ += (μⁿ[2] * H[2K + 2]) * a
        s₋ += (conj(μⁿ[2]) * H[2K + 2]) * a
      else
        s₀ += (conj(μⁿ[k + 1]) * H[k + 1]) * a
        s₊ += (conj(μⁿ[k]) * H[K + 1 + k]) * a
        s₋ += (conj(μⁿ[k + 2]) * H[2K + 2 + k]) * a
      end
    end
    h = J / sqrt(P²)
    P̂² = P^2 / P²
    s = h * s₀
    e = h * P̂² * s₊
    ē = h * conj(P̂²) * s₋
    kS[p] = s
    g11[p] = 1.5 * s + (e + ē) / 4
    g22[p] = 1.5 * s - (e + ē) / 4
    g12[p] = (e - ē) * (-im / 4)
  end
end
