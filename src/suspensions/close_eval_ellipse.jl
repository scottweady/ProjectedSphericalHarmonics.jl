#=
Close evaluation for disks and ellipses (`EllipseGeometry`; a disk is the ellipse a = b = 1).

For a target x outside ellipse j, set ξ = diag(1/a, 1/b) Q(θⱼ)ᵀ (x - xcmⱼ) = r e^{iϑ}, r > 1. In the source body
frame the velocity due to f = f̃/ω, with f̃ the (even) PSH coefficients, is

    u(x) = Σ_{ℓ,m} Σ_{n even} Â_n f̃_ℓ^m ψ_ℓ^{m,n}(ξ),

with ψ_ℓ^{m,n} the closed form of close_eval.jl and Â_n the Fourier coefficients of A₀ (see `EllipseGeometry`).
=#

"""
    exterior_map(geom, Ω, ξ)

Dense map from the even PSH coefficients [f̃ₓ[even]; f̃ᵧ[even]] of f·ω on an ellipse to
the velocity (ux; uy) at points ξ outside the unit disk, in normalized coordinates
ξ = Re(z)/a + i Im(z)/b of the ellipse's body frame. The velocity is in the body frame.

# Arguments
- `geom` : `EllipseGeometry` of the source ellipse
- `Ω`    : domain discretization (provides the PSH modes)
- `ξ`    : complex vector of normalized target points, |ξ| > 1

# Returns
- complex matrix of size (2 length(ξ)) × (2 length(Ω.idx_even))
"""
function exterior_map(geom::EllipseGeometry, Ω, ξ::AbstractVector)

  ns, (Â11, Â12, Â22) = geom.ns, geom.Â
  L, Mₘ = Ω.Mℓ, Ω.Mₘ
  nmax = maximum(ns)
  kmax = Mₘ + nmax

  CI = CartesianIndices(Ω.shp)
  modes = [(Ω.Lspan[CI[ci][1]], Ω.Mspan[CI[ci][2]]) for ci in Ω.idx_even]
  pre   = [sqrt(π) / 4 * (-1)^((l - m) ÷ 2) * _yrim(l, m) for (l, m) in modes]
  Ne, Nt = length(modes), length(ξ)

  T = zeros(ComplexF64, 2Nt, 2Ne)

  Threads.@threads for t in 1 : Nt

    r, ϑ = abs(ξ[t]), angle(ξ[t])
    G = exterior_radial_table(L, kmax, r)

    # χ_M e^{iMϑ} for M = -kmax, …, kmax
    E = [_χ(M) * cis(M * ϑ) for M in -kmax : kmax]

    for (p, (l, m)) in enumerate(modes)
      s11 = s12 = s22 = zero(ComplexF64)
      for (q, n) in enumerate(ns)
        M = m + n
        ψ = E[M + kmax + 1] * G[l + 1, abs(M) + 1]
        s11 += Â11[q] * ψ
        s12 += Â12[q] * ψ
        s22 += Â22[q] * ψ
      end
      T[t, p]           = pre[p] * s11
      T[t, Ne + p]      = pre[p] * s12
      T[Nt + t, p]      = pre[p] * s12
      T[Nt + t, Ne + p] = pre[p] * s22
    end

  end

  return T

end

function close_eval_plan(geom::EllipseGeometry, xcm, θcm, Ω; close_radius=CLOSE_RADIUS)

  a, b = geom.a, geom.b
  R = max(a, b)
  δ = close_radius * 2π / (2Ω.Mₘ + 1) * R / min(a, b)
  zb = vec(Ω.z)

  return _close_eval_pairs(xcm, R * (2 + δ)) do i, j
    z = cis(-θcm[j]) .* (xcm[i] .+ cis(θcm[i]) .* zb .- xcm[j])
    ξ = real.(z) ./ a .+ im .* imag.(z) ./ b
    any(abs.(ξ) .<= 1) && return :overlap
    tidx = findall(abs.(ξ) .< 1 + δ)
    isempty(tidx) && return nothing
    CloseEvalPair(i, j, tidx, exterior_map(geom, Ω, ξ[tidx]))
  end

end
