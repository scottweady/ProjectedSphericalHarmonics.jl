using SpecialFunctions: ellipe, ellipk
using LinearAlgebra: norm, Hermitian, isposdef
using MultiFloats: Float32x2

println("Testing domain operators...")

# Ellipse parameters
a, b = 1.5, 1
M = 32
m = 1 - (b/a)^2

γₑ = range(0, 2π, 128)[1:end-1] .|> θ -> a*cos(θ) + im*b*sin(θ)
for (label, Ω, tolσ, tolF) in [("angle", ellipse(a, b, M), 1e-9, 1e-11),
                               ("conformal", domain(γₑ, M; map=:conformal), 1e-3, 1e-7),
                               ("Winslow", domain(γₑ, M), 1e-7, 1e-11)]

  local x, y = real.(Ω.z), imag.(Ω.z)

  # Single layer for uniform charge
  σ = 𝒮⁻¹(1.0, Ω)
  local err = maximum(abs.(σ .* sqrt.(1 .- (x/a).^2 .- (y/b).^2) .- 2 / (b * ellipk(m))))
  check("  Max error in 𝒮⁻¹ for uniform charge ($label): ", err, tolσ)

  # Drag force on ellipse translating in x direction
  f = 𝒮_st⁻¹((1.0, 0.0), Ω)
  F = integral(f[1], Ω)
  Fex = 4π / (((2a^2 - b^2) * ellipk(m) - a^2 * ellipe(m)) / (a * (a^2 - b^2)))
  check("  Max error in drag force ($label): ", abs(F - Fex), tolF)

end

# Hypersingular operator on the ellipse: 𝒩[w_e] = −2κ₀E(m)/(πb), with w_e = √(1 − x²/a² − y²/b²) and κ₀ the disk's
# 𝒩[w] (Ω.w is w_e on the ellipse), and the circle a = b, the disk's operator on every mode
let κ₀ = -real(𝒩(disk(8).w, disk(8))[1])
  for (a, b) in ((1.5, 1.0), (4.0, 1.0))
    Ω = ellipse(a, b, 24)
    exact = -2κ₀ * ellipe(1 - (b / a)^2) / (π * b)
    check("  Max error in 𝒩[w_e] on the ellipse $a:$b: ", maximum(abs, 𝒩(Ω.w, Ω) .- exact) / abs(exact), 1e-10)
    check("  Max error in 𝒩⁻¹[1] on the ellipse $a:$b: ", maximum(abs, 𝒩⁻¹(1.0, Ω) .- Ω.w ./ exact) / abs(1 / exact), 1e-12)
  end
  Ω, D = ellipse(1.0, 1.0, 12), disk(12)
  odd = findall(vec(D.odd))
  check("  Ellipse K̂_N at a = b vs the disk's: ",
        maximum(abs, Ω.K̂_N - ProjectedSphericalHarmonics.Diagonal(D.K̂_N[odd])) / maximum(abs, D.K̂_N[odd]), 1e-13)
end

println("Testing transform matrices and the construction of conformal domains...")

const PSH = ProjectedSphericalHarmonics
relerr(A, B) = maximum(abs, A - B) / maximum(abs, B)

# psh_matrix and ipsh_matrix against the transforms, with Mℓ ≠ Mₘ
let D = disk(9, 6)
  u = exp.(D.z) .* (1 .+ abs2.(D.z))
  for parity in (:even, :odd)
    P, Q = psh_matrix(D; parity=parity), ipsh_matrix(D; parity=parity)
    û = psh(u, D; parity=parity)
    idx = findall(vec(getproperty(D, parity)))
    check("  psh_matrix vs psh ($parity): ", relerr(P * vec(u), vec(û)), 1e-13)
    check("  ipsh_matrix vs ipsh ($parity): ", relerr(Q[:, idx] * vec(û)[idx], vec(ipsh(û, D; parity=parity))), 1e-13)
  end
end

# The grid and coefficient operators that `domain` builds from the factors of the transforms, against the
# dense products Q Ŝ P and P K Q
let D = disk(9, 6)
  P, Q = psh_matrix(D), ipsh_matrix(D)
  Y, _ = PSH._psh_factors(D)
  dw = vec(D.dw)
  for parity in (:even, :odd)
    idx = findall(vec(getproperty(D, parity)))
    Ŝ = parity == :even ? PSH.laplace3d_angular_matrix(ϕ -> cos(ϕ) * sin(ϕ), D.Lspan, D.Mspan, idx) :
                          PSH.sparse(PSH.Diagonal(D.K̂_N[idx]))
    A = PSH._grid_operator(Ŝ, idx, Y, dw)
    check("  grid operator vs Q Ŝ P ($parity): ", relerr(A, Q[:, idx] * Ŝ * P[idx, :]), 1e-13)
    z = vec(D.z)
    K = A .* (1 .+ abs2.(z) .+ transpose(real.(z)))         # not of the form Q Ŝ P
    check("  coefficient operator vs P K Q ($parity): ", relerr(PSH._coefficient_operator(K, idx, Y, dw), P[idx, :] * K * Q[:, idx]), 1e-13)
  end
end

# A Domain factors each operator once; repeated solves reuse it
let θ = range(0, 2π, 129)[1:end-1]
  Ω = domain(1.5 .* cos.(θ) .+ im .* (sin.(θ) .+ 0.3 .* sin.(2θ)), 12)
  f = 𝒮_st⁻¹((1.0, 0.0), Ω)
  F = PSH.factorization(Ω, Ω.K̂_G)
  f2 = 𝒮_st⁻¹((1.0, 0.0), Ω)
  @test PSH.factorization(Ω, Ω.K̂_G) === F
  @test f2 == f
  u = 𝒮_st(f, Ω)
  check("  𝒮_st(𝒮_st⁻¹(u)) on a domain: ", max(maximum(abs, u[1] .- 1), maximum(abs, u[2])), 1e-10)
  σ = 𝒮⁻¹(1.0, Ω)
  check("  𝒮(𝒮⁻¹(1)) on a domain: ", maximum(abs, 𝒮(σ, Ω) .- 1), 1e-10)
end

# domain(γ, M; map=:conformal) builds its operators column by column without forming the grid operators, with the Stokes
# directions from the kernels e^{±2iϕ}/r. Against the dense construction: Q Ŝ P of the disk's operators
# times the smooth factors, with cos², sin cos, sin² of the direction rotated by the angle of the map
let θ = range(0, 2π, 129)[1:end-1], M = 8
  Ω = domain(1.5 .* cos.(θ) .+ im .* (sin.(θ) .+ 0.3 .* sin.(2θ)), M; map=:conformal)
  D = Ω.D
  even, odd = findall(vec(D.even)), findall(vec(D.odd))
  P, Q = psh_matrix(D), ipsh_matrix(D)
  ζ, z, z′ = vec(D.ζ), vec(Ω.z), vec(Ω.df.(D.ζ))
  m = (z .- transpose(z)) ./ (ζ .- transpose(ζ))
  m[PSH.diagind(m)] .= z′
  ρ, α = abs.(m), angle.(m)
  H = transpose(abs2.(z′)) ./ ρ
  A(Ŝ, idx) = Q[:, idx] * Ŝ * P[idx, :]
  ang(g) = A(PSH.laplace3d_angular_matrix(g, D.Lspan, D.Mspan, even), even)
  K_S = H .* A(PSH.Diagonal(D.K̂_S[even]), even)
  K_N = H ./ ρ.^2 .* A(PSH.Diagonal(D.K̂_N[odd]), odd)
  cc, sc, ss = ang(ϕ -> cos(ϕ)^2), ang(ϕ -> cos(ϕ) * sin(ϕ)), ang(ϕ -> sin(ϕ)^2)
  c, s = cos.(α), sin.(α)
  G11 = K_S .+ H .* (cc .* c.^2 .- 2 .* sc .* c .* s .+ ss .* s.^2)
  G12 = H .* (sc .* (c.^2 .- s.^2) .+ (cc .- ss) .* c .* s)
  G22 = K_S .+ H .* (cc .* s.^2 .+ 2 .* sc .* c .* s .+ ss .* c.^2)
  proj(K, idx) = P[idx, :] * K * Q[:, idx]
  check("  conformal K̂_S vs dense construction: ", relerr(Ω.K̂_S, proj(K_S, even)), 1e-12)
  check("  conformal K̂_N vs dense construction: ", relerr(Ω.K̂_N, proj(K_N, odd)), 1e-12)
  check("  conformal K̂_G vs dense construction: ",
        maximum(relerr(Ω.K̂_G[k...], proj(K, even)) for (k, K) in (((1, 1), G11), ((1, 2), G12), ((2, 2), G22))), 1e-12)
  # The grid operators, formed on access
  check("  conformal grid operators K_S, K_G vs dense construction: ",
        max(relerr(Ω.K_S, K_S), relerr(Ω.K_G[1, 1], G11), relerr(Ω.K_G[1, 2], G12), relerr(Ω.K_G[2, 2], G22)), 1e-10)
  @test Ω.K_G[2, 1] === Ω.K_G[1, 2] || Ω.K_G[2, 1] == Ω.K_G[1, 2]
end

# A reparametrized ellipse: the Winslow map is not affine, against the exact capacitance and drag
println("Testing Winslow maps against exact values...")
let a = 2.0, b = 0.5, t = 2π .* (0 : 255) ./ 256
  m = 1 - (b / a)^2
  Cex = 4π * a / ellipk(m)
  Fex = 4π / (((2a^2 - b^2) * ellipk(m) - a^2 * ellipe(m)) / (a * (a^2 - b^2)))
  caperr(Ω) = abs(integral(𝒮⁻¹(1.0, Ω), Ω) - Cex) / Cex
  dragerr(Ω) = abs(integral(𝒮_st⁻¹((1.0, 0.0), Ω)[1], Ω) - Fex) / Fex

  # The conformal map is off by ~40% here
  s = t .+ 0.2 .* sin.(2t)
  Ω = domain(a .* cos.(s) .+ im .* b .* sin.(s), 24)
  check("  Winslow capacitance, 4:1 ellipse, reparametrized, M = 24: ", caperr(Ω), 1e-11)
  check("  Winslow drag, 4:1 ellipse, reparametrized, M = 24: ", dragerr(Ω), 1e-10)
end

# Against the conformal map where that is accurate, and independent of the parametrization
let t = 2π .* (0 : 255) ./ 256, curve(s) = (1 + 0.15cos(3s)) * cis(s)
  cap(Ω) = integral(𝒮⁻¹(1.0, Ω), Ω)
  drag(Ω) = integral(𝒮_st⁻¹((1.0, 0.0), Ω)[1], Ω)
  Ωc, Ωw = domain(curve.(t), 32; map=:conformal), domain(curve.(t), 24)
  Ωw2 = domain(curve.(t .+ 0.2 .* sin.(t)), 24)
  check("  Winslow vs conformal, three-lobed capacitance: ", abs(cap(Ωw) - cap(Ωc)) / abs(cap(Ωc)), 1e-10)
  check("  Winslow vs conformal, three-lobed drag: ", abs(drag(Ωw) - drag(Ωc)) / abs(drag(Ωc)), 1e-10)
  check("  Winslow, two parametrizations, three-lobed capacitance: ", abs(cap(Ωw2) - cap(Ωw)) / abs(cap(Ωw)), 1e-10)
end

# The removed harmonic map warns and falls back to the Winslow map; an unknown map is an error
let t = 2π .* (0 : 63) ./ 64
  Ω = @test_logs (:warn, r"deprecated") domain(cis.(t), 8; map=:harmonic)
  @test getfield(Ω, :K_S).map isa PSH._InverseDD
  @test_throws ArgumentError domain(cis.(t), 8; map=:mobius)
end

# Winslow maps: the inverse map is harmonic, one-to-one for non-convex shapes
println("Testing Winslow maps...")
let t = 2π .* (0 : 255) ./ 256
  cap(Ω) = integral(𝒮⁻¹(1.0, Ω), Ω)
  drag(Ω) = integral(𝒮_st⁻¹((1.0, 0.0), Ω)[1], Ω)
  torque(Ω) = (x = real.(Ω.z); y = imag.(Ω.z); f = 𝒮_st⁻¹((-y, x), Ω); integral(-y .* f[1] .+ x .* f[2], Ω))

  # The map: its derivatives, and its mean-value divided differences
  pinwheel(s) = (r = 1 + 0.3cos(5s); r * cis(s + 0.6(r - 1)))
  F = PSH.winslowmap(pinwheel.(t))
  check("  Winslow map reproduces the boundary: ", maximum(abs.(F(cis.(t)) .- pinwheel.(t))), 1e-8)
  x, h = 0.6 + 0.3im, 1e-5
  fdx, fdy = (F(x + h) - F(x - h)) / 2h, (F(x + im * h) - F(x - im * h)) / 2h
  a, b = PSH._derivatives(F, [x])
  check("  Winslow map ∂F, ∂̄F vs finite differences: ", max(abs(a[1] - (fdx - im * fdy) / 2), abs(b[1] - (fdx + im * fdy) / 2)), 1e-8)
  ζ = vec(disk(6).ζ); P, Q = PSH._mean_value_tables(F, ζ); Fζ = F(ζ)
  check("  Winslow mean values: F(ζ) - F(η) = PΔζ + Q conj(Δζ): ",
        maximum(abs(Fζ[p] - Fζ[q] - (P[p, q] * (ζ[p] - ζ[q]) + Q[p, q] * conj(ζ[p] - ζ[q]))) for p in eachindex(ζ), q in eachindex(ζ)), 1e-8)
  # The divided differences of the harmonic inverse, used for the grid operators: the same identity, and ∂F, ∂̄F on the diagonal
  dd = PSH._InverseDD(F, Fζ); a, b = PSH._derivatives(F, ζ)
  PQ = [PSH._divdiff(dd, p, q, ζ[p], ζ[q], nothing) for p in eachindex(ζ), q in eachindex(ζ)]
  check("  Winslow inverse divided differences: F(ζ) - F(η) = PΔζ + Q conj(Δζ): ",
        maximum(abs(Fζ[p] - Fζ[q] - (PQ[p, q][1] * (ζ[p] - ζ[q]) + PQ[p, q][2] * conj(ζ[p] - ζ[q]))) for p in eachindex(ζ), q in eachindex(ζ)), 1e-12)
  check("  Winslow inverse divided differences on the diagonal: ",
        maximum(max(abs(PQ[p, p][1] - a[p]), abs(PQ[p, p][2] - b[p])) / abs(a[p]) for p in eachindex(ζ)), 1e-11)

  # 4:1 ellipse sampled as a cos t + i b sin t: the Winslow map is affine, the operators those of `ellipse`
  Ω, Ωe = domain(2 .* cos.(t) .+ 0.5im .* sin.(t), 12; map=:winslow), ellipse(2.0, 0.5, 12)
  check("  Winslow K̂_S, K̂_G vs ellipse (4:1): ", max(relerr(Ω.K̂_S, Ωe.K̂_S), maximum(relerr(Ω.K̂_G[k], Ωe.K̂_G[k]) for k in eachindex(Ωe.K̂_G))), 1e-10)

  # The bean, M = 16 against M = 24
  bean(s) = (1.2cos(s) - 0.15cos(2s)) + im * (0.8sin(s) + 0.45sin(s)^2 * (1 - cos(s)))
  Ωw, Ωr = domain(bean.(t), 16), domain(bean.(t), 24)
  check("  Winslow bean capacitance, M = 16 vs M = 24: ", abs(cap(Ωw) - cap(Ωr)) / abs(cap(Ωr)), 1e-8)
  check("  Winslow bean drag, M = 16 vs M = 24: ", abs(drag(Ωw) - drag(Ωr)) / abs(drag(Ωr)), 1e-8)

  # A chiral pinwheel: against M = 32 (capacitance, drag, torque)
  # The default map is the Winslow map
  @test getfield(domain(bean.(t), 12), :K_S).map isa PSH._InverseDD
  Ω = domain(pinwheel.(t), 24; map=:winslow)
  ref = (8.7611126079, 5.8769088666, 7.9022226086)
  check("  Winslow pinwheel, M = 24 vs M = 32: ",
        maximum(abs.((cap(Ω), drag(Ω), torque(Ω)) .- ref) ./ ref), 1e-5)

  # GMRES preconditioned by the disk's operator, against the LU factorization
  Ω = domain(pinwheel.(t), 16)
  f = exp.(real.(Ω.z)) .+ 0im
  u = (real.(Ω.z) .+ 0im, 1 .+ 0 .* Ω.z)
  σg, σl = 𝒮⁻¹(f, Ω; method=:gmres), 𝒮⁻¹(f, Ω)
  check("  𝒮⁻¹ by GMRES vs LU (pinwheel): ", maximum(abs.(σg .- σl)) / maximum(abs.(σl)), 1e-10)
  Fg, Fl = 𝒮_st⁻¹(u, Ω; method=:gmres), 𝒮_st⁻¹(u, Ω)
  check("  𝒮_st⁻¹ by GMRES vs LU (pinwheel): ",
        maximum(maximum(abs.(Fg[k] .- Fl[k])) for k = 1 : 2) / maximum(abs.(Fl[1])), 1e-10)
  @test_throws ArgumentError 𝒮⁻¹(f, Ω; method=:cholesky)

  # hermitian = true: the unknown wσJ, Hermitian positive definite operators factored in place by Cholesky
  Ωh = domain(pinwheel.(t), 16; hermitian=true)
  # the arrays as assembled (both triangles of K̂_S and of the diagonal blocks of K̂_G; the lower-left block is not written)
  A, AG, n = copy(Ωh.K̂_S.A), copy(Ωh.K̂_G[1, 1].op.A), size(Ωh.K̂_S, 1)
  A11, A22 = AG[1 : n, 1 : n], AG[n + 1 : 2n, n + 1 : 2n]
  check("  hermitian K̂_S and the diagonal blocks of K̂_G are Hermitian: ",
        maximum(norm(B - B') / norm(B) for B in (A, A11, A22)), 1e-13)
  @test isposdef(Hermitian(A, :U)) && isposdef(Hermitian(AG, :U))
  Sσ, Sf = 𝒮(σl, Ωh), 𝒮_st(Fl, Ωh)                    # products before the factorization
  σh, Fh = 𝒮⁻¹(f, Ωh), 𝒮_st⁻¹(u, Ωh)
  @test Ωh.K̂_S.factored && Ωh.K̂_G[1, 1].op.factored
  check("  hermitian 𝒮, 𝒮_st before vs after factoring in place: ",
        max(relerr(𝒮(σl, Ωh), Sσ), maximum(relerr(𝒮_st(Fl, Ωh)[k], Sf[k]) for k = 1 : 2)), 1e-13)
  check("  hermitian 𝒮⁻¹ vs default (charge): ", abs(integral(σh, Ωh) / integral(σl, Ω) - 1), 1e-6)
  check("  hermitian 𝒮⁻¹ by GMRES vs Cholesky: ", relerr(𝒮⁻¹(f, Ωh; method=:gmres), σh), 1e-10)
  check("  hermitian 𝒮_st⁻¹ by GMRES vs Cholesky: ",
        maximum(relerr(𝒮_st⁻¹(u, Ωh; method=:gmres)[k], Fh[k]) for k = 1 : 2), 1e-10)
  check("  hermitian 𝒮_st blocks vs the whole operator: ",
        relerr(𝒮_st(1, 1, Fh[1], Ωh) .+ 𝒮_st(1, 2, Fh[2], Ωh), 𝒮_st(Fh, Ωh)[1]), 1e-13)
  Ωh = domain(pinwheel.(t), 24; hermitian=true)
  check("  hermitian pinwheel, M = 24 vs M = 32: ", maximum(abs.((cap(Ωh), drag(Ωh), torque(Ωh)) .- ref) ./ ref), 1e-5)
  Ω, Ωh = domain(pinwheel.(t), 12), domain(pinwheel.(t), 12; hermitian=true)
  F2 = [[1.0, 0.5, 0.1], [-0.3, 0.2, 0.0]]
  _, U = suspension_mobility_solve([0.0im, 3.0 + 1.0im], [0.0, 0.7], nothing, nothing, F2, Ω; eps=1e-10, gmrestol=1e-10)
  _, Uh = suspension_mobility_solve([0.0im, 3.0 + 1.0im], [0.0, 0.7], nothing, nothing, F2, Ωh; eps=1e-10, gmrestol=1e-10)
  check("  hermitian suspension of two pinwheels vs default: ", relerr(reduce(vcat, Uh), reduce(vcat, U)), 1e-4)
  @test_throws ArgumentError domain(pinwheel.(t), 8; map=:conformal, hermitian=true)

  # operators = :laplace: K̂_S alone, the same as built with K̂_G, in both forms. The dumbbell has |μ| close to 1, so
  # its lines take long recurrences (and some the pair-by-pair path)
  dumbbell(s) = 2cos(s) + im * sin(s) * (0.05 + 3cos(s)^6)
  for (name, γ) in (("pinwheel", pinwheel), ("dumbbell", dumbbell))
    Ωa, Ωl = domain(γ.(t), 20), domain(γ.(t), 20; operators=:laplace)
    check("  operators = :laplace, $name K̂_S vs :all: ", relerr(Ωl.K̂_S, Ωa.K̂_S), 1e-14)
    @test Ωl.K̂_G === nothing && Ωl.K_G === nothing
    Ha, Hl = domain(γ.(t), 20; hermitian=true), domain(γ.(t), 20; hermitian=true, operators=:laplace)
    check("  operators = :laplace, $name hermitian K̂_S vs :all: ", relerr(Matrix(Hl.K̂_S), Matrix(Ha.K̂_S)), 1e-14)
    check("  operators = :laplace, $name capacitance, hermitian vs default: ", abs(cap(Hl) / cap(Ωl) - 1), 1e-6)
  end
  # The normalization of H⁺, H⁻ through H⁰: from the H scaled by 1/a, 1/b, 1/c (as the recurrence gives them), the
  # scales b and c, also at the zero of H⁺₀ (s ≈ 0.83)
  let K = 8
    err = 0.0
    for s in (0.0, 0.3, 0.69, 0.8, 0.83, 0.9), (a, b, c) in ((1.0, 1.0, 1.0), (3.0, -2.0, 0.5))
      H = PSH._harmonic_H(K, s)
      c₊, c₋ = PSH._plus_minus_scale(a, s, H[1] / a, H[2] / a, H[3] / a, H[K + 2] / b, H[K + 3] / b,
                                     H[2K + 2] / c, H[2K + 3] / c)
      err = max(err, abs(c₊ / b - 1), abs(c₋ / c - 1))
    end
    check("  H⁺, H⁻ normalized through H⁰: ", err, 1e-13)
  end
  # The start of the recurrences: the ratios Hₙ₊₁/Hₙ of the table against Miller's algorithm in BigFloat, and the
  # operators of the dumbbell (|μ| up to 0.95, the sums reaching K) against those started by Miller's algorithm only
  let S = PSH._StartTable(32, log(1e-17), 0.9)
    err = 0.0
    for s in range(S.sa, S.sb, 9), f = 1 : 3
      r = setprecision(() -> PSH._start_ratio(big(s), S.N, f), BigFloat, 128)
      err = max(err, Float64(abs(PSH._start_eval(S.c, size(S.c, 1), S.α, S.β, s, f, (PSH._START_P[f] - S.N) / (S.N + 1)) / r - 1)))
    end
    check("  start of the recurrences, table vs BigFloat: ", err, 1e-15)
    Ω₁ = domain(dumbbell.(t), 20)
    Ω₀ = try
      PSH._PAIR_START[] = false
      domain(dumbbell.(t), 20)
    finally
      PSH._PAIR_START[] = true
    end
    check("  start of the recurrences, dumbbell K̂_S, K̂_G vs Miller's: ",
          max(relerr(Ω₁.K̂_S, Ω₀.K̂_S), maximum(relerr(Ω₁.K̂_G[k], Ω₀.K̂_G[k]) for k in eachindex(Ω₀.K̂_G))), 1e-13)
    # H⁺ from H⁰ upwards against its own backward recurrence
    Ω₂ = try
      PSH._HPLUS_UP[] = false
      domain(dumbbell.(t), 20)
    finally
      PSH._HPLUS_UP[] = true
    end
    check("  H⁺ from H⁰, dumbbell K̂_G vs its recurrence: ",
          maximum(relerr(Ω₁.K̂_G[k], Ω₂.K̂_G[k]) for k in eachindex(Ω₂.K̂_G)), 1e-12)
  end
  # The phases e^{2πi m/N} with the angle reduced exactly, for m up to 2K Nθ
  let Nθ = 257
    err = setprecision(BigFloat, 128) do
      maximum(Float64(abs(PSH._cis_frac(2k * (j - 1), Nθ) - cispi(big(4) * k * (j - 1) / Nθ)))
              for k = -128 : 128, j = 1 : Nθ)
    end
    check("  phases e^{2ikθⱼ} (M = 128): ", err, 4e-16)
  end
  # The kernels pair by pair (`_pair_kernel!`, KernelAbstractions on the CPU): in Float64 the operators of the default
  # build, in Float32 to its rounding
  blk(A) = [A[1, 1] A[1, 2]; A[2, 1] A[2, 2]]
  for (name, γ) in (("pinwheel", pinwheel), ("dumbbell", dumbbell))
    Ω₀ = domain(γ.(t), 20)
    Ω₁, Ω₂ = domain(γ.(t), 20; backend=PSH.KA.CPU()), domain(γ.(t), 20; precision=Float32)
    check("  pair kernel in Float64, $name K̂_S, K̂_G vs default: ",
          max(relerr(Ω₁.K̂_S, Ω₀.K̂_S), relerr(blk(Ω₁.K̂_G), blk(Ω₀.K̂_G))), 1e-12)
    check("  pair kernel in Float32, $name K̂_S, K̂_G vs default: ",
          max(relerr(Ω₂.K̂_S, Ω₀.K̂_S), relerr(blk(Ω₂.K̂_G), blk(Ω₀.K̂_G))), 2e-6)
    check("  pair kernel in Float32, $name capacitance: ", abs(cap(Ω₂) / cap(Ω₀) - 1), 2e-7)
  end
  Ωl, Ωh = domain(pinwheel.(t), 16; operators=:laplace), domain(pinwheel.(t), 16; hermitian=true)
  check("  pair kernel in Float64, :laplace and hermitian: ",
        max(relerr(domain(pinwheel.(t), 16; operators=:laplace, backend=PSH.KA.CPU()).K̂_S, Ωl.K̂_S),
            relerr(Matrix(domain(pinwheel.(t), 16; hermitian=true, backend=PSH.KA.CPU()).K̂_S), Matrix(Ωh.K̂_S))), 1e-12)
  # in a double-word type of Float32 (MultiFloats' Float32x2, about 47 bits): near Float64
  for (name, γ) in (("pinwheel", pinwheel), ("dumbbell", dumbbell))
    Ω₀, Ω₃ = domain(γ.(t), 16), domain(γ.(t), 16; precision=Float32x2)
    check("  pair kernel in Float32x2, $name K̂_S, K̂_G vs default: ",
          max(relerr(Ω₃.K̂_S, Ω₀.K̂_S), relerr(blk(Ω₃.K̂_G), blk(Ω₀.K̂_G))), 1e-12)
  end
  # the transforms on the device (`_domain_operators_device`, used on GPUs), here on the CPU backend
  let γ = PSH.boundary_samples(dumbbell.(t)), Ω₀ = domain(γ, 16)
    for (T, tol) in ((Float64, 1e-12), (Float32, 2e-6))
      Ω = PSH._winslow_domain(γ, 16, 16; pairs=(T, PSH.KA.CPU()), transforms=:device)
      check("  device transforms in $T (CPU backend), dumbbell K̂_S, K̂_G vs default: ",
            max(relerr(Ω.K̂_S, Ω₀.K̂_S), relerr(blk(Ω.K̂_G), blk(Ω₀.K̂_G))), tol)
    end
    # some of the columns of each ring made on the host (`_host_columns!`): a fixed number, or balanced on the times
    for (T, tol) in ((Float64, 1e-12), (Float32, 2e-6)), host in (5, :auto)
      Ω = PSH._winslow_domain(γ, 16, 16; pairs=(T, PSH.KA.CPU()), transforms=:device, host_columns=host)
      check("  host columns ($host) with device transforms in $T (CPU backend), dumbbell K̂_S, K̂_G vs default: ",
            max(relerr(Ω.K̂_S, Ω₀.K̂_S), relerr(blk(Ω.K̂_G), blk(Ω₀.K̂_G))), tol)
    end
    let Ω = PSH._winslow_domain(γ, 16, 16; stokes=false, hermitian=true, pairs=(Float64, PSH.KA.CPU()),
                                transforms=:device, host_columns=7),
        Ωh = domain(γ, 16; operators=:laplace, hermitian=true)
      check("  host columns, :laplace and hermitian, K̂_S vs default: ", relerr(Matrix(Ω.K̂_S), Matrix(Ωh.K̂_S)), 1e-12)
    end
    @test_throws ArgumentError PSH._winslow_domain(γ, 8, 8; pairs=(Float32, PSH.KA.CPU()), transforms=:host,
                                                   host_columns=3)
  end
  @test_throws ArgumentError domain(pinwheel.(t), 8; precision=Float16)
  @test_throws ArgumentError domain(pinwheel.(t), 8; map=:conformal, precision=Float32)
  @test_throws ArgumentError domain(pinwheel.(t), 8; operators=:stokes)
  @test_throws ArgumentError domain(pinwheel.(t), 8; map=:conformal, operators=:laplace)

  # The curve as a function, or with its endpoint repeated: the same samples as γ(t), t = 2πj/N
  star(s) = (1 + 0.2cos(5s)) * cis(s)
  g = PSH.boundary_samples(star)
  @test length(g) == 64
  @test g ≈ star.(2π .* (0 : 63) ./ 64)
  @test (@test_logs (:warn, r"repeats the first") PSH.boundary_samples(star.(range(0, 2π, 257)))) ≈ star.(t)
  @test (@test_logs PSH.boundary_samples(star.(t))) == star.(t)
  Ωf, Ωv = domain(star, 8), domain(star.(2π .* (0 : 63) ./ 64), 8)
  check("  domain from a function vs from its samples: ", relerr(Ωf.K̂_S, Ωv.K̂_S), 1e-13)
  Ωd = @test_logs (:warn, r"repeats the first") domain(star.(range(0, 2π, 257)), 8)
  check("  domain with a repeated endpoint vs without: ", maximum(abs.(Ωd.z .- domain(star.(t), 8).z)), 1e-12)
end
