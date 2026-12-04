# The data behind the figures of the Examples page (docs/src/examples.md), as CSV files data/ex_*.csv (plot_figures.py
# reads them). Each section reruns one script of examples/ at its settings, plus a sweep in the resolution where the
# figure shows convergence (about 2 minutes in all).
#   julia -t 8 --project=docs docs/figures/make_examples_data.jl          (from the package root)
using ProjectedSphericalHarmonics, LinearAlgebra, Printf
using SpecialFunctions: ellipk, ellipe

const DATA = joinpath(@__DIR__, "data")
mkpath(DATA)
cell(v) = v isa AbstractString ? "\"" * v * "\"" : string(v)
csv(name, header, rows) = open(joinpath(DATA, name), "w") do io
    println(io, join(header, ","))
    for r in rows
        println(io, join(cell.(r), ","))
    end
    println("wrote data/", name, " (", length(rows), " rows)")
end
T0 = time()

# A field with PSH coefficients ĉ (on the Disk D) on a polar grid of the reference disk, nr radii from 0 to 1 and nθ
# angles, written θ-major with the mapped points z = f(ζ) (f = identity on the disk)
function polar_rows(ĉ, D, f=identity; nr=41, nθ=181, parity=:even)
    ζ = [r * cis(θ) for θ in range(0, 2π, length=nθ) for r in range(0, 1, length=nr)]
    u = real.(ipsh(ĉ, D, ζ; parity=parity))
    [(real(f(z)), imag(f(z)), abs(z), mod(angle(z), 2π), u[k]) for (k, z) in enumerate(ζ)]
end
const POLAR = ("x", "y", "r", "theta", "value")

# ---- eigenfunctions.jl: 𝒮[y/w] = (λ/4) y and 𝒮⁻¹[y] = (4/λ) y/w for y = y_5^3, disk(64, 16) -------------------------
t0 = time()
D = disk(64, 16)
l, m = 5, 3
u = ylm(l, m, D.ζ)
eS = abs.(𝒮(u ./ D.w, D) .- λlm(l, m) .* u ./ 4)
eSi = abs.(𝒮⁻¹(u, D) .- (4 / λlm(l, m)) .* u ./ D.w)
csv("ex_eig_field.csv", POLAR, polar_rows(psh(u, D), D))
csv("ex_eig_error.csv", ("r", "theta", "w", "u", "err_S", "err_Sinv"),
    [(D.r[i], D.θ[j], D.w[i, j], abs(u[i, j]), eS[i, j], eSi[i, j]) for i in axes(u, 1), j in axes(u, 2)])
@printf("eigenfunctions: %.0f s\n", time() - t0)

# ---- poisson.jl: Δu = -1, u = 0 on the rim; and a manufactured u = eˣ sin y + cos(2x + y); error in M --------------
t0 = time()
uex(z) = exp(real(z)) * sin(imag(z)) + cos(2real(z) + imag(z))
D = disk(64, 16)
csv("ex_poisson_field1.csv", POLAR, polar_rows(psh(Δ⁻¹(-1, 0, D), D), D))
D = disk(32)
csv("ex_poisson_field2.csv", POLAR,
    polar_rows(psh(Δ⁻¹(-5 .* cos.(2 .* real.(D.z) .+ imag.(D.z)), uex.(cis.(D.θ)), D), D), D))
rows = []
for M in 4:2:32
    local D = disk(M)
    u1 = Δ⁻¹(-1, 0, D)
    push!(rows, (M, "f = -1", maximum(abs.(u1 .- 0.25 .* (1 .- abs2.(D.ζ)))) / 0.25))
    u2 = Δ⁻¹(-5 .* cos.(2 .* real.(D.z) .+ imag.(D.z)), uex.(cis.(D.θ)), D)
    push!(rows, (M, "manufactured", maximum(abs.(u2 .- uex.(D.z))) / maximum(abs.(uex.(D.z)))))
end
csv("ex_poisson_conv.csv", ("M", "case", "error"), rows)
@printf("poisson: %.0f s\n", time() - t0)

# ---- stokes.jl: force densities of a disk, disk(128, 64), at the nodes of the rays θ = 0 and π (in-plane, and
# broadside, along x) and θ = ±π/2 (tilting about x, along y) ---------------------------------------------------
t0 = time()
D = disk(128, 64)
x, y = real.(D.ζ), imag.(D.ζ)
fT = 𝒮_st⁻¹((1.0, 0.0), D)[1]
fR = 𝒮_st⁻¹((-y, x), D)
fB = 𝒮_st⁻¹((0.0, 0.0, 1.0), D; μ=1.0)[3]
fX = 𝒮_st⁻¹((0.0, 0.0, y), D; μ=1.0)[3]
# closed forms: 8/(3πw), (4/π) x/w, 8/(πw) and (16/π) y/w (the totals 16/3, 16/3, 16 and 32/3)
exact = Dict("translating, f_x" => (z, w) -> 8 / (3π * w), "rotating, f_y" => (z, w) -> 4real(z) / (π * w),
             "broadside, f_z" => (z, w) -> 8 / (π * w), "tilting, f_z" => (z, w) -> 16imag(z) / (π * w))
ray(θ) = argmin(abs.(cis.(D.θ[1, :]) .- cis(θ)))      # the nearest node angle (2Mθ + 1 = 129 angles: none at π)
rows = []
for (case, f, θs) in (("translating, f_x", fT, (0.0, π)), ("rotating, f_y", fR[2], (0.0, π)),
                      ("broadside, f_z", fB, (0.0, π)), ("tilting, f_z", fX, (π / 2, 3π / 2)))
    for (sgn, θ) in zip((1, -1), θs), i in axes(D.ζ, 1)
        j = ray(θ)
        push!(rows, (case, sgn * D.r[i], real(f[i, j]), exact[case](D.ζ[i, j], D.w[i, j])))
    end
end
csv("ex_stokes_profile.csv", ("case", "s", "f", "exact"), rows)
@printf("stokes: %.0f s\n", time() - t0)

# ---- ellipse.jl: a = 1.5, b = 1, by ellipse(a, b, M) and domain(γ, M) from 127 samples; pointwise error of 𝒮⁻¹(1)
# at M = 32 and both errors in M ---------------------------------------------------------------------------------------
t0 = time()
a, b = 1.5, 1.0
σex = 2 / (b * ellipk(1 - (b / a)^2))
mm = 1 - (b / a)^2
Fex = 4π / (((2a^2 - b^2) * ellipk(mm) - a^2 * ellipe(mm)) / (a * (a^2 - b^2)))
ωe(z) = sqrt(max(1 - (real(z) / a)^2 - (imag(z) / b)^2, 0.0))
θ = range(0, 2π, 128)[1:end-1]
γ = a .* cos.(θ) .+ im .* b .* sin.(θ)
Ω = domain(γ, 32)
σ = real.(𝒮⁻¹(1.0, Ω))
csv("ex_ellipse_nodes.csv", ("x", "y", "err"),
    [(real(Ω.z[k]), imag(Ω.z[k]), abs(σ[k] * ωe(Ω.z[k]) - σex) / σex) for k in eachindex(Ω.z)])
rows = []
for M in 4:4:40, (kind, mk) in (("ellipse", M -> ellipse(a, b, M)), ("domain", M -> domain(γ, M)))
    kind == "domain" && M > 36 && continue
    local Ω = mk(M)
    local σ = real.(𝒮⁻¹(1.0, Ω))
    push!(rows, (M, kind, "density", maximum(abs.(σ .* ωe.(Ω.z) .- σex)) / σex))
    push!(rows, (M, kind, "drag", abs(real(integral(𝒮_st⁻¹((1.0, 0.0), Ω)[1], Ω)) - Fex) / Fex))
end
csv("ex_ellipse_conv.csv", ("M", "map", "quantity", "error"), rows)
@printf("ellipse: %.0f s\n", time() - t0)

# ---- pinwheel.jl: the grid of domain(γ, 24), the charge density, and the capacitance in M ---------------------------
t0 = time()
rp(s) = 1 + 0.3cos(5s)
pinwheel(s) = rp(s) * cis(s + 0.6(rp(s) - 1))
t = 2π .* (0:255) ./ 256
capacitance(Ω) = real(integral(𝒮⁻¹(1.0, Ω), Ω))
Ms = (8, 12, 16, 20, 24)
Ωs = [domain(pinwheel.(t), M) for M in Ms]
C = capacitance.(Ωs)
c2 = capacitance(domain(pinwheel.(t .+ 0.1 .* sin.(t)), Ms[end]))
csv("ex_pinwheel_conv.csv", ("M", "case", "capacitance", "difference"),
    vcat([(M, "refinement", c, abs(c - C[end]) / C[end]) for (M, c) in zip(Ms, C)],
         [(Ms[end], "second parametrization", c2, abs(c2 - C[end]) / C[end])]))
Ω = Ωs[end]
rows = []                                        # images of the circles |ζ| = r and the rays arg ζ = θ
for (k, r) in enumerate(range(0.1, 1, length=10)), s in range(0, 2π, length=241)
    z = Ω.f(r * cis(s)); push!(rows, ("circle", k, real(z), imag(z)))
end
for k in 0:39, r in range(0, 1, length=61)
    z = Ω.f(r * cis(2π * k / 40)); push!(rows, ("ray", k, real(z), imag(z)))
end
csv("ex_pinwheel_grid.csv", ("kind", "id", "x", "y"), rows)
σ = 𝒮⁻¹(1.0, Ω)
csv("ex_pinwheel_field.csv", POLAR, polar_rows(psh(σ .* Ω.w, Ω), Ω.D, Ω.f; nr=41, nθ=361))
@printf("pinwheel: %.0f s\n", time() - t0)

# ---- concentration.jl: σ + 2β 𝒮[σ] = 2β by GMRES, disk(128, 64): profiles along a ray; against β, the value at the
# innermost node (r = 0.013) and the total charge Q, against the limit 𝒮⁻¹[1] (Q = 8) --------------------------------
t0 = time()
D = disk(128, 64)
σ₀ = 𝒮⁻¹(1, D)
prof = [("β → ∞", D.r[i], real(σ₀[i, 1])) for i in axes(D.ζ, 1)]
diff = []
for β in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
    L̂!(b̂, σ̂) = (σ̂ = reshape(σ̂, size(D.ζ)); b̂ .= vec(σ̂ + 2β * D.K̂_S .* psh(ipsh(σ̂, D) .* D.w, D)))
    log, io = mktemp()
    σ̂ = redirect_stdout(() -> gmres(L̂!, psh(ComplexF64(2β), D)), io)
    close(io)
    its = parse(Int, match(r"in (\d+) iterations", read(log, String)).captures[1]); rm(log)
    local σ = real.(ipsh(σ̂, D))
    β in (0.1, 1.0, 10.0, 100.0) && append!(prof, [(@sprintf("β = %g", β), D.r[i], σ[i, 1]) for i in axes(D.ζ, 1)])
    push!(diff, (β, σ[1] - real(σ₀[1]), real(sum(σ .* D.dζ)), its))
end
csv("ex_conc_profile.csv", ("case", "r", "sigma"), prof)
csv("ex_conc_diff.csv", ("beta", "center_difference", "charge", "iterations"), diff)
@printf("concentration: %.0f s\n", time() - t0)

# ---- microbial_droplet.jl: the growth rates σₘ, m = 0..8, disk(32), against the closed form for m ≥ 2 -----------------
t0 = time()
Ra, β, γ = 1, 1, 0
D = disk(32)
σ₀ = 2β
f₀ = (γ / 2β) * σ₀ .+ (Ra / 16) * 𝒱(σ₀, D)
p₀ = -𝒩⁻¹(f₀, D)
ψ₀ = 𝒮(p₀, D) .+ (Ra / 16) * ℬ(σ₀, D)
U₀ = -∂n(ψ₀, D)
rows = []
for m in 0:8
    f₁ = δ𝒩(p₀, m, D) .+ (Ra / 16) * δ𝒱(σ₀, m, D)
    p₁ = -𝒩⁻¹(f₁, D)
    ψ₁ = 𝒮(p₁, D) .+ δ𝒮(p₀, m, D) .+ (Ra / 16) * δℬ(σ₀, m, D)
    U₁ = -(m + 1) * U₀ .- ∂n(ψ₁, D)
    σb = m >= 2 ? (β * Ra / 96) * (m * λlm(1, 0) * λlm(m, m) / 4 - 9 / (2 * (m - 1) * (2m + 1))) : NaN
    push!(rows, (m, real(U₁[1]), σb))
end
csv("ex_droplet_rates.csv", ("m", "computed", "closed_form"), rows)
@printf("microbial droplet: %.0f s\n", time() - t0)
@printf("total: %.0f s\n", time() - T0)
