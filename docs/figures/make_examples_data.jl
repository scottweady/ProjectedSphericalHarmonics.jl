# The data behind the figures of the Examples page (docs/src/examples.md), as CSV files data/ex_*.csv (plot_figures.py
# reads them). Each section reruns one script of examples/ at its settings, plus a sweep in the resolution where the
# figure shows convergence (about 2 minutes in all).
#   julia -t 8 --project=docs docs/figures/make_examples_data.jl          (from the package root)
using ProjectedSphericalHarmonics, LinearAlgebra, Printf, Random
using SpecialFunctions: ellipk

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

# ---- stokes.jl: force densities of a disk, disk(16, 8), along the diameters θ = 0, π (in-plane, and broadside, along
# x) and θ = ±π/2 (tilting about x, along y) -----------------------------------------------------------------------
t0 = time()
D = disk(16, 8)
x, y = real.(D.ζ), imag.(D.ζ)
fT = 𝒮_st⁻¹((1.0, 0.0), D)[1]
fR = 𝒮_st⁻¹((-y, x), D)
fB = 𝒮_st⁻¹((0.0, 0.0, 1.0), D; μ=1.0)[3]
fX = 𝒮_st⁻¹((0.0, 0.0, y), D; μ=1.0)[3]
# closed forms: 8/(3πw), (4/π) x/w, 8/(πw) and (16/π) y/w (the totals 16/3, 16/3, 16 and 32/3)
exact = Dict("translating, f_x" => (z, w) -> 8 / (3π * w), "rotating, f_y" => (z, w) -> 4real(z) / (π * w),
             "broadside, f_z" => (z, w) -> 8 / (π * w), "tilting, f_z" => (z, w) -> 16imag(z) / (π * w))
# no node angle is π (2Mθ + 1 = 17 angles), so the densities are evaluated on the diameter at the node radii from the
# expansion of w f, a single mode here
rows = []
for (case, f, θs) in (("translating, f_x", fT, (0.0, π)), ("rotating, f_y", fR[2], (0.0, π)),
                      ("broadside, f_z", fB, (0.0, π)), ("tilting, f_z", fX, (π / 2, 3π / 2)))
    f̂ = psh(f .* D.w, D)
    for (sgn, θ) in zip((1, -1), θs)
        ζ = D.r .* cis(θ)
        w = sqrt.(1 .- D.r .^ 2)
        fζ = real.(ipsh(f̂, D, ζ)) ./ w
        append!(rows, [(case, sgn * D.r[i], fζ[i], exact[case](ζ[i], w[i])) for i in eachindex(ζ)])
    end
end
csv("ex_stokes_profile.csv", ("case", "s", "f", "exact"), rows)
@printf("stokes: %.0f s\n", time() - t0)

# ---- ellipse.jl: a = 1.5, b = 1, by ellipse(a, b, M) and domain(γ, M) from 127 samples; the charge density 𝒮⁻¹(1) of
# domain(γ, 32), and the error of w_e σ on each ring of nodes ----------------------------------------------------------
t0 = time()
a, b = 1.5, 1.0
σex = 2 / (b * ellipk(1 - (b / a)^2))
ωe(z) = sqrt(max(1 - (real(z) / a)^2 - (imag(z) / b)^2, 0.0))
θ = range(0, 2π, 128)[1:end-1]
γ = a .* cos.(θ) .+ im .* b .* sin.(θ)
rows = []
for (kind, Ω) in (("ellipse", ellipse(a, b, 32)), ("domain", domain(γ, 32)))
    local σ = real.(𝒮⁻¹(1.0, Ω))
    err = abs.(σ .* ωe.(Ω.z) .- σex) ./ σex
    for i in axes(err, 1)
        push!(rows, (kind, Ω.D.r[i], maximum(err[i, :])))
    end
    kind == "domain" || continue
    # σ = (w σ) / w on a polar grid of the reference disk, short of the rim where σ is infinite
    local ζ = [r * cis(t) for t in range(0, 2π, length=181) for r in sin.(range(0, 0.48π, length=41))]
    local u = real.(ipsh(psh(σ .* Ω.D.w, Ω), Ω.D, ζ)) ./ sqrt.(1 .- abs2.(ζ))
    csv("ex_ellipse_field.csv", POLAR, [(real(Ω.f(z)), imag(Ω.f(z)), abs(z), mod(angle(z), 2π), u[k])
                                        for (k, z) in enumerate(ζ)])
end
csv("ex_ellipse_radius.csv", ("map", "r", "err"), rows)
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

# ---- suspension.jl: the 8 ellipses of the hero (make_data.jl writes its flow, the panel's data); the velocities in M,
# against M = 24, with the tolerances at 1e-12 -------------------------------------------------------------------------
t0 = time()
a, b = 1.0, 0.45
rng = MersenneTwister(7)
outline(c, θ) = [c + cis(θ) * (a * cos(t) + im * b * sin(t)) for t in range(0, 2π, length=120)]
xcm = ComplexF64[]; θcm = Float64[]
while length(xcm) < 8
    c, θ = complex(8.4 * (rand(rng) - 0.5), 4.4 * (rand(rng) - 0.5)), π * rand(rng)
    if all(minimum(abs.(outline(c, θ) .- transpose(outline(x, t)))) > 0.2 &&
           abs(c - x) > a + b + 0.3 for (x, t) in zip(xcm, θcm))
        push!(xcm, c); push!(θcm, θ)
    end
end
F = [[cos(φ), sin(φ), 0.5 * randn(rng)] for φ in 2π .* rand(rng, 8)]
velocities(M) = reduce(hcat, real.(suspension_mobility_solve(xcm, θcm, nothing, nothing, F, ellipse(a, b, M);
                                                             eps=1e-12, gmrestol=1e-12)[2]))
Uref = velocities(24)
csv("ex_susp_conv.csv", ("M", "difference"),
    [(M, maximum(abs.(velocities(M) .- Uref)) / maximum(abs.(Uref))) for M in 4:2:20])
@printf("suspension: %.0f s\n", time() - t0)

@printf("total: %.0f s\n", time() - T0)
