"""
  A suspension of 8 ellipses on the surface of a Stokes fluid, each under an applied force and torque. The bodies
  move together, coupled by the flow; `suspension_mobility_solve` finds their force densities and velocities.

  There is no closed form, so the script refines the resolution M of each body and compares the velocities with
  those at the finest M.
"""

using ProjectedSphericalHarmonics, Random, Printf

# Ellipses with semi-axes a and b, placed at random without overlap (gaps of at least 0.2 between outlines)
a, b = 1.0, 0.45
rng = MersenneTwister(7)
outline(c, θ) = [c + cis(θ) * (a * cos(t) + im * b * sin(t)) for t in range(0, 2π, length=120)]
xcm = ComplexF64[]                  # centers
θcm = Float64[]                     # orientations
while length(xcm) < 8
  c, θ = complex(8.4 * (rand(rng) - 0.5), 4.4 * (rand(rng) - 0.5)), π * rand(rng)
  if all(minimum(abs.(outline(c, θ) .- transpose(outline(x, t)))) > 0.2 &&
         abs(c - x) > a + b + 0.3 for (x, t) in zip(xcm, θcm))
    push!(xcm, c); push!(θcm, θ)
  end
end

# A unit force in a random direction and a random torque on each body: [Fx, Fy, T]
F = [[cos(φ), sin(φ), 0.5 * randn(rng)] for φ in 2π .* rand(rng, 8)]

# Solve, with no background flow and no slip velocity. U[i] = [Ux, Uy, ω] (world frame); f[i] = (fx, fy) (body frame)
velocities(M) = suspension_mobility_solve(xcm, θcm, nothing, nothing, F, ellipse(a, b, M); eps=1e-10, gmrestol=1e-10)[2]

U = velocities(16)
println("Velocities at M = 16:")
for i in eachindex(U)
  @printf("  body %d: U = (% .6f, % .6f), ω = % .6f\n", i, real.(U[i])...)
end

# Refinement: the largest change of any velocity from M = 24, relative to the largest velocity
Uref = reduce(hcat, real.(velocities(24)))
for M in (4, 8, 12, 16)
  @printf("M = %2d, difference from M = 24: %.1e\n", M,
          maximum(abs.(reduce(hcat, real.(velocities(M))) .- Uref)) / maximum(abs.(Uref)))
end
