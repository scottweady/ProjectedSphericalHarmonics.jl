"""
Capacitance of a chiral pinwheel with five arms, a non-convex domain,

  z(s) = r(s) exp(i(s + 0.6(r(s) - 1))),  r(s) = 1 + 0.3 cos(5s).

This example demonstrates `domain` (the Winslow map). There is no closed form for the capacitance, so we
check convergence in two ways: against the finest resolution, and against the same shape with its boundary
parametrized differently, which changes the map and the grid.
"""

using ProjectedSphericalHarmonics
using Printf

# Boundary curve
r(s) = 1 + 0.3cos(5s)
pinwheel(s) = r(s) * cis(s + 0.6(r(s) - 1))

N = 256
t = 2π .* (0 : N - 1) ./ N

# Total charge at unit potential
capacitance(γ, M) = (Ω = domain(γ, M); real(integral(𝒮⁻¹(1.0, Ω), Ω)))

# Refine the grid
Ms = (8, 12, 16, 20, 24)
C = [capacitance(pinwheel.(t), M) for M in Ms]

for (M, c) in zip(Ms, C)
  @printf("M = %2d, capacitance = %.10f, difference from M = %d: %.1e\n", M, c, Ms[end], abs(c - C[end]) / C[end])
end

# The same shape, with the boundary points moved along it
c = capacitance(pinwheel.(t .+ 0.1 .* sin.(t)), Ms[end])
@printf("M = %2d, second parametrization: %.10f, difference: %.1e\n", Ms[end], c, abs(c - C[end]) / C[end])
