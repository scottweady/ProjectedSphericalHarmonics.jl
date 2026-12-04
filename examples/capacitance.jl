"""
  Capacitance of the unit disk: the charge density σ at unit potential, 𝒮[σ] = 1, and its total charge.
  Exact: σ = 4/(π w) with w = √(1 - r²), which is infinite at the rim, and a capacitance of 8.
"""

using ProjectedSphericalHarmonics

# Resolution
M = 32

# Discretize
D = disk(M)
w = D.w

# Charge density at unit potential
σ = 𝒮⁻¹(1.0, D)
err = maximum(abs.(σ .- 4 ./ (π .* w)) .* w)
println("Max error in w σ: $err")

# Capacitance, the total charge
C = real(integral(σ, D))
println("Capacitance: $C, error: $(abs(C - 8))")
