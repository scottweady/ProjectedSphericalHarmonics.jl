using ProjectedSphericalHarmonics, LinearAlgebra

println("Testing curved surfaces...")

charge(Γ) = real(integral(𝒮⁻¹(1.0, Γ), Γ))

# A twisted parametrization of the disk, r ↦ r e^{2i|r|²}, composed with Y: far from conformal
twist(r) = r * cis(2abs2(r))
dtwist(r) = (e = cis(2abs2(r)); (e * (1 + 4im * real(r) * r), e * (im + 4im * imag(r) * r)))
compose(Y, DY) = (r -> Y(twist(r)),
                  r -> ((a, b) = DY(twist(r)); (f1, f2) = dtwist(r);
                        (a .* real(f1) .+ b .* imag(f1), a .* real(f2) .+ b .* imag(f2))))

# Tilted unit disk: charge 8 and the resistance matrix in closed form
Rot = [cos(0.4) -sin(0.4) 0; sin(0.4) cos(0.4) 0; 0 0 1] * [1 0 0; 0 cos(0.7) -sin(0.7); 0 sin(0.7) cos(0.7)]
X, DX = compose(ζ -> Rot * [real(ζ), imag(ζ), 0.0], ζ -> (Rot[:, 1], Rot[:, 2]))
Γ = surface(X, DX, 12)
check("  tilted twisted disk, charge (Winslow map, M=12): ", abs(charge(Γ) - 8) / 8, 1e-10)
B = cat(Rot, Rot; dims=(1, 2))
Rex = B * Diagonal([32/3, 32/3, 16, 32/3, 32/3, 32/3]) * B'
R = stokes_resistance_matrix(Γ)
check("  tilted twisted disk, resistance (M=12): ", maximum(abs, R - Rex) / 16, 1e-9)
check("  tilted twisted disk, resistance symmetry: ", maximum(abs, R - R') / 16, 1e-12)
check("  planar disk, resistance (M=16): ",
      maximum(abs, stokes_resistance_matrix(disk(16, 16)) - Diagonal([32/3, 32/3, 16, 32/3, 32/3, 32/3])) / 16, 1e-12)

# Hemisphere (stereographic projection): the cap of half-angle α has charge 8 (α + sin α)/2
c = tan(π / 4)
Xc(ζ) = (u = c * real(ζ); v = c * imag(ζ); d = 1 + u^2 + v^2; [2u / d, 2v / d, 2 / d - 1])
DXc(ζ) = (u = c * real(ζ); v = c * imag(ζ); d = 1 + u^2 + v^2;
  (c .* [2 / d - 4u^2 / d^2, -4u * v / d^2, -4u / d^2], c .* [-4u * v / d^2, 2 / d - 4v^2 / d^2, -4v / d^2]))
Qc = 8 * (π / 2 + 1) / 2
for map in (:winslow, :direct)
  Γc = surface(Xc, DXc, 16; map, operators=:laplace)
  check("  hemisphere, charge ($map, M=16): ", abs(charge(Γc) - Qc) / Qc, 1e-10)
end
